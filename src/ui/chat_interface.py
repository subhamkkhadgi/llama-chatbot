"""Streamlit chat interface — message display and user input.

This module handles the visual rendering of the conversation and
captures user input.  It does **not** modify the ``Conversation``
directly — only ``ChatService`` owns message history.
"""

from __future__ import annotations

import logging

import streamlit as st

from src.config import get_settings
from src.documents.document_manager import DocumentManager
from src.embeddings.factory import create_embedding_provider
from src.exceptions import (
    ChatbotError,
    ConfigurationError,
    ProviderConnectionError,
    ProviderResponseError,
)
from src.models.chat import Conversation, SourceRef
from src.providers.factory import create_provider
from src.rag.context_builder import ContextBuilder
from src.rag.rag_service import RAGService
from src.retrieval.reranker import MiniLMReranker
from src.retrieval.retriever import DocumentRetriever
from src.services.chat_service import ChatService
from src.vectorstores.factory import create_vector_store

# Import sidebar session-state keys for consistency
from src.ui.sidebar import (
    CONVERSATION_KEY,
    MAX_TOKENS_KEY,
    MODEL_KEY,
    PROVIDER_KEY,
    SERVICE_KEY,
    SYSTEM_PROMPT_KEY,
    TEMPERATURE_KEY,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def render_chat_interface() -> None:
    """Render the main chat area: history, input, and streaming display.

    Must be called on every Streamlit rerun after ``init_session_state``
    and ``render_sidebar``.
    """
    _display_chat_history()

    # Retrieve the current ChatService (or None if provider was switched)
    chat_service: ChatService | None = st.session_state.get(SERVICE_KEY)

    # Retrieve conversation
    conversation: Conversation = st.session_state.get(CONVERSATION_KEY, Conversation())

    # Chat input
    user_input = st.chat_input("Type your message here...")

    if not user_input:
        return

    # Ensure a ChatService exists; create one if needed
    if chat_service is None:
        try:
            chat_service = _build_chat_service()
            st.session_state[SERVICE_KEY] = chat_service
        except (ChatbotError, ConfigurationError) as exc:
            safe = getattr(exc, "safe_message", str(exc))
            st.error(f"Configuration error: {safe}")
            logger.error("Failed to create ChatService: %s", exc, exc_info=True)
            return

    # Sync system prompt from sidebar (user may have changed it since
    # the ChatService was created) without recreating the service.
    latest_system_prompt: str = st.session_state.get(
        SYSTEM_PROMPT_KEY,
        get_settings().default_system_prompt,
    )
    chat_service.system_prompt = latest_system_prompt

    # Send the message via stream_message
    _handle_user_message(chat_service, conversation, user_input)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _display_chat_history() -> None:
    """Render all messages from the conversation using ``st.chat_message``.

    The enriched RAG context (the ``<retrieved_context>`` block) is
    stripped from user messages for display purposes only — the
    conversation history stored in session state is not modified, and the
    LLM continues to receive the full enriched context.
    """
    conversation: Conversation = st.session_state.get(CONVERSATION_KEY, Conversation())

    for msg in conversation.messages:
        with st.chat_message(msg.role.value):
            display_content = msg.content
            # Strip RAG context from user messages for display only
            if msg.role.value == "user" and "<retrieved_context>" in display_content:
                # Extract only the original question after "...\n\nQuestion:\n"
                parts = display_content.split("\n\nQuestion:\n", 1)
                if len(parts) == 2:
                    display_content = parts[1]
            st.markdown(display_content)

            # Render structured sources (assistant messages only) as an
            # expandable card.
            if msg.role.value == "assistant" and msg.sources:
                _render_sources(msg.sources)


def _render_sources(sources: list[SourceRef]) -> None:
    """Render an expandable ``📚 Sources`` card for an assistant message.

    Each source shows the document filename, the page number when
    available, and a "Relevant excerpt" of the retrieved chunk text.

    Internal metadata (``document_id``, ``chunk_index``, Qdrant point
    IDs, similarity scores) is intentionally **not** shown to the user.
    """
    count = len(sources)
    label = f"📚 {count} Source{'s' if count != 1 else ''}"
    with st.expander(label):
        for i, src in enumerate(sources, start=1):
            st.markdown(f"**{i}. {src.filename}**")
            if src.page_number is not None:
                st.caption(f"Page {src.page_number}")
            if src.text:
                st.markdown("> " + src.text)
            if i < len(sources):
                st.divider()


def _build_chat_service() -> ChatService:
    """Create a new ``ChatService`` from current session state and settings."""
    settings = get_settings()
    provider_name: str = st.session_state.get(PROVIDER_KEY, settings.llm_provider)
    model: str = st.session_state.get(MODEL_KEY, settings.groq_model)
    system_prompt: str = st.session_state.get(
        SYSTEM_PROMPT_KEY, settings.default_system_prompt
    )
    temperature: float = st.session_state.get(TEMPERATURE_KEY, settings.temperature)
    max_tokens: int = st.session_state.get(MAX_TOKENS_KEY, settings.max_tokens)

    provider = create_provider(provider_name, settings)

    # Build RAG service using the same embedding provider and vector store
    # used for document ingestion.
    try:
        embedding_provider = create_embedding_provider(
            settings.embedding_provider, settings
        )
        vector_store = create_vector_store("qdrant", settings)

        # Optional document routing: a DocumentManager feeds the current
        # document list to RAGService so a query that clearly names one
        # indexed document is retrieved scoped to it.  RAGService refreshes
        # the list on each query, so uploads/deletes are always reflected.
        document_manager = DocumentManager(vector_store=vector_store)

        # Reranker feature (feature-flagged, default OFF).  When enabled we
        # relax the retriever so it produces a genuine cross-document
        # candidate pool (max_documents unlimited, default_limit =
        # reranker_candidate_limit) — the only deviation from the standard
        # production retrieval, matching the validated experiment.  The
        # retriever is constructed with ``min_score=None`` so it still
        # resolves to the production ``retrieval_min_score``.
        if settings.reranker_enabled:
            retriever = DocumentRetriever(
                embedding_provider=embedding_provider,
                vector_store=vector_store,
                default_limit=settings.reranker_candidate_limit,
                min_score=None,
                max_documents=0,
            )
            reranker = MiniLMReranker(model_name=settings.reranker_model)
        else:
            retriever = DocumentRetriever(
                embedding_provider=embedding_provider,
                vector_store=vector_store,
            )
            reranker = None

        context_builder = ContextBuilder()
        rag_service = RAGService(
            retriever=retriever,
            context_builder=context_builder,
            reranker=reranker,
            candidate_limit=(
                settings.reranker_candidate_limit if reranker is not None else None
            ),
            final_limit=settings.reranker_final_limit,
            document_manager=document_manager,
        )
    except ChatbotError:
        logger.warning("Failed to create RAGService, continuing without RAG")
        rag_service = None

    return ChatService(
        provider=provider,
        model=model,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        rag_service=rag_service,
        # Wire the configured retrieval confidence threshold into the
        # ChatService so confidence-aware RAG gating is actually enforced
        # in the running application (Sprint 9B.1). When the threshold is
        # not configured, ChatService treats it as ``None`` (unset) and
        # preserves the previous always-inject behaviour.
        confidence_threshold=settings.retrieval_confidence_threshold,
    )


def _handle_user_message(
    chat_service: ChatService,
    conversation: Conversation,
    content: str,
) -> None:
    """Process a user message: stream the response and update the display.

    The UI does **not** append messages to the conversation — that is
    ``ChatService``'s responsibility.
    """
    assistant_content = ""

    # Create a placeholder for the streaming response
    with st.chat_message("assistant"):
        response_placeholder = st.empty()

    try:
        # Stream chunks into the placeholder
        for chunk in chat_service.stream_message(conversation, content):
            assistant_content += chunk
            response_placeholder.markdown(assistant_content + "\u258c")

    except ConfigurationError as exc:
        st.error(exc.safe_message)
        logger.warning("Input validation error: %s", exc)
        return

    except ProviderConnectionError as exc:
        st.error(exc.safe_message)
        logger.error("Provider connection error: %s", exc, exc_info=True)
        return

    except ProviderResponseError as exc:
        st.error(exc.safe_message)
        logger.error("Provider response error: %s", exc, exc_info=True)
        return

    except ChatbotError as exc:
        st.error(exc.safe_message)
        logger.error("Chatbot error: %s", exc, exc_info=True)
        return

    # Remove the cursor indicator and show final response
    if assistant_content:
        response_placeholder.markdown(assistant_content)
    else:
        response_placeholder.markdown("*No response generated.*")

    # Re-render the full conversation so user message appears
    st.rerun()
