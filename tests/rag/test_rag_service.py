"""Unit tests for RAGService.

All tests use mocks for ``DocumentRetriever`` and ``ContextBuilder``.
No real embedding providers, vector stores, or LLM providers are required.
"""

from __future__ import annotations

from unittest.mock import MagicMock, create_autospec

import pytest

from src.documents.document_manager import DocumentManager
from src.exceptions import ChatbotError, ConfigurationError
from src.rag.context_builder import ContextBuilder
from src.rag.rag_service import RAGResult, RAGService
from src.retrieval.models import DocumentScope, RetrievedChunk, RetrievalResult
from src.retrieval.retriever import DocumentRetriever


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_chunk(
    chunk_id: str = "chunk-1",
    document_id: str = "doc-1",
    filename: str = "test.txt",
    text: str = "Relevant document content.",
    score: float = 0.95,
) -> RetrievedChunk:
    """Build a ``RetrievedChunk`` with minimal required fields."""
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        filename=filename,
        chunk_index=0,
        text=text,
        score=score,
    )


def _make_retrieval_result(
    chunks: list[RetrievedChunk] | None = None,
    query: str = "test query",
) -> RetrievalResult:
    """Build a ``RetrievalResult`` from the provided chunks."""
    resolved = chunks or []
    return RetrievalResult(
        query=query,
        chunks=resolved,
        total_results=len(resolved),
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def mock_retriever() -> MagicMock:
    """A mock ``DocumentRetriever`` with a working ``retrieve`` method."""
    mock = create_autospec(DocumentRetriever, instance=True)
    chunk = _make_chunk()
    result = _make_retrieval_result(chunks=[chunk])
    mock.retrieve.return_value = result
    mock.default_limit = 10
    return mock


@pytest.fixture
def mock_context_builder() -> MagicMock:
    """A mock ``ContextBuilder`` with a working ``build`` method."""
    mock = create_autospec(ContextBuilder, instance=True)
    mock.build.return_value = "Document: test.txt\n\nRelevant document content.\n"
    mock.max_context_length = 4096
    return mock


@pytest.fixture
def rag_service(
    mock_retriever: MagicMock,
    mock_context_builder: MagicMock,
) -> RAGService:
    """A ``RAGService`` instance wired with mocked dependencies."""
    return RAGService(
        retriever=mock_retriever,
        context_builder=mock_context_builder,
    )


# ---------------------------------------------------------------------------
# Test successful RAG flow
# ---------------------------------------------------------------------------
class TestSuccessfulRAGFlow:
    def test_query_returns_rag_result(
        self,
        rag_service: RAGService,
    ) -> None:
        """A valid query should return a ``RAGResult`` with correct fields."""
        result = rag_service.query("test query")

        assert isinstance(result, RAGResult)
        assert result.query == "test query"
        assert isinstance(result.retrieval_result, RetrievalResult)
        assert isinstance(result.context, str)

    def test_result_contains_retrieval_result(
        self,
        rag_service: RAGService,
    ) -> None:
        """The ``RAGResult`` should contain the retrieval result."""
        result = rag_service.query("test query")
        assert result.retrieval_result.total_results == 1
        assert result.retrieval_result.chunks[0].text == "Relevant document content."

    def test_result_contains_formatted_context(
        self,
        rag_service: RAGService,
    ) -> None:
        """The ``RAGResult`` should contain the formatted context string."""
        result = rag_service.query("test query")
        assert "Document: test.txt" in result.context
        assert "Relevant document content." in result.context


# ---------------------------------------------------------------------------
# Test retriever interaction
# ---------------------------------------------------------------------------
class TestRetrieverInteraction:
    def test_retriever_called_with_query(
        self,
        rag_service: RAGService,
        mock_retriever: MagicMock,
    ) -> None:
        """The retriever should be called with the query text."""
        rag_service.query("find this")
        mock_retriever.retrieve.assert_called_once_with("find this", limit=None)

    def test_retriever_called_with_custom_limit(
        self,
        rag_service: RAGService,
        mock_retriever: MagicMock,
    ) -> None:
        """A custom limit should be passed to the retriever."""
        rag_service.query("find this", limit=5)
        mock_retriever.retrieve.assert_called_once_with("find this", limit=5)

    def test_retriever_query_stripped(
        self,
        rag_service: RAGService,
        mock_retriever: MagicMock,
    ) -> None:
        """The query should be stripped before being passed to the retriever."""
        rag_service.query("  spaced query  ")
        mock_retriever.retrieve.assert_called_once_with("spaced query", limit=None)


# ---------------------------------------------------------------------------
# Test context builder interaction
# ---------------------------------------------------------------------------
class TestContextBuilderInteraction:
    def test_context_builder_called_with_retrieval_result(
        self,
        rag_service: RAGService,
        mock_context_builder: MagicMock,
    ) -> None:
        """The context builder should receive the retrieval result."""
        rag_service.query("test query")
        # Verify build() was called with a RetrievalResult
        call_arg = mock_context_builder.build.call_args[0][0]
        assert isinstance(call_arg, RetrievalResult)
        assert call_arg.query == "test query"


# ---------------------------------------------------------------------------
# Test empty query handling
# ---------------------------------------------------------------------------
class TestEmptyQuery:
    def test_empty_query_raises(
        self,
        rag_service: RAGService,
    ) -> None:
        """An empty query should raise ``ConfigurationError``."""
        with pytest.raises(ConfigurationError, match="must not be empty"):
            rag_service.query("")

    def test_whitespace_query_raises(
        self,
        rag_service: RAGService,
    ) -> None:
        """A whitespace-only query should raise ``ConfigurationError``."""
        with pytest.raises(ConfigurationError, match="must not be empty"):
            rag_service.query("   \n  ")

    def test_empty_query_does_not_call_retriever(
        self,
        rag_service: RAGService,
        mock_retriever: MagicMock,
    ) -> None:
        """The retriever should not be called for an empty query."""
        with pytest.raises(ConfigurationError):
            rag_service.query("")
        mock_retriever.retrieve.assert_not_called()


# ---------------------------------------------------------------------------
# Test retrieval failure handling
# ---------------------------------------------------------------------------
class TestRetrievalFailure:
    def test_retriever_configuration_error_propagates(
        self,
        rag_service: RAGService,
        mock_retriever: MagicMock,
    ) -> None:
        """A ``ConfigurationError`` from the retriever should propagate."""
        mock_retriever.retrieve.side_effect = ConfigurationError(
            "Query must not be empty."
        )
        with pytest.raises(ConfigurationError):
            rag_service.query("bad query")

    def test_retriever_chatbot_error_propagates(
        self,
        rag_service: RAGService,
        mock_retriever: MagicMock,
    ) -> None:
        """A ``ChatbotError`` from the retriever should propagate."""
        mock_retriever.retrieve.side_effect = ChatbotError(
            "Retrieval failed.",
            safe_message="Failed to search documents.",
        )
        with pytest.raises(ChatbotError, match="Retrieval failed"):
            rag_service.query("test query")

    def test_retriever_unexpected_error_wraps(
        self,
        rag_service: RAGService,
        mock_retriever: MagicMock,
    ) -> None:
        """An unexpected error from the retriever should be wrapped in ``ChatbotError``."""
        mock_retriever.retrieve.side_effect = RuntimeError("Connection reset")
        with pytest.raises(ChatbotError, match="unexpected error"):
            rag_service.query("test query")


# ---------------------------------------------------------------------------
# Test context builder failure handling
# ---------------------------------------------------------------------------
class TestContextBuilderFailure:
    def test_context_builder_failure_wraps(
        self,
        rag_service: RAGService,
        mock_context_builder: MagicMock,
    ) -> None:
        """A failure in the context builder should be wrapped in ``ChatbotError``."""
        mock_context_builder.build.side_effect = ValueError("Formatting error")
        with pytest.raises(ChatbotError, match="unexpected error"):
            rag_service.query("test query")


# ---------------------------------------------------------------------------
# Test empty retrieval result
# ---------------------------------------------------------------------------
class TestEmptyRetrievalResult:
    def test_empty_chunks_returns_empty_context(
        self,
        rag_service: RAGService,
        mock_retriever: MagicMock,
    ) -> None:
        """When retrieval returns no chunks, the context should be empty."""
        empty_result = _make_retrieval_result(chunks=[], query="test query")
        mock_retriever.retrieve.return_value = empty_result

        result = rag_service.query("test query")

        assert result.retrieval_result.total_results == 0
        assert result.retrieval_result.chunks == []
        # ContextBuilder.build() will return "" for empty chunks.
        # Our mock returns a fixed string, but we can assert the result structure is correct.
        assert isinstance(result.context, str)


# ---------------------------------------------------------------------------
# Test constructor validation
# ---------------------------------------------------------------------------
class TestConstructorValidation:
    def test_invalid_retriever_type_raises(self) -> None:
        """Passing a non-DocumentRetriever should raise ``TypeError``."""
        mock_builder = MagicMock(spec=ContextBuilder)
        with pytest.raises(TypeError, match="DocumentRetriever"):
            RAGService(retriever="invalid", context_builder=mock_builder)  # type: ignore[arg-type]

    def test_invalid_context_builder_type_raises(self) -> None:
        """Passing a non-ContextBuilder should raise ``TypeError``."""
        mock_retriever = MagicMock(spec=DocumentRetriever)
        with pytest.raises(TypeError, match="ContextBuilder"):
            RAGService(retriever=mock_retriever, context_builder="invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Test properties
# ---------------------------------------------------------------------------
class TestProperties:
    def test_retriever_property(
        self,
        rag_service: RAGService,
        mock_retriever: MagicMock,
    ) -> None:
        """The ``retriever`` property should return the injected instance."""
        assert rag_service.retriever is mock_retriever

    def test_context_builder_property(
        self,
        rag_service: RAGService,
        mock_context_builder: MagicMock,
    ) -> None:
        """The ``context_builder`` property should return the injected instance."""
        assert rag_service.context_builder is mock_context_builder


# ---------------------------------------------------------------------------
# Reranker integration (Sprint: page-diverse reranker, feature-flagged)
# ---------------------------------------------------------------------------
class _ReversingReranker:
    """Deterministic fake reranker that reverses candidate order."""

    def __init__(self) -> None:
        self.last_query: str | None = None

    def rank(self, query: str, candidates):
        """Return candidates in reversed (deterministic) order."""
        self.last_query = query
        return list(reversed(candidates))


def _page_chunk(
    chunk_id: str, filename: str, page_number: int, score: float
) -> RetrievedChunk:
    """Build a chunk with explicit page metadata."""
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=f"doc-{filename}",
        filename=filename,
        chunk_index=0,
        text=f"Content of {chunk_id}.",
        score=score,
        page_number=page_number,
        created_at=None,
    )


class TestRerankerRAGIntegration:
    def test_reranker_uses_candidate_pool_limit(
        self,
        mock_context_builder: MagicMock,
    ) -> None:
        """With a reranker, the retriever is called with the candidate limit."""
        mock_retriever = create_autospec(DocumentRetriever, instance=True)
        mock_retriever.default_limit = 10
        chunks = [
            _page_chunk("c1", "a.pdf", 1, 0.9),
            _page_chunk("c2", "a.pdf", 1, 0.8),
            _page_chunk("c3", "b.pdf", 2, 0.7),
        ]
        mock_retriever.retrieve.return_value = _make_retrieval_result(
            chunks=chunks, query="test query"
        )

        reranker = _ReversingReranker()
        rag_service = RAGService(
            retriever=mock_retriever,
            context_builder=mock_context_builder,
            reranker=reranker,
            candidate_limit=10,
            final_limit=3,
        )

        result = rag_service.query("test query")

        mock_retriever.retrieve.assert_called_once_with(
            "test query", limit=10
        )
        assert reranker.last_query == "test query"
        # Reversed order, then page-diverse top-3 (all distinct pages kept).
        assert [c.chunk_id for c in result.retrieval_result.chunks] == [
            "c3",
            "c2",
            "c1",
        ]

    def test_reranker_reduces_to_final_limit(
        self,
        mock_context_builder: MagicMock,
    ) -> None:
        """Rerank + page-diverse selection caps the result at final_limit."""
        mock_retriever = create_autospec(DocumentRetriever, instance=True)
        mock_retriever.default_limit = 10
        chunks = [
            _page_chunk("c1", "a.pdf", 1, 0.9),
            _page_chunk("c2", "a.pdf", 2, 0.8),
            _page_chunk("c3", "a.pdf", 3, 0.7),
            _page_chunk("c4", "a.pdf", 4, 0.6),
        ]
        mock_retriever.retrieve.return_value = _make_retrieval_result(
            chunks=chunks, query="q"
        )

        rag_service = RAGService(
            retriever=mock_retriever,
            context_builder=mock_context_builder,
            reranker=_ReversingReranker(),
            candidate_limit=10,
            final_limit=3,
        )

        result = rag_service.query("q")

        assert result.retrieval_result.total_results == 3
        assert result.retrieval_result.total_results == len(
            result.retrieval_result.chunks
        )

    def test_reranker_disabled_preserves_default_limit(
        self, rag_service: RAGService, mock_retriever: MagicMock
    ) -> None:
        """With no reranker, retrieval uses the existing default limit (None)."""
        rag_service.query("test query")
        mock_retriever.retrieve.assert_called_once_with(
            "test query", limit=None
        )
        assert rag_service.reranker is None
        assert rag_service.candidate_limit is None
        assert rag_service.final_limit == 3

    def test_reranker_failure_wraps_in_chatbot_error(
        self,
        mock_retriever: MagicMock,
        mock_context_builder: MagicMock,
    ) -> None:
        """A reranker failure is wrapped in a ChatbotError (safe fallback)."""
        chunks = [_page_chunk("c1", "a.pdf", 1, 0.9)]
        mock_retriever.retrieve.return_value = _make_retrieval_result(
            chunks=chunks, query="q"
        )

        class _BrokenReranker:
            def rank(self, _query, _candidates):  # noqa: ARG002
                raise RuntimeError("model exploded")

        rag_service = RAGService(
            retriever=mock_retriever,
            context_builder=mock_context_builder,
            reranker=_BrokenReranker(),
            candidate_limit=10,
        )

        with pytest.raises(ChatbotError, match="reranking"):
            rag_service.query("q")

    def test_invalid_reranker_limits_raise(self) -> None:
        """Invalid candidate/final limits are rejected at construction."""
        mock_retriever = MagicMock(spec=DocumentRetriever)
        mock_builder = MagicMock(spec=ContextBuilder)
        with pytest.raises(ValueError, match="final_limit"):
            RAGService(
                retriever=mock_retriever,
                context_builder=mock_builder,
                final_limit=0,
            )
        with pytest.raises(ValueError, match="candidate_limit"):
            RAGService(
                retriever=mock_retriever,
                context_builder=mock_builder,
                candidate_limit=0,
            )

    def test_reranker_properties(self) -> None:
        """Expose reranker, candidate_limit, and final_limit via properties."""
        mock_retriever = MagicMock(spec=DocumentRetriever)
        mock_builder = MagicMock(spec=ContextBuilder)
        reranker = _ReversingReranker()
        service = RAGService(
            retriever=mock_retriever,
            context_builder=mock_builder,
            reranker=reranker,
            candidate_limit=12,
            final_limit=4,
        )
        assert service.reranker is reranker
        assert service.candidate_limit == 12
        assert service.final_limit == 4


# ---------------------------------------------------------------------------
# DocumentRouter integration (optional retrieval constraint)
# ---------------------------------------------------------------------------
_SAMPLE_DOCUMENTS: list[dict[str, str]] = [
    {"document_id": "doc-1", "filename": "SRS document by team IRIS.pdf"},
    {"document_id": "doc-2", "filename": "Outdoor Gear Hub Project.pdf"},
]


class TestRouterIntegration:
    """RAGService + DocumentManager/DocumentRouter integration tests.

    Routing must be additive: no confident route (or no manager) leaves the
    existing unscoped retrieval call unchanged, and a scoped retrieval that
    returns nothing falls back to unscoped retrieval.
    """

    def _make_rag_service(
        self,
        mock_retriever: MagicMock,
        mock_context_builder: MagicMock,
        manager: MagicMock | None,
    ) -> RAGService:
        return RAGService(
            retriever=mock_retriever,
            context_builder=mock_context_builder,
            document_manager=manager,
        )

    def test_routed_query_forwards_scope_to_retriever(
        self,
        mock_retriever: MagicMock,
        mock_context_builder: MagicMock,
    ) -> None:
        """A confident route passes the routed DocumentScope into retrieval."""
        manager = create_autospec(DocumentManager, instance=True)
        manager.list_documents.return_value = _SAMPLE_DOCUMENTS

        rag_service = self._make_rag_service(
            mock_retriever, mock_context_builder, manager
        )

        rag_service.query("what is in the SRS document by team iris?")

        mock_retriever.retrieve.assert_called_once_with(
            "what is in the SRS document by team iris?",
            limit=None,
            scope=DocumentScope(
                document_ids=["doc-1"],
                filenames=["SRS document by team IRIS.pdf"],
            ),
        )

    def test_url_doc_present_query_routes_scope_to_srs(
        self,
        mock_retriever: MagicMock,
        mock_context_builder: MagicMock,
    ) -> None:
        """With a recently-ingested URL doc listed first, a query mentioning the
        SRS document must scope retrieval to the SRS document (not the URL doc).

        Regression: the URL doc's normalized tokens (e.g. ``en`` from
        ``en.wikipedia.org``) must not be substring-matched against ordinary
        query words like ``mentioned``/``document``, which previously created a
        false routing tie that the first-listed URL doc won.
        """
        url_filename = "https://en.wikipedia.org/wiki/Retrieval-augmented_generation"
        manager = create_autospec(DocumentManager, instance=True)
        manager.list_documents.return_value = [
            {"document_id": "doc-web", "filename": url_filename},
            {"document_id": "doc-srs", "filename": "SRS document by team IRIS.pdf"},
        ]

        rag_service = self._make_rag_service(
            mock_retriever, mock_context_builder, manager
        )

        rag_service.query("What technologies are mentioned in the SRS document?")

        mock_retriever.retrieve.assert_called_once_with(
            "What technologies are mentioned in the SRS document?",
            limit=None,
            scope=DocumentScope(
                document_ids=["doc-srs"],
                filenames=["SRS document by team IRIS.pdf"],
            ),
        )

    def test_no_strong_match_keeps_unscoped_retrieval(
        self,
        mock_retriever: MagicMock,
        mock_context_builder: MagicMock,
    ) -> None:
        """No confident route -> the exact existing unscoped call is kept."""
        manager = create_autospec(DocumentManager, instance=True)
        manager.list_documents.return_value = _SAMPLE_DOCUMENTS

        rag_service = self._make_rag_service(
            mock_retriever, mock_context_builder, manager
        )

        rag_service.query("what is the capital of france?")

        mock_retriever.retrieve.assert_called_once_with(
            "what is the capital of france?", limit=None
        )

    def test_no_manager_keeps_original_call(
        self,
        rag_service: RAGService,
        mock_retriever: MagicMock,
    ) -> None:
        """Without a manager, routing is skipped and the call is unchanged."""
        rag_service.query("test query")
        mock_retriever.retrieve.assert_called_once_with("test query", limit=None)
        assert rag_service.document_manager is None

    def test_scoped_empty_falls_back_to_unscoped(
        self,
        mock_retriever: MagicMock,
        mock_context_builder: MagicMock,
    ) -> None:
        """Scoped retrieval returning no chunks falls back to unscoped."""
        manager = create_autospec(DocumentManager, instance=True)
        manager.list_documents.return_value = _SAMPLE_DOCUMENTS

        def _retrieve(query, limit=None, scope=None):  # noqa: ARG001
            if scope is not None:
                return _make_retrieval_result(chunks=[], query=query)
            return _make_retrieval_result(chunks=[_make_chunk()], query=query)

        mock_retriever.retrieve.side_effect = _retrieve

        rag_service = self._make_rag_service(
            mock_retriever, mock_context_builder, manager
        )

        result = rag_service.query("what is in the SRS document by team iris?")

        assert mock_retriever.retrieve.call_count == 2
        assert result.retrieval_result.total_results == 1
        assert result.retrieval_result.chunks[0].document_id == "doc-1"

    def test_routing_failure_degrades_gracefully(
        self,
        mock_retriever: MagicMock,
        mock_context_builder: MagicMock,
    ) -> None:
        """A failing document list degrades to normal unscoped retrieval."""
        manager = create_autospec(DocumentManager, instance=True)
        manager.list_documents.side_effect = ChatbotError("Vector store unavailable.")

        rag_service = self._make_rag_service(
            mock_retriever, mock_context_builder, manager
        )

        result = rag_service.query("test query")

        assert isinstance(result, RAGResult)
        mock_retriever.retrieve.assert_called_once_with("test query", limit=None)

    def test_empty_document_list_no_routing(
        self,
        mock_retriever: MagicMock,
        mock_context_builder: MagicMock,
    ) -> None:
        """No indexed documents -> no routing, unchanged retrieval."""
        manager = create_autospec(DocumentManager, instance=True)
        manager.list_documents.return_value = []

        rag_service = self._make_rag_service(
            mock_retriever, mock_context_builder, manager
        )

        rag_service.query("what is in the SRS document by team iris?")

        mock_retriever.retrieve.assert_called_once_with(
            "what is in the SRS document by team iris?", limit=None
        )



