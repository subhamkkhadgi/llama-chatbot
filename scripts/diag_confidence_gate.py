"""Read-only diagnostic: inspect the RAG confidence / context-injection gate.

Investigation-only script.  It mirrors the production RAG stack exactly as
``scripts/rag_benchmark.py`` does (and as ``ui/chat_interface`` wires it) but,
for each case, prints the *intermediate* confidence-related values the current
code actually uses — not just the final ``context_injected`` boolean:

    - the per-chunk ``(filename, score)`` list from retrieval
    - ``compute_retrieval_confidence`` (the max chunk score) as used by the gate
    - the configured ``retrieval_confidence_threshold``
    - ``is_confident(...)`` (max score >= threshold)
    - the ``context_injected`` flag ChatService actually sets
    - the DocumentRouter ``routed`` / ``confidence`` (record only — it does NOT
      feed the injection gate)

It runs the real retrieval+RAG pipeline (no LLM generation), so it needs the
live services (Qdrant + Ollama embeddings) but not the LLM provider.

This script does NOT modify any production module, does NOT change any
threshold or configuration, and writes no state.

Usage:
    python scripts/diag_confidence_gate.py --no-reranker
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import get_settings  # noqa: E402
from src.documents.document_manager import DocumentManager  # noqa: E402
from src.embeddings.factory import create_embedding_provider  # noqa: E402
from src.models.chat import Conversation  # noqa: E402
from src.rag.confidence import compute_retrieval_confidence, is_confident  # noqa: E402
from src.rag.context_builder import ContextBuilder  # noqa: E402
from src.rag.document_router import DocumentRouter  # noqa: E402
from src.rag.rag_service import RAGService  # noqa: E402
from src.retrieval.reranker import MiniLMReranker  # noqa: E402
from src.retrieval.retriever import DocumentRetriever  # noqa: E402
from src.services.chat_service import ChatService, build_retrieval_query  # noqa: E402
from src.vectorstores.factory import create_vector_store  # noqa: E402

logger = logging.getLogger(__name__)

#: (case_id, question, follow_up) — same six cases under investigation.
CASES: list[tuple[str, str, str | None]] = [
    ("srs_overview", "What is in the SRS document by team IRIS?", None),
    ("cv_alias", "Tell me about the cv document.", None),
    ("company_name", "What does the Company Name document contain?", None),
    ("web_proposal", "What are the objectives of the Web Application Project Proposal?", None),
    ("industrial_report", "Summarize the industrial training report IND60308.", None),
    (
        "follow_up_requirements",
        "What are the functional requirements?",
        "What is in the SRS document by team IRIS?",
    ),
]


def build_harness(
    settings: Any,
    *,
    use_reranker: bool,
) -> tuple[Any, Any, DocumentManager]:
    """Mirror ``rag_benchmark.build_harness`` (production-equivalent stack)."""
    embedding_provider = create_embedding_provider(
        settings.embedding_provider, settings
    )
    vector_store = create_vector_store("qdrant", settings)
    document_manager = DocumentManager(vector_store=vector_store)

    if use_reranker:
        retriever = DocumentRetriever(
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            default_limit=settings.reranker_candidate_limit,
            min_score=None,
            max_documents=0,
        )
        reranker = MiniLMReranker(model_name=settings.reranker_model)
        candidate_limit = settings.reranker_candidate_limit
    else:
        retriever = DocumentRetriever(
            embedding_provider=embedding_provider,
            vector_store=vector_store,
        )
        reranker = None
        candidate_limit = None

    context_builder = ContextBuilder()
    rag_service = RAGService(
        retriever=retriever,
        context_builder=context_builder,
        reranker=reranker,
        candidate_limit=candidate_limit,
        final_limit=settings.reranker_final_limit,
        document_manager=document_manager,
    )

    # ChatService is built only to read its real ``_last_context_injected`` flag
    # after driving the enrichment path; LLM generation is never invoked.
    from src.providers.factory import create_provider  # noqa: PLC0415

    provider = create_provider(settings.llm_provider, settings)
    model = (
        settings.groq_model
        if settings.llm_provider == "groq"
        else settings.ollama_model
    )
    chat_service = ChatService(
        provider=provider,
        model=model,
        system_prompt=settings.default_system_prompt,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
        rag_service=rag_service,
        confidence_threshold=settings.retrieval_confidence_threshold,
    )

    return rag_service, chat_service, document_manager


def probe_router(document_manager: DocumentManager, query: str) -> dict[str, Any]:
    """Mirror the deterministic DocumentRouter call RAGService makes internally."""
    try:
        documents = document_manager.list_documents()
        route = DocumentRouter(documents=documents).route(query)
        return {
            "router_routed": route.routed,
            "router_confidence": route.confidence,
            "router_scope_filenames": list(route.scope.filenames),
        }
    except Exception as exc:  # noqa: BLE001 - probe failure never aborts
        return {"router_error": f"{type(exc).__name__}: {exc}"}


def run_case_diag(
    harness: tuple[Any, Any, DocumentManager],
    case: tuple[str, str, str | None],
    *,
    confidence_threshold: float | None,
) -> dict[str, Any]:
    """Retrieve for one case and report every intermediate value the gate uses."""
    rag_service, chat_service, document_manager = harness
    case_id, question, follow_up = case

    conversation = Conversation()
    if follow_up:
        conversation.add_user_message(follow_up)
    retrieval_query = build_retrieval_query(question, conversation)

    entry: dict[str, Any] = {
        "case_id": case_id,
        "question": question,
        "follow_up": follow_up,
        "retrieval_query": retrieval_query,
        **probe_router(document_manager, retrieval_query),
        "per_chunk": [],
        "max_score": None,
        "confidence_threshold": confidence_threshold,
        "confidence": None,
        "is_confident": None,
        "context_injected": None,
        "error": None,
    }

    try:
        rag_result = rag_service.query(retrieval_query)
        retrieval_result = getattr(rag_result, "retrieval_result", None)
        chunks = list(getattr(retrieval_result, "chunks", []) or [])

        entry["per_chunk"] = [
            {
                "filename": getattr(c, "filename", "") or "",
                "page": getattr(c, "page_number", None),
                "score": (
                    float(getattr(c, "score"))
                    if isinstance(getattr(c, "score", None), (int, float))
                    else None
                ),
            }
            for c in chunks
        ]

        # The exact values the gate consumes (src/rag/confidence.py).
        entry["max_score"] = compute_retrieval_confidence(retrieval_result)
        entry["confidence"] = compute_retrieval_confidence(retrieval_result)
        entry["is_confident"] = bool(
            is_confident(retrieval_result, confidence_threshold)
        )
    except Exception as exc:  # noqa: BLE001 - one failing case never aborts
        entry["error"] = f"{type(exc).__name__}: {exc}"
        return entry

    # Confirm the real injection flag ChatService would set, by driving the exact
    # enrichment path send_message uses (retrieval + gate) without LLM generation.
    try:
        chat_service._enrich_with_context(question, conversation)  # noqa: SLF001 - diagnostic
        entry["context_injected"] = bool(chat_service._last_context_injected)  # noqa: SLF001 - diagnostic
    except Exception as exc:  # noqa: BLE001
        entry["error"] = f"enrich: {type(exc).__name__}: {exc}"
    return entry


def _print_case(entry: dict[str, Any]) -> None:
    print(f"\n  case               : {entry['case_id']}")
    print(f"  question           : {entry['question']}")
    if entry.get("follow_up"):
        print(f"  follow-up          : {entry['follow_up']}")
    if entry.get("retrieval_query") != entry["question"]:
        print(f"  retrieval_query    : {entry['retrieval_query']}")
    if "router_error" in entry:
        print(f"  router             : ERROR {entry['router_error']}")
    else:
        print(
            "  router             : "
            f"routed={entry['router_routed']} "
            f"confidence={entry['router_confidence']} "
            f"files={entry.get('router_scope_filenames') or []}"
        )
    print("  per-chunk scores   :")
    if entry["per_chunk"]:
        for i, c in enumerate(entry["per_chunk"], 1):
            score = "None" if c["score"] is None else round(c["score"], 6)
            print(f"      {i}. {c['filename']} (page={c['page']}) score={score}")
    else:
        print("      (none)")
    max_score = "None" if entry["max_score"] is None else round(entry["max_score"], 8)
    print(f"  max_score (used)   : {max_score}")
    print(f"  threshold (used)   : {entry['confidence_threshold']}")
    print(
        f"  is_confident       : {entry['is_confident']}  "
        f"(max_score >= {entry['confidence_threshold']})"
    )
    print(f"  context_injected   : {entry['context_injected']}  (ChatService flag)")
    if entry["error"]:
        print(f"  error              : {entry['error']}")


def main() -> int:
    parser = argparse.ArgumentParser(prog="diag_confidence_gate")
    reranker = parser.add_mutually_exclusive_group()
    reranker.add_argument(
        "--reranker",
        dest="use_reranker",
        action="store_true",
        default=None,
        help="Force the reranker branch.",
    )
    reranker.add_argument(
        "--no-reranker",
        dest="use_reranker",
        action="store_false",
        default=None,
        help="Force the non-reranker branch (matches the baseline).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING, format="%(levelname)-8s %(name)s | %(message)s"
    )

    settings = get_settings()
    use_reranker = (
        settings.reranker_enabled if args.use_reranker is None else args.use_reranker
    )

    print("=" * 70)
    print("RAG confidence-gate diagnostic")
    print("=" * 70)
    print(f"  reranker                : {'enabled' if use_reranker else 'disabled'}")
    print(
        f"  retrieval_confidence_threshold : "
        f"{settings.retrieval_confidence_threshold}"
    )
    print(f"  retrieval_min_score     : {settings.retrieval_min_score}")
    print(f"  retrieval_max_documents : {settings.retrieval_max_documents}")
    print(f"  cases                   : {len(CASES)}")
    print("=" * 70)

    try:
        harness = build_harness(settings, use_reranker=use_reranker)
    except Exception as exc:  # noqa: BLE001
        print(f"\nERROR: failed to build harness: {type(exc).__name__}: {exc}")
        return 1

    for case in CASES:
        entry = run_case_diag(
            harness,
            case,
            confidence_threshold=settings.retrieval_confidence_threshold,
        )
        _print_case(entry)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

