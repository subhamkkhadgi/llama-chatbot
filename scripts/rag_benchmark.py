"""RAG regression benchmark for the llama-chatbot RAG pipeline.

This script drives the **real, unmodified** retrieval-augmented pipeline
headlessly (no Streamlit UI) so a fixed set of representative questions can be
re-run as a regression / experiment harness.

Pipeline mirror
---------------
The RAG stack is rebuilt inline exactly as the production app wires it in
``src/ui/chat_interface._build_chat_service``:

    Ollama embeddings -> DocumentRetriever (optional MiniLM reranker) ->
    ContextBuilder -> RAGService (with DocumentManager routing) ->
    ChatService (confidence gating + answer-aware citations)

No production module is modified, and nothing imports Streamlit.

Reported metrics (per question)
-------------------------------
- Router decision / scope (optional probe mirroring the deterministic
  DocumentRouter call RAGService runs internally when a manager is wired).
- Retrieved document (source) names and the number of retrieved chunks.
- Citation / source count attached to the generated assistant message.
- RAG success / failure flags, confidence-gate decision (context injected?),
  and the final answer.

General-purpose
---------------
The per-case runner only consumes ``RAGResult`` / ``RetrievalResult`` /
``ChatMessage`` objects.  The router probe is an optional adapter
(``include_router=False`` disables it), so the core metrics are computed
without any reference to ``DocumentRouter`` and the script can be reused for
RAG experiments that do not use document routing.

Usage
-----
    python scripts/rag_benchmark.py                       # full set
    python scripts/rag_benchmark.py --retrieval-only      # retrieval metrics only
    python scripts/rag_benchmark.py --query "..." [--follow-up "..."]
    python scripts/rag_benchmark.py --output report.json  # also write JSON

Requires the same live services as the app: Qdrant, Ollama embeddings, and an
LLM provider for generation (skip generation with ``--retrieval-only``).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Repo-path bootstrap: make ``src`` importable regardless of the CWD used to
# launch this script (e.g. ``python scripts/rag_benchmark.py``).
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import get_settings  # noqa: E402
from src.documents.document_manager import DocumentManager  # noqa: E402
from src.embeddings.factory import create_embedding_provider  # noqa: E402
from src.models.chat import Conversation  # noqa: E402
from src.providers.factory import create_provider  # noqa: E402
from src.rag.confidence import compute_retrieval_confidence, is_confident  # noqa: E402
from src.rag.context_builder import ContextBuilder  # noqa: E402
from src.rag.document_router import DocumentRouter  # noqa: E402
from src.rag.rag_service import RAGService  # noqa: E402
from src.retrieval.reranker import MiniLMReranker  # noqa: E402
from src.retrieval.retriever import DocumentRetriever  # noqa: E402
from src.services.chat_service import ChatService, build_retrieval_query  # noqa: E402
from src.vectorstores.factory import create_vector_store  # noqa: E402

logger = logging.getLogger(__name__)

#: (case_id, question, follow_up).  ``follow_up`` seeds a prior user question
#: so the contextual-retrieval path (``build_retrieval_query``) is exercised.
BENCHMARK_CASES: list[tuple[str, str, str | None]] = [
    ("srs_overview", "What is in the SRS document by team IRIS?", None),
    ("cv_summary", "What is on Subham Khadgi's CV?", None),
    ("cv_alias", "Tell me about the cv document.", None),
    (
        "web_proposal",
        "What are the objectives of the Web Application Project Proposal?",
        None,
    ),
    ("industrial_report", "Summarize the industrial training report IND60308.", None),
    ("company_name", "What does the Company Name document contain?", None),
    ("merged_project", "What is in the merged project?", None),
    ("tes_content", "In which file is TES described?", None),
    ("out_of_topic", "What is the capital of France?", None),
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
    """Build the production-equivalent RAG + chat stack (no Streamlit).

    Mirrors ``ui/chat_interface._build_chat_service``: same factories, same
    retriever/reranker branches, same RAGService wiring, same ChatService
    confidence gating.  Returns ``(rag_service, chat_service, document_manager)``.
    """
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
    """Mirror the deterministic DocumentRouter call RAGService makes internally.

    RAGService rebuilds ``DocumentRouter(documents=list_documents())`` on every
    query and does not expose the resulting scope, so the benchmark opts into an
    equivalent probe.  Returns plain, JSON-safe routing facts.
    """
    documents = document_manager.list_documents()
    route = DocumentRouter(documents=documents).route(query)
    return {
        "router_routed": route.routed,
        "router_scope_document_ids": list(route.scope.document_ids),
        "router_scope_filenames": list(route.scope.filenames),
        "router_confidence": route.confidence,
    }


def _retrieval_metrics(retrieval_result: Any) -> dict[str, Any]:
    """Extract plain, JSON-safe retrieval metrics from a RetrievalResult."""
    metrics: dict[str, Any] = {
        "num_chunks": 0,
        "total_results": 0,
        "retrieved_documents": [],
        "max_score": None,
    }
    if retrieval_result is None:
        return metrics

    chunks = list(getattr(retrieval_result, "chunks", []) or [])
    metrics["num_chunks"] = len(chunks)
    metrics["total_results"] = int(
        getattr(retrieval_result, "total_results", len(chunks))
    )

    seen: set[str] = set()
    for chunk in chunks:
        filename = str(getattr(chunk, "filename", "") or "")
        if filename and filename not in seen:
            seen.add(filename)
            metrics["retrieved_documents"].append(filename)

    metrics["max_score"] = compute_retrieval_confidence(retrieval_result)
    return metrics


def run_case(
    harness: tuple[Any, Any, DocumentManager],
    case: tuple[str, str, str | None],
    *,
    retrieval_only: bool,
    confidence_threshold: float | None,
    include_router: bool,
) -> dict[str, Any]:
    """Execute one question through the real pipeline and collect metrics.

    A fresh ``Conversation`` is used per case so results stay independent.
    Generation runs exactly once through ``ChatService.send_message``; retrieval
    metrics are read from the chat service's captured ``RAGResult`` so no second
    retrieval pass is performed.
    """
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
        "router_routed": None,
        "router_scope_document_ids": [],
        "router_scope_filenames": [],
        "router_confidence": None,
        "retrieval_ok": False,
        "generation_ok": False,
        "rag_succeeded": False,
        "context_injected": False,
        "num_chunks": 0,
        "total_results": 0,
        "retrieved_documents": [],
        "max_score": None,
        "citation_count": 0,
        "citation_sources": [],
        "final_answer": None,
        "error": None,
    }

    if include_router and document_manager is not None:
        try:
            entry.update(probe_router(document_manager, retrieval_query))
        except Exception as exc:  # noqa: BLE001 - a probe failure never aborts a case
            entry["router_error"] = f"{type(exc).__name__}: {exc}"

    try:
        if retrieval_only:
            rag_result = rag_service.query(retrieval_query)
            entry["retrieval_ok"] = True
            entry["rag_succeeded"] = True
            entry.update(_retrieval_metrics(rag_result.retrieval_result))
            entry["context_injected"] = bool(
                is_confident(rag_result.retrieval_result, confidence_threshold)
            )
        else:
            chat_service.send_message(conversation, question)
            entry["generation_ok"] = True
            assistant = conversation.messages[-1]
            entry["final_answer"] = assistant.content
            sources = list(assistant.sources or [])
            entry["citation_count"] = len(sources)
            entry["citation_sources"] = [
                source.filename for source in sources if source.filename
            ]

            last_rag_result = chat_service.last_rag_result
            if last_rag_result is not None:
                entry["retrieval_ok"] = True
                entry.update(
                    _retrieval_metrics(
                        getattr(last_rag_result, "retrieval_result", None)
                    )
                )
                entry["context_injected"] = bool(
                    getattr(chat_service, "_last_context_injected", False)
                )
            entry["rag_succeeded"] = entry["retrieval_ok"] and entry["generation_ok"]
    except Exception as exc:  # noqa: BLE001 - one failing case never aborts the run
        entry["error"] = f"{type(exc).__name__}: {exc}"
        if not retrieval_only:
            last_rag_result = getattr(chat_service, "last_rag_result", None)
            if last_rag_result is not None:
                entry["retrieval_ok"] = True
                entry.update(
                    _retrieval_metrics(
                        getattr(last_rag_result, "retrieval_result", None)
                    )
                )

    return entry


def _print_case(entry: dict[str, Any]) -> None:
    """Pretty-print a single case entry to stdout."""
    print(f"  question           : {entry['question']}")
    if entry.get("follow_up"):
        print(f"  follow-up          : {entry['follow_up']}")
    if entry.get("retrieval_query") != entry["question"]:
        print(f"  retrieval_query    : {entry['retrieval_query']}")
    if entry.get("router_routed") is not None:
        print(
            "  router             : "
            f"routed={entry['router_routed']} "
            f"confidence={entry['router_confidence']} "
            f"ids={entry['router_scope_document_ids'] or []} "
            f"files={entry['router_scope_filenames'] or []}"
        )
    else:
        print("  router             : not probed")
    print(f"  retrieved_documents: {entry['retrieved_documents'] or '(none)'}")
    print(
        f"  chunks             : {entry['num_chunks']} "
        f"(total_results={entry['total_results']}, max_score={entry['max_score']})"
    )
    print(f"  context_injected   : {entry['context_injected']}")
    print(
        f"  citations          : {entry['citation_count']} "
        f"-> {entry['citation_sources'] or '(none)'}"
    )
    print(
        "  rag_succeeded      : "
        f"{entry['rag_succeeded']} "
        f"(retrieval_ok={entry['retrieval_ok']}, "
        f"generation_ok={entry['generation_ok']})"
    )
    if entry.get("router_error"):
        print(f"  router_error       : {entry['router_error']}")
    if entry.get("error"):
        print(f"  error              : {entry['error']}")
    answer = entry.get("final_answer")
    if answer is not None:
        print("  --- final answer ---")
        print("  " + str(answer).replace("\n", "\n  "))


def _model_name(settings: Any) -> str:
    """Return the default model name for the configured LLM provider."""
    if settings.llm_provider == "groq":
        return settings.groq_model
    return settings.ollama_model


def main() -> int:
    """Run the benchmark and report per-question metrics."""
    parser = argparse.ArgumentParser(
        prog="rag_benchmark",
        description=(
            "Run the real RAG pipeline over a fixed set of questions and report "
            "per-question routing / retrieval / citation / answer metrics."
        ),
    )
    parser.add_argument(
        "--query",
        metavar="TEXT",
        help="Run a single ad-hoc question instead of the benchmark set.",
    )
    parser.add_argument(
        "--follow-up",
        metavar="TEXT",
        help=(
            "Seed a prior user question to exercise contextual retrieval "
            "(requires --query)."
        ),
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run retrieval + routing only (no LLM generation).",
    )
    parser.add_argument(
        "--output",
        metavar="PATH",
        help="Also write the full report as JSON to this path.",
    )
    reranker = parser.add_mutually_exclusive_group()
    reranker.add_argument(
        "--reranker",
        dest="use_reranker",
        action="store_true",
        default=None,
        help="Force the reranker branch (overrides RERANKER_ENABLED).",
    )
    reranker.add_argument(
        "--no-reranker",
        dest="use_reranker",
        action="store_false",
        help="Force the non-reranker branch (overrides RERANKER_ENABLED).",
    )
    args = parser.parse_args()

    if args.follow_up and not args.query:
        parser.error("--follow-up requires --query")

    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)-8s %(name)s | %(message)s",
    )

    settings = get_settings()
    use_reranker = (
        settings.reranker_enabled if args.use_reranker is None else args.use_reranker
    )

    cases = [("adhoc", args.query, args.follow_up)] if args.query else BENCHMARK_CASES

    print("=" * 70)
    print("RAG regression benchmark")
    print("=" * 70)
    print(f"  llm_provider         : {settings.llm_provider}")
    print(f"  llm_model            : {_model_name(settings)}")
    print(f"  embedding_provider   : {settings.embedding_provider}")
    print(f"  embedding_model      : {settings.embedding_model}")
    print(
        f"  vector_store         : qdrant "
        f"({settings.qdrant_host}:{settings.qdrant_port}, "
        f"collection={settings.qdrant_collection})"
    )
    if use_reranker:
        print(
            f"  reranker             : {settings.reranker_model} "
            f"(candidate={settings.reranker_candidate_limit}, "
            f"final={settings.reranker_final_limit})"
        )
    else:
        print("  reranker             : disabled")
    print(f"  retrieval_min_score  : {settings.retrieval_min_score}")
    print(f"  retrieval_max_docs   : {settings.retrieval_max_documents}")
    print(f"  confidence_threshold : {settings.retrieval_confidence_threshold}")
    print(
        "  mode                 : "
        + ("retrieval-only" if args.retrieval_only else "full (retrieval + generation)")
    )
    print(f"  cases                : {len(cases)}")
    print("=" * 70)

    try:
        harness = build_harness(settings, use_reranker=use_reranker)
    except Exception as exc:  # noqa: BLE001 - report harness failure and stop
        print(f"\nERROR: failed to build RAG harness: {type(exc).__name__}: {exc}")
        logger.error("Harness build failed", exc_info=True)
        return 1

    entries: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        print(f"\n{'=' * 70}\n[{index:02d}] {case[0]}\n{'=' * 70}")
        entry = run_case(
            harness,
            case,
            retrieval_only=args.retrieval_only,
            confidence_threshold=settings.retrieval_confidence_threshold,
            include_router=True,
        )
        entries.append(entry)
        _print_case(entry)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "llm_provider": settings.llm_provider,
            "llm_model": _model_name(settings),
            "embedding_model": settings.embedding_model,
            "vector_store": (
                f"qdrant://{settings.qdrant_host}:{settings.qdrant_port}/"
                f"{settings.qdrant_collection}"
            ),
            "reranker_enabled": use_reranker,
            "retrieval_min_score": settings.retrieval_min_score,
            "retrieval_max_documents": settings.retrieval_max_documents,
            "confidence_threshold": settings.retrieval_confidence_threshold,
            "mode": "retrieval-only" if args.retrieval_only else "full",
        },
        "cases": entries,
    }

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nReport written to {out_path}")

    succeeded = sum(1 for e in entries if e["rag_succeeded"])
    print(f"\nDone. {succeeded}/{len(entries)} cases succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
