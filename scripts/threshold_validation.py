"""Isolated validation: compare real chatbot behavior at confidence 0.60 vs 0.55.

Global, threshold-based experiment (no document- or question-specific logic).

It retrieves each question ONCE through the real production-equivalent stack and
then, for both hypothetical thresholds (0.60 and 0.55), evaluates the existing
confidence gate on that SAME retrieval and drives the real LLM to produce the
actual final answer and citations for each applicable injection mode.

To keep retrieval constant across thresholds, the tiny generation + citation
path of ``ChatService`` is reconstructed here (using the exact same prompt
template, request builder, ``filter_supporting_chunks`` and ``build_source_refs``
that production uses) rather than calling ``ChatService.send_message`` (which
would re-retrieve internally).  No production file is modified and the
application's configured threshold stays 0.60.

Question set is imported verbatim from ``threshold_sweep.SWEEP_CASES`` (the
exact same 16 explicit questions).  Reusable harness from
``diag_confidence_gate.build_harness``.

This script does NOT judge whether an answer is "better"; it reports the actual
answers, the injection decision, citations and retrieved sources per threshold.

Usage:
    python scripts/threshold_validation.py --no-reranker
"""

from __future__ import annotations

import json
import argparse
import logging
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import diag_confidence_gate as diag  # noqa: E402  (reused harness/probe)
from threshold_sweep import SWEEP_CASES  # noqa: E402  (exact same 16 questions)

from src.config import get_settings  # noqa: E402
from src.models.chat import ChatRequest, Conversation  # noqa: E402
from src.rag.citations import build_source_refs  # noqa: E402
from src.rag.confidence import compute_retrieval_confidence, is_confident  # noqa: E402
from src.rag.evidence import filter_supporting_chunks  # noqa: E402
from src.services.chat_service import (  # noqa: E402
    _RAG_CONTEXT_TEMPLATE,
    build_retrieval_query,
)

logger = logging.getLogger(__name__)

#: The two thresholds under comparison (application threshold stays 0.60).
VALIDATION_THRESHOLDS: list[float] = [0.60, 0.55]

#: Injection modes.
WITH_CONTEXT = "WITH_CONTEXT"
NO_CONTEXT = "NO_CONTEXT"



def _user_message_for(mode: str, context: str, question: str) -> str:
    """Build the exact user message ChatService would send for a mode."""
    if mode == WITH_CONTEXT:
        return _RAG_CONTEXT_TEMPLATE.format(context=context, query=question.strip())
    return question.strip()


def _generate(
    chat_service: Any,
    mode: str,
    context: str,
    question: str,
) -> str:
    """Generate a real answer for one injection mode (mirrors ChatService)."""
    conversation = Conversation()
    user_msg = _user_message_for(mode, context, question)
    conversation.add_user_message(user_msg)
    request = ChatRequest(
        messages=conversation.messages,
        model=chat_service._model,
        system_prompt=chat_service._system_prompt,
        temperature=chat_service._temperature,
        max_tokens=chat_service._max_tokens,
    )
    full: list[str] = []
    for chunk in chat_service._provider.chat(request):
        if chunk.strip():
            full.append(chunk)
    return "".join(full)


def _citations(answer: str, chunks: list[Any]) -> tuple[int, list[str]]:
    """Compute citations the way ChatService._build_cited_response does."""
    supporting = filter_supporting_chunks(answer, chunks)  # min_overlap=0.3
    refs = build_source_refs(supporting)
    return len(refs), [r.filename for r in refs if getattr(r, "filename", "")]


def run_case(
    harness: tuple[Any, Any, Any],
    case: tuple[str, str, str | None],
) -> dict[str, Any]:
    """Retrieve once, then evaluate real behavior at both thresholds."""
    rag_service, chat_service, document_manager = harness
    case_id, question, follow_up = case

    conversation = Conversation()
    if follow_up:
        conversation.add_user_message(follow_up)
    retrieval_query = build_retrieval_query(question, conversation)

    result: dict[str, Any] = {
        "case_id": case_id,
        "question": question,
        "follow_up": follow_up,
        "retrieval_query": retrieval_query,
        **diag.probe_router(document_manager, retrieval_query),
        "sources": [],
        "per_chunk": [],
        "max_score": None,
        "thresholds": {},  # threshold -> full behavior record
        "error": None,
    }

    try:
        rag_result = rag_service.query(retrieval_query)
        retrieval_result = getattr(rag_result, "retrieval_result", None)
        chunks = list(getattr(retrieval_result, "chunks", []) or [])
        context = getattr(rag_result, "context", "") or ""

        src_sorted: list[str] = []
        for c in chunks:
            fn = getattr(c, "filename", "") or ""
            if fn and fn not in src_sorted:
                src_sorted.append(fn)
        result["sources"] = src_sorted
        result["per_chunk"] = [
            (
                getattr(c, "filename", "") or "",
                getattr(c, "page_number", None),
                (
                    float(getattr(c, "score"))
                    if isinstance(getattr(c, "score", None), (int, float))
                    else None
                ),
            )
            for c in chunks
        ]
        result["max_score"] = compute_retrieval_confidence(retrieval_result)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"

    if result["error"] or result["max_score"] is None:
        # No retrieval to work from -> no generation.
        for threshold in VALIDATION_THRESHOLDS:
            result["thresholds"][threshold] = {
                "injected": False,
                "mode": NO_CONTEXT,
                "answer": None,
                "citation_count": 0,
                "citation_sources": [],
            }
        return result

    # Decide which injection modes are actually needed (generate each once).
    mode_of: dict[float, str] = {}
    needed_modes: set[str] = set()
    for threshold in VALIDATION_THRESHOLDS:
        confident = is_confident(retrieval_result, threshold)
        mode = WITH_CONTEXT if confident else NO_CONTEXT
        mode_of[threshold] = mode
        needed_modes.add(mode)

    answers: dict[str, str] = {}
    for mode in sorted(needed_modes):
        try:
            answers[mode] = _generate(chat_service, mode, context, question)
        except Exception as exc:  # noqa: BLE001 - one mode never aborts the run
            answers[mode] = f"<GENERATION ERROR {type(exc).__name__}: {exc}>"

    for threshold in VALIDATION_THRESHOLDS:
        mode = mode_of[threshold]
        answer = answers.get(mode)
        if mode == WITH_CONTEXT and answer is not None:
            citation_count, citation_sources = _citations(answer, chunks)
        else:
            citation_count, citation_sources = 0, []
        result["thresholds"][threshold] = {
            "injected": mode == WITH_CONTEXT,
            "mode": mode,
            "answer": answer,
            "citation_count": citation_count,
            "citation_sources": citation_sources,
        }

    return result



def _print_case(result: dict[str, Any]) -> None:
    t60 = result["thresholds"].get(0.60, {})
    t55 = result["thresholds"].get(0.55, {})

    print("\n" + "=" * 80)
    print(f"  case               : {result['case_id']}")
    print(f"  question           : {result['question']}")
    if result.get("follow_up"):
        print(f"  follow-up          : {result['follow_up']}")
    if result.get("retrieval_query") != result["question"]:
        print(f"  retrieval_query    : {result['retrieval_query']}")
    if "router_error" in result:
        print(f"  router             : ERROR {result['router_error']}")
    else:
        print(
            "  router             : "
            f"routed={result['router_routed']} "
            f"confidence={result['router_confidence']}"
        )
    print(f"  retrieved sources  : {result['sources'] or '(none)'}")
    if result["per_chunk"]:
        print(
            "  per-chunk scores   : "
            + "  ".join(
                f"({fn},p{pg},{None if sc is None else round(sc,6)})"
                for fn, pg, sc in result["per_chunk"]
            )
        )
    else:
        print("  per-chunk scores   : (none)")
    max_score = "None" if result["max_score"] is None else round(result["max_score"], 8)
    print(f"  max_score          : {max_score}")
    print(f"  error              : {result['error']}")

    # Side-by-side header
    print("\n" + "-" * 80)
    print("  COMPARISON 0.60 vs 0.55")
    print("-" * 80)
    print(f"  [0.60] injected={t60.get('injected')} mode={t60.get('mode')} "
          f"citations={t60.get('citation_count')} sources={t60.get('citation_sources') or []}")
    print(f"  [0.55] injected={t55.get('injected')} mode={t55.get('mode')} "
          f"citations={t55.get('citation_count')} sources={t55.get('citation_sources') or []}")
    if t60.get("injected") is False and t55.get("injected") is True:
        print("  >>> BEHAVIOR CHANGE: 0.55 changes NO_CONTEXT -> WITH_CONTEXT")
    print("\n  --- final answer @0.60 ---")
    print("  " + str(t60.get("answer")).replace("\n", "\n  "))
    print("\n  --- final answer @0.55 ---")
    print("  " + str(t55.get("answer")).replace("\n", "\n  "))
    print("=" * 80)


def _load_report(path: Path) -> dict[str, dict[str, Any]]:
    """Load previously completed cases keyed by case_id from a JSON report."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return dict(data) if isinstance(data, dict) else {}
    except (ValueError, OSError):
        return {}


def _save_report(path: Path, report: dict[str, dict[str, Any]]) -> None:
    """Persist the report (incrementally) so timeouts never lose progress."""
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(prog="threshold_validation")
    reranker = parser.add_mutually_exclusive_group()
    reranker.add_argument(
        "--reranker",
        dest="use_reranker",
        action="store_true",
        default=None,
    )
    reranker.add_argument(
        "--no-reranker",
        dest="use_reranker",
        action="store_false",
        default=None,
    )
    parser.add_argument(
        "--out",
        default="thr_validation_report.json",
        help="Incremental JSON report (resume-safe).",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.WARNING, format="%(levelname)-8s %(name)s | %(message)s"
    )
    # Answers may contain non-cp1252 characters; make printing encoding-safe.
    for _stream in (sys.stdout, sys.stderr):
        if _stream is not None:
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001 - not fatal
                pass

    settings = get_settings()
    use_reranker = (
        settings.reranker_enabled if args.use_reranker is None else args.use_reranker
    )

    report_path = Path(args.out)
    report = _load_report(report_path)
    done = set(report.keys())

    print("=" * 80)
    print("Confidence validation: 0.60 vs 0.55 (app threshold UNCHANGED=0.60)")
    print("=" * 80)
    print(f"  reranker      : {'enabled' if use_reranker else 'disabled'}")
    print(f"  llm_provider  : {settings.llm_provider}")
    print(
        f"  llm_model     : "
        f"{settings.groq_model if settings.llm_provider == 'groq' else settings.ollama_model}"
    )
    print(f"  app threshold : {settings.retrieval_confidence_threshold} (unchanged)")
    print(f"  comparing     : {VALIDATION_THRESHOLDS}")
    print(f"  cases         : {len(SWEEP_CASES)}")
    print(f"  already done  : {len(done)}  (resume from existing report)")
    print("=" * 80)

    pending = [case for case in SWEEP_CASES if case[0] not in done]
    if not pending:
        print("\nAll cases already present in report; not re-generating.")
    else:
        try:
            harness = diag.build_harness(settings, use_reranker=use_reranker)
        except Exception as exc:  # noqa: BLE001
            print(f"\nERROR: failed to build harness: {type(exc).__name__}: {exc}")
            return 1
        for case in pending:
            print(f"\n>>> Running case: {case[0]}")
            result = run_case(harness, case)
            report[case[0]] = result
            _save_report(report_path, report)
            _print_case(result)

    # Print the complete comparison from the persisted report.
    results = [report[case[0]] for case in SWEEP_CASES if case[0] in report]
    _print_summary(results, report_path)
    return 0



def _print_summary(results: list[dict[str, Any]], report_path: Path | None = None) -> None:
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    changed: list[str] = []       # NO_CONTEXT@0.60 -> WITH_CONTEXT@0.55
    unchanged: list[str] = []     # same injection decision at both
    for result in results:
        t60 = result["thresholds"].get(0.60, {})
        t55 = result["thresholds"].get(0.55, {})
        if t60.get("injected") is False and t55.get("injected") is True:
            changed.append(result["case_id"])
        else:
            unchanged.append(result["case_id"])

    # Operation-only classification; no subjective quality label.
    print(f"\n  A) BEHAVIOR CHANGED by 0.55 (NO_CONTEXT -> WITH_CONTEXT): {changed or '(none)'}")
    print("     (injection now happens at 0.55 only — see the answers above to judge)")
    print(f"\n  B) UNCHANGED at both thresholds: {unchanged or '(none)'}")

    # Cases where 0.55 injects but NOT via a high-confidence strong hit.
    print("\n  C) POTENTIALLY QUESTIONABLE injection introduced by 0.55:")
    questionable = []
    for result in results:
        t55 = result["thresholds"].get(0.55, {})
        if not t55.get("injected"):
            continue
        if result["max_score"] is None:
            continue
        # > 0.65 means a genuinely strong single hit; <= 0.65 means the injected
        # context rests on a moderate single score -> flag for review.
        if result["max_score"] <= 0.65:
            questionable.append(
                f"{result['case_id']} (max_score={round(result['max_score'], 4)})"
            )
    print(f"     {questionable or '(none — every 0.55-injected case had a strong max score)'}")
    if report_path is not None:
        print(f"  report       : {report_path}")
    print("=" * 80)



if __name__ == "__main__":
    raise SystemExit(main())
