"""Read-only automated retrieval evaluation (copied project only).

Retrieval-only: no LLM generation.  Reuses the production-equivalent stack
from diag_confidence_gate (build_harness / probe_router), the exact production
query builder (build_retrieval_query) and the explicit dataset in
retrieval_eval_cases.  Calls only rag_service.query (retrieval + context
build), never ChatService generation.

Runs each case through the current baseline retrieval and, if available, the
existing reranker mode (use_reranker=True), recording retrieved docs/chunks/
pages/scores, expected-document rank, expected-chunk presence and a
PASS/FAIL/AMBIGUOUS/OUT_OF_TOPIC classification.  Writes a JSON report.

Usage:
    python scripts/retrieval_eval.py                   # baseline + reranker
    python scripts/retrieval_eval.py --modes baseline  # baseline only
"""

from __future__ import annotations

import argparse
import json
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

import diag_confidence_gate as diag  # noqa: E402
from retrieval_eval_cases import CASES  # noqa: E402

from src.config import get_settings  # noqa: E402
from src.models.chat import Conversation  # noqa: E402
from src.rag.confidence import compute_retrieval_confidence  # noqa: E402
from src.services.chat_service import build_retrieval_query  # noqa: E402

logger = logging.getLogger(__name__)


def _build_retrieval_query(question: str, follow_up: str | None) -> str:
    conversation = Conversation()
    if follow_up:
        conversation.add_user_message(follow_up)
    return build_retrieval_query(question, conversation)


def _keyword_hit(chunk_text: str, keywords: list[str]) -> bool:
    low = (chunk_text or "").lower()
    return any(k.lower() in low for k in keywords)


def evaluate_case(rag_service: Any, document_manager: Any, case: dict[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "follow_up": case.get("follow_up"),
        "ambiguous": case.get("ambiguous", False),
        "out_of_topic": case.get("out_of_topic", False),
        "expected_document": case.get("expected_document"),
        "retrieval_query": None,
        "router": None,
        "retrieved_documents": [],
        "chunks": [],
        "max_score": None,
        "expected_document_rank": None,
        "expected_chunk_found": "UNKNOWN",
        "result": None,
        "weakness": None,
        "error": None,
    }
    try:
        entry["retrieval_query"] = _build_retrieval_query(case["question"], case.get("follow_up"))
        entry["router"] = diag.probe_router(document_manager, entry["retrieval_query"])
        rag_result = rag_service.query(entry["retrieval_query"])
        retrieval_result = getattr(rag_result, "retrieval_result", None)
        chunks = list(getattr(retrieval_result, "chunks", []) or [])
        entry["max_score"] = compute_retrieval_confidence(retrieval_result)

        seen_docs: list[str] = []
        for c in chunks:
            fn = getattr(c, "filename", "") or ""
            if fn and fn not in seen_docs:
                seen_docs.append(fn)
            entry["chunks"].append(
                {
                    "filename": fn,
                    "document_id": getattr(c, "document_id", ""),
                    "chunk_index": getattr(c, "chunk_index", None),
                    "page": getattr(c, "page_number", None),
                    "score": (
                        float(getattr(c, "score"))
                        if isinstance(getattr(c, "score", None), (int, float))
                        else None
                    ),
                    "text_preview": (getattr(c, "text", "") or "")[:120],
                }
            )
        entry["retrieved_documents"] = seen_docs

        expected = case.get("expected_document")
        for i, c in enumerate(chunks, start=1):
            if (getattr(c, "filename", "") or "") == expected:
                entry["expected_document_rank"] = i
                break

        keywords = case.get("expected_keywords") or []
        if keywords:
            hit = any(_keyword_hit(getattr(c, "text", ""), keywords) for c in chunks)
            entry["expected_chunk_found"] = "YES" if hit else "NO"
        else:
            entry["expected_chunk_found"] = "UNKNOWN"
    except Exception as exc:  # noqa: BLE001 - one case never aborts a mode
        entry["error"] = f"{type(exc).__name__}: {exc}"

    entry["result"], entry["weakness"] = _classify(case, entry)
    return entry


def _classify(case: dict[str, Any], entry: dict[str, Any]) -> tuple[str, str | None]:
    if entry["error"]:
        return "FAIL", "retrieval_error"
    if case.get("out_of_topic"):
        note = (
            "high_retrieval_score"
            if entry["max_score"] is not None and entry["max_score"] >= 0.55
            else "irrelevant_low_score"
        )
        return "OUT_OF_TOPIC", note
    if case.get("ambiguous"):
        valid = list(case.get("valid_documents") or [])
        if case.get("expected_document"):
            valid.append(case["expected_document"])
        present = any(d in entry["retrieved_documents"] for d in valid if d)
        return ("AMBIGUOUS", "valid_doc_present" if present else "no_valid_doc_retrieved")
    if entry["expected_document_rank"] is None:
        return "FAIL", "expected_doc_missing"
    if case.get("expected_keywords") and entry["expected_chunk_found"] == "NO":
        return "FAIL", "expected_doc_present_but_keyword_chunk_missing"
    return "PASS", None


def _print_case(entry: dict[str, Any], mode: str) -> None:
    print(f"  [{mode}] {entry['id']} ({entry['category']})")
    print(f"    question            : {entry['question']}")
    if entry.get("follow_up"):
        print(f"    follow_up           : {entry['follow_up']}")
    print(f"    retrieval_query     : {entry.get('retrieval_query')}")
    print(f"    expected_document   : {entry.get('expected_document')}")
    print(f"    retrieved_documents : {entry.get('retrieved_documents')}")
    print(f"    top_score           : {entry.get('max_score')}")
    print(f"    expected_doc_rank   : {entry.get('expected_document_rank')}")
    print(f"    expected_chunk_found: {entry.get('expected_chunk_found')}")
    print(f"    result              : {entry.get('result')}  (weakness={entry.get('weakness')})")
    if entry.get("error"):
        print(f"    error               : {entry['error']}")


def _summarize(entries: list[dict[str, Any]], use_reranker: bool) -> dict[str, Any]:
    total = len(entries)
    pass_ids = [e["id"] for e in entries if e["result"] == "PASS"]
    fail_ids = [e["id"] for e in entries if e["result"] == "FAIL"]
    amb_ids = [e["id"] for e in entries if e["result"] == "AMBIGUOUS"]
    oot_ids = [e["id"] for e in entries if e["result"] == "OUT_OF_TOPIC"]

    # Doc retrieval correctness only for non-ambiguous, non-out-of-topic.
    graded = [e for e in entries if e["result"] in ("PASS", "FAIL")]
    correct_doc = [
        e["id"] for e in graded if e["expected_document_rank"] is not None
    ]
    wrong_doc = [e["id"] for e in graded if e["expected_document_rank"] is None]

    by_cat: dict[str, dict[str, int]] = {}
    for e in entries:
        c = e["category"]
        by_cat.setdefault(c, {"pass": 0, "fail": 0, "amb": 0, "oot": 0})
        if e["result"] == "PASS":
            by_cat[c]["pass"] += 1
        elif e["result"] == "FAIL":
            by_cat[c]["fail"] += 1
        elif e["result"] == "AMBIGUOUS":
            by_cat[c]["amb"] += 1
        else:
            by_cat[c]["oot"] += 1

    amb_ok = [e["id"] for e in entries if e["result"] == "AMBIGUOUS"
              and e["weakness"] == "valid_doc_present"]
    oot_high = [e["id"] for e in entries if e["result"] == "OUT_OF_TOPIC"
                and e["weakness"] == "high_retrieval_score"]
    missing_doc = [e["id"] for e in entries if e["weakness"] == "expected_doc_missing"]
    missing_chunk = [
        e["id"] for e in entries
        if e["weakness"] == "expected_doc_present_but_keyword_chunk_missing"
    ]

    return {
        "mode": "reranker" if use_reranker else "baseline",
        "total": total,
        "pass": len(pass_ids),
        "fail": len(fail_ids),
        "pass_ids": pass_ids,
        "fail_ids": fail_ids,
        "ambiguous": len(amb_ids),
        "ambiguous_ids": amb_ids,
        "ambiguous_valid_doc_present": len(amb_ok),
        "out_of_topic": len(oot_ids),
        "out_of_topic_high_score": len(oot_high),
        "correct_doc_retrieval": len(correct_doc),
        "incorrect_doc_retrieval": len(wrong_doc),
        "missing_doc": missing_doc,
        "missing_chunk": missing_chunk,
        "by_category": by_cat,
    }


def _print_summary(summary: dict[str, Any]) -> None:
    s = summary
    print("=" * 78)
    print(f"SUMMARY [{s['mode']}]  total={s['total']}")
    print(f"  PASS                   : {s['pass']}  {s['pass_ids']}")
    print(f"  FAIL                   : {s['fail']}  {s['fail_ids']}")
    print(f"  AMBIGUOUS              : {s['ambiguous']} (valid doc present in {s['ambiguous_valid_doc_present']})")
    print(f"  OUT_OF_TOPIC           : {s['out_of_topic']} (high retrieval score in {s['out_of_topic_high_score']})")
    print(f"  correct doc retrieval  : {s['correct_doc_retrieval']}")
    print(f"  incorrect doc retrieval: {s['incorrect_doc_retrieval']}")
    print(f"  weakness expected_doc_missing        : {s['missing_doc'] or '(none)'}")
    print(f"  weakness doc_present_but_chunk_missing: {s['missing_chunk'] or '(none)'}")
    print("  by category:")
    for cat, counts in s["by_category"].items():
        print(f"      {cat:<20} pass={counts['pass']} fail={counts['fail']} "
              f"amb={counts['amb']} oot={counts['oot']}")
    print("=" * 78)


def main() -> int:
    parser = argparse.ArgumentParser(prog="retrieval_eval")
    parser.add_argument(
        "--modes",
        default="baseline,reranker",
        help="Comma-separated retrieval modes: baseline,reranker",
    )
    parser.add_argument(
        "--out",
        default="retrieval_eval_report.json",
        help="Path for the JSON report.",
    )
    parser.add_argument(
        "--reranker-final-limit",
        type=int,
        default=None,
        help="In-memory override for reranker_final_limit (does not persist).",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.WARNING, format="%(levelname)-8s %(name)s | %(message)s"
    )
    for _stream in (sys.stdout, sys.stderr):
        if _stream is not None:
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass

    settings = get_settings()

    # In-memory override for reranker_final_limit experiment -- does not persist
    if args.reranker_final_limit is not None:
        settings.reranker_final_limit = args.reranker_final_limit

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not modes:
        modes = ["baseline"]

    print("=" * 78)
    print("Retrieval evaluation (read-only, no LLM generation)")
    print(f"  confidence_threshold : {settings.retrieval_confidence_threshold}")
    print(f"  modes                : {modes}")
    print(f"  cases                : {len(CASES)}")
    print("=" * 78)

    report: dict[str, Any] = {
        "config": {
            "confidence_threshold": settings.retrieval_confidence_threshold,
            "retrieval_min_score": settings.retrieval_min_score,
            "retrieval_max_documents": settings.retrieval_max_documents,
        },
        "modes": {},
    }

    for mode in modes:
        use_reranker = mode == "reranker"
        label = "reranker" if use_reranker else "baseline"
        print(f"\n{'=' * 78}\nMODE: {label}\n{'=' * 78}")
        try:
            harness = diag.build_harness(settings, use_reranker=use_reranker)
        except Exception as exc:  # noqa: BLE001
            print(f"[error] harness build failed for {label}: {type(exc).__name__}: {exc}")
            report["modes"][label] = {"unavailable": f"{type(exc).__name__}: {exc}"}
            continue
        rag_service, _, document_manager = harness
        entries = [evaluate_case(rag_service, document_manager, c) for c in CASES]
        summary = _summarize(entries, use_reranker)
        report["modes"][label] = {"entries": entries, "summary": summary}
        for e in entries:
            _print_case(e, label)
        _print_summary(summary)

    out_path = Path(args.out)
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nReport written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
