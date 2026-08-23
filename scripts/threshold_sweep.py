"""Read-only confidence-threshold sweep experiment (isolated, no behavior change).

For each question it runs the **real** retrieval+RAG stack once (no LLM
generation, no writes), reports the max retrieved score, the retrieved source
documents, and — purely hypothetically — whether the existing confidence gate
(``is_confident``) would consider the retrieval confident at each of several
thresholds.  The application's configured threshold is never changed; this
script only *evaluates* candidate thresholds against already-produced
retrieval results.

Reuses the production-equivalent harness from ``diag_confidence_gate.py``
(which in turn mirrors ``rag_benchmark.py`` / ``ui.chat_interface``), so there
is no duplicated wiring and no production code is touched.

Question set is explicit and reproducible (line-for-line below) and was written
to match the currently indexed documents; any adjustment made to match a real
filename would be reported in the run output, but none is expected.

Usage:
    python scripts/threshold_sweep.py --no-reranker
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
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import diag_confidence_gate as diag  # noqa: E402  (reused harness/probe)
from src.config import get_settings  # noqa: E402
from src.models.chat import Conversation  # noqa: E402
from src.rag.confidence import compute_retrieval_confidence, is_confident  # noqa: E402
from src.services.chat_service import build_retrieval_query  # noqa: E402

logger = logging.getLogger(__name__)

#: Hypothetical thresholds to evaluate (application threshold is left at 0.6).
THRESHOLDS: list[float] = [0.50, 0.55, 0.60, 0.65, 0.70]

#: Explicit, reproducible (case_id, question, follow_up).  Questions were
#: written against the actually indexed filenames:
#:   merged project.pdf, 0355493_IndustrialTrainingReport_IND60308.pdf,
#:   Company Name.pdf, SRS document by team IRIS.pdf,
#:   Web Application Project Proposal.pdf, Subham_khadgi_CV.pdf
SWEEP_CASES: list[tuple[str, str, str | None]] = [
    # ── Document-specific ──────────────────────────────────────────────
    ("srs_overview", "What is in the SRS document by team IRIS?", None),
    ("industrial_report", "Summarize the industrial training report IND60308.", None),
    ("web_proposal", "What are the objectives of the Web Application Project Proposal?", None),
    ("cv_summary", "What is on Subham Khadgi's CV?", None),
    ("merged_proposal", "What is in the merged project document?", None),
    # ── Generic document-name ──────────────────────────────────────────
    ("cv_alias", "Tell me about the cv document.", None),
    ("srs_alias", "Tell me about the SRS document.", None),
    ("industrial_alias", "What is the industrial training report about?", None),
    ("company_name", "What does the Company Name document contain?", None),
    # ── Content-based (no explicit document name) ──────────────────────
    ("functional_reqs", "What are the functional requirements?", None),
    ("tech_used", "What technologies are used in the project?", None),
    ("tes_content", "In which file is TES described?", None),
    # ── Follow-ups (seeded prior question) ─────────────────────────────
    (
        "follow_up_requirements",
        "What are the functional requirements?",
        "What is in the SRS document by team IRIS?",
    ),
    (
        "follow_up_tech",
        "What technologies are used?",
        "What are the objectives of the Web Application Project Proposal?",
    ),
    # ── Clearly out-of-topic ───────────────────────────────────────────
    ("out_of_topic_france", "What is the capital of France?", None),
    ("out_of_topic_book", "Who wrote To Kill a Mockingbird?", None),
]



def run_case_sweep(
    harness: tuple[Any, Any, Any],
    case: tuple[str, str, str | None],
) -> dict[str, Any]:
    """Retrieve once for a case and evaluate every candidate threshold."""
    rag_service, _, document_manager = harness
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
        **diag.probe_router(document_manager, retrieval_query),
        "per_chunk": [],
        "max_score": None,
        "confident": {},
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
        entry["max_score"] = compute_retrieval_confidence(retrieval_result)
        for threshold in THRESHOLDS:
            entry["confident"][threshold] = bool(
                is_confident(retrieval_result, threshold)
            )
    except Exception as exc:  # noqa: BLE001 - one failing case never aborts
        entry["error"] = f"{type(exc).__name__}: {exc}"

    return entry


def _sources(entry: dict[str, Any]) -> list[str]:
    seen: list[str] = []
    for c in entry["per_chunk"]:
        fn = c["filename"]
        if fn and fn not in seen:
            seen.append(fn)
    return seen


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
    print(f"  sources            : {_sources(entry) or '(none)'}")
    if entry["per_chunk"]:
        parts = []
        for c in entry["per_chunk"]:
            score = "None" if c["score"] is None else round(c["score"], 6)
            parts.append(f"(p{c['page']},{score})")
        print("  per-chunk scores   : " + " ".join(parts))
    else:
        print("  per-chunk scores   : (none)")
    max_score = "None" if entry["max_score"] is None else round(entry["max_score"], 8)
    print(f"  max_score          : {max_score}")
    print("  confident @        : " + "  ".join(
        f"{t:.2f}={'T' if entry['confident'].get(t) else 'F'}" for t in THRESHOLDS
    ))
    if entry["error"]:
        print(f"  error              : {entry['error']}")


def main() -> int:
    parser = argparse.ArgumentParser(prog="threshold_sweep")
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

    print("=" * 78)
    print("Confidence-threshold sweep (read-only, app threshold unchanged)")
    print("=" * 78)
    print(f"  reranker                : {'enabled' if use_reranker else 'disabled'}")
    print(
        f"  app retrieval_confidence_threshold : "
        f"{settings.retrieval_confidence_threshold}"
    )
    print(f"  candidate thresholds    : {THRESHOLDS}")
    print(f"  retrieval_min_score     : {settings.retrieval_min_score}")
    print(f"  retrieval_max_documents : {settings.retrieval_max_documents}")
    print(f"  cases                   : {len(SWEEP_CASES)}")
    print("=" * 78)

    try:
        harness = diag.build_harness(settings, use_reranker=use_reranker)
    except Exception as exc:  # noqa: BLE001
        print(f"\nERROR: failed to build harness: {type(exc).__name__}: {exc}")
        return 1

    entries = [run_case_sweep(harness, case) for case in SWEEP_CASES]

    for entry in entries:
        _print_case(entry)

    # Compact summary: per threshold, how many of the 16 cases would pass.
    print("\n" + "=" * 78)
    print("SUMMARY  (count of cases that would be confident at each threshold)")
    for threshold in THRESHOLDS:
        n = sum(1 for e in entries if e["confident"].get(threshold))
        print(f"    @ {threshold:.2f} -> {n}/{len(entries)} confident")
    print("=" * 78)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
