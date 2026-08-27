"""Unit tests for DocumentRouter.

Validates the current deterministic, LLM-free routing behavior:
exact filename matching, multi-token project-name matching, TES/content
queries, single-token matches, tie-breaking, threshold boundaries,
aliases, stopwords, scope correctness, and filename normalization.

Documents are plain dicts with 'filename' and 'document_id' keys,
matching DocumentManager.list_documents() return format.
"""

from __future__ import annotations

import pytest

from src.rag.document_router import DocumentRouter, RouteResult
from src.retrieval.models import DocumentScope


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def sample_documents() -> list[dict[str, object]]:
    """Document records as plain dicts (DocumentManager format)."""
    return [
        {"document_id": "doc-1", "filename": "SRS document by team IRIS.pdf"},
        {"document_id": "doc-2", "filename": "Outdoor Gear Hub Project.pdf"},
        {"document_id": "doc-3", "filename": "technologies used in systems.pdf"},
        {"document_id": "doc-4", "filename": "annual_report.pdf"},
    ]


@pytest.fixture
def router(sample_documents: list[dict[str, object]]) -> DocumentRouter:
    """A router pre-loaded with sample documents."""
    return DocumentRouter(documents=sample_documents)


# ---------------------------------------------------------------------------
# 1. Exact filename / document-name match
# ---------------------------------------------------------------------------
class TestExactFilenameMatch:
    """Full normalized filename in query -> +3.0 base + per-token scores."""

    def test_srs_full_filename_routes(self, router: DocumentRouter) -> None:
        result = router.route("what is in the SRS document by team iris?")
        assert isinstance(result, RouteResult)
        assert result.routed is True
        # Score is token-only: srs+by+team+iris = 4.0. The `.pdf` extension
        # is retained in the normalized filename ('srs document by team iris
        # pdf'), so the +3.0 full-filename bonus does not fire (query has no
        # 'pdf' token). 'document' and 'pdf' are stopwords (skipped).
        assert result.confidence == pytest.approx(4.0)
        assert result.scope.document_ids == ["doc-1"]
        assert result.scope.filenames == ["SRS document by team IRIS.pdf"]


# ---------------------------------------------------------------------------
# 2. Multi-token project-name match
# ---------------------------------------------------------------------------
class TestMultiTokenProjectName:
    """Query mentioning multiple filename tokens routes."""

    def test_outdoor_gear_hub_routes(self, router: DocumentRouter) -> None:
        result = router.route("what are the objectives of Outdoor Gear Hub?")
        assert result.routed is True
        assert result.confidence == pytest.approx(3.0)
        assert result.scope.document_ids == ["doc-2"]


# ---------------------------------------------------------------------------
# 3. TES / content query (should NOT route by filename)
# ---------------------------------------------------------------------------
class TestTESContentQuery:
    """TES is content, not a filename token -> no routing."""

    def test_tes_query_not_routed(self, router: DocumentRouter) -> None:
        result = router.route("in which file is TES")
        assert result.routed is False
        assert result.confidence == pytest.approx(0.0)
        assert result.scope.is_empty is True


# ---------------------------------------------------------------------------
# 4. Generic query with no filename match
# ---------------------------------------------------------------------------
class TestNoFilenameMatch:
    """Queries with no filename-token overlap fall back to semantic retrieval."""

    def test_generic_queries_not_routed(self, router: DocumentRouter) -> None:
        # These queries contain no tokens present in any sample filename, so
        # none of the documents score at or above the threshold.
        for q in ("what is the capital of france?", "tell me about astronomy"):
            result = router.route(q)
            assert result.routed is False
            assert result.confidence == pytest.approx(0.0)
            assert result.scope.is_empty is True

    def test_generic_token_overlap_routes(self, router: DocumentRouter) -> None:
        """Current behavior: literal filename-token overlap can trigger routing.

        'technologies used in systems.pdf' has tokens 'technologies' and 'used'
        which both appear literally in 'what technologies are used?' (neither is
        a stopword), scoring +2.0 which meets the threshold. This documents the
        router's actual behavior, not an intended design.
        """
        result = router.route("what technologies are used?")

        assert result.routed is True
        assert result.confidence == pytest.approx(2.0)
        assert result.scope.document_ids == ["doc-3"]


# ---------------------------------------------------------------------------
# 5. Single-token filename match (false-positive demonstration)
# ---------------------------------------------------------------------------
class TestSingleTokenMatch:
    """Single non-aliased token at threshold (>=) -> routes."""

    def test_single_token_routes(self) -> None:
        docs = [{"document_id": "doc-a", "filename": "meeting notes.pdf"}]
        r = DocumentRouter(documents=docs)
        result = r.route("what is in the meeting")
        assert result.routed is True
        assert result.confidence == pytest.approx(1.0)
        assert result.scope.document_ids == ["doc-a"]


# ---------------------------------------------------------------------------
# 6. Multiple documents where one has the highest score
# ---------------------------------------------------------------------------
class TestHighestScoreWins:
    """When multiple docs match, the highest scorer wins."""

    def test_highest_score_doc_selected(self, router: DocumentRouter) -> None:
        result = router.route("what are the objectives of Outdoor Gear Hub?")
        assert result.scope.document_ids == ["doc-2"]
        assert "doc-1" not in result.scope.document_ids


# ---------------------------------------------------------------------------
# 7. Equal-score tie behavior
# ---------------------------------------------------------------------------
class TestTieBreak:
    """Equal scores -> first in list wins (strict > comparison)."""

    def test_tie_first_document_wins(self) -> None:
        docs = [
            {"document_id": "doc-first", "filename": "meeting notes.pdf"},
            {"document_id": "doc-second", "filename": "meeting agenda.pdf"},
        ]
        r = DocumentRouter(documents=docs)
        result = r.route("what is in the meeting")
        assert result.routed is True
        assert result.scope.document_ids == ["doc-first"]


# ---------------------------------------------------------------------------
# 8-9. Threshold boundary behavior
# ---------------------------------------------------------------------------
class TestThresholdBoundary:
    """Routing uses best_score >= threshold; selection uses score > best_score."""

    def test_score_at_threshold_routes(self) -> None:
        docs = [{"document_id": "doc-t", "filename": "meeting notes.pdf"}]
        r = DocumentRouter(documents=docs)
        result = r.route("what is in the meeting")
        assert result.routed is True
        assert result.confidence == pytest.approx(1.0)

    def test_below_threshold_does_not_route(self, router: DocumentRouter) -> None:
        # No filename tokens overlap -> best score 0.0 < threshold 1.0.
        result = router.route("what is the capital of france?")
        assert result.routed is False
        assert result.confidence == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 10-11. Empty document list / empty query
# ---------------------------------------------------------------------------
class TestEmptyInputs:
    """No documents or empty/whitespace queries -> not routed."""

    def test_no_documents_not_routed(self) -> None:
        # Both an explicit empty list and the default (None -> []) hit the
        # same early-return path before any scoring occurs.
        for r in (DocumentRouter(documents=[]), DocumentRouter()):
            result = r.route("anything")
            assert result.routed is False
            assert result.confidence == pytest.approx(0.0)
            assert result.scope.is_empty is True

    def test_empty_and_whitespace_queries_not_routed(
        self, router: DocumentRouter
    ) -> None:
        assert router.route("").routed is False
        assert router.route("   ").routed is False
        assert router.route("   ").scope.is_empty is True


# ---------------------------------------------------------------------------
# 12-13. Document aliases (cv/resume, proposal/report)
# ---------------------------------------------------------------------------
class TestFilenameAliases:
    """Alias rules add +1.5; aliased tokens also get +1.0 token score = 2.5."""

    def test_cv_and_resume_aliases(self) -> None:
        docs = [
            {"document_id": "doc-cv", "filename": "cv_2024.pdf"},
            {"document_id": "doc-resume", "filename": "job candidate resume.pdf"},
        ]
        r = DocumentRouter(documents=docs)
        assert r.route("what is on your cv").confidence == pytest.approx(2.5)
        result = r.route("i need the resume")
        assert result.routed is True
        assert result.confidence == pytest.approx(2.5)
        assert result.scope.document_ids == ["doc-resume"]

    def test_proposal_and_report_aliases(self) -> None:
        docs = [
            {"document_id": "doc-p", "filename": "project proposal.pdf"},
            {"document_id": "doc-r", "filename": "annual report.pdf"},
        ]
        r = DocumentRouter(documents=docs)
        assert r.route("show me the proposal").confidence == pytest.approx(2.5)
        assert r.route("what is in the report").confidence == pytest.approx(2.5)

    def test_alias_token_required_in_filename(self) -> None:
        """Query has 'cv' but filename lacks cv/resume token -> no match."""
        docs = [{"document_id": "doc-c", "filename": "candidate_info.pdf"}]
        r = DocumentRouter(documents=docs)
        result = r.route("what is on your cv")
        assert result.routed is False
        assert result.scope.is_empty is True


# ---------------------------------------------------------------------------
# 14. Stopword filtering
# ---------------------------------------------------------------------------
class TestStopwordFiltering:
    """Common stopwords (document, file, etc.) are never scored."""

    def test_stopwords_not_scored(self) -> None:
        docs = [
            {"document_id": "doc-s", "filename": "important document.pdf"},
            {"document_id": "doc-f", "filename": "special file.pdf"},
        ]
        r = DocumentRouter(documents=docs)
        assert r.route("what is the document").routed is False
        assert r.route("tell me about this file").routed is False


# ---------------------------------------------------------------------------
# 15-16. Scope correctness
# ---------------------------------------------------------------------------
class TestScopeCorrectness:
    """Verify DocumentScope contents on routed and unrouted outcomes."""

    def test_routed_scope_has_ids(self, router: DocumentRouter) -> None:
        result = router.route("what is in the SRS document by team iris?")
        assert isinstance(result.scope, DocumentScope)
        assert result.scope.document_ids == ["doc-1"]
        assert result.scope.filenames == ["SRS document by team IRIS.pdf"]
        assert result.scope.is_empty is False

    def test_unrouted_scope_empty(self, router: DocumentRouter) -> None:
        result = router.route("what is the capital of france?")
        assert result.scope.is_empty is True
        assert result.scope.document_ids == []
        assert result.scope.filenames == []


# ---------------------------------------------------------------------------
# 17. Custom threshold behavior
# ---------------------------------------------------------------------------
class TestCustomThreshold:
    """Custom threshold changes what counts as a confident route."""

    def test_blocks_single_token_allows_alias(self) -> None:
        docs_m = [{"document_id": "doc-m", "filename": "meeting notes.pdf"}]
        r = DocumentRouter(documents=docs_m, threshold=2.0)
        assert r.route("what is in the meeting").routed is False

        docs_r = [{"document_id": "doc-r", "filename": "annual report.pdf"}]
        r2 = DocumentRouter(documents=docs_r, threshold=2.0)
        result = r2.route("what is in the report")
        assert result.routed is True
        assert result.confidence == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# 18. Filename normalization
# ---------------------------------------------------------------------------
class TestFilenameNormalization:
    """Underscores are normalized to spaces; `.pdf` extension is retained."""

    def test_underscored_filename_token_match(self) -> None:
        docs = [{"document_id": "doc-u", "filename": "project_charter.pdf"}]
        r = DocumentRouter(documents=docs)
        result = r.route("tell me about the project charter")
        # Normalized filename is 'project charter pdf' (underscore -> space,
        # '.pdf' retained). The query lacks 'pdf', so the +3.0 full-filename
        # bonus does not fire; only tokens 'project' and 'charter' match = 2.0.
        assert result.routed is True
        assert result.confidence == pytest.approx(2.0)



# ---------------------------------------------------------------------------
# 19. URL-filename token matching (word-boundary, not substring)
# ---------------------------------------------------------------------------
class TestURLFilenameMatching:
    """URL tokens must match complete query words, never substrings.

    Website ingestion stores the URL verbatim as the document filename, so it
    normalizes to tokens like {'https', 'en', 'wikipedia', 'org', 'wiki',
    ...}.  A substring test would match the short token 'en' inside ordinary
    words such as 'mentioned' or 'document', creating a false routing point
    that can tie -- and then win only by document ordering.
    """

    _WEB = "https://en.wikipedia.org/wiki/Retrieval-augmented_generation"
    _SRS = "SRS document by team IRIS.pdf"

    def _docs_web_first(self) -> list[dict[str, object]]:
        # Mimic DocumentManager ordering (created_at desc): the website was
        # ingested most recently, so it appears first in the router's list.
        return [
            {"document_id": "doc-web", "filename": self._WEB},
            {"document_id": "doc-srs", "filename": self._SRS},
        ]

    def test_srs_wins_over_url_when_web_doc_is_first(self) -> None:
        """Query 2: SRS doc scores 1.0; the URL doc must NOT tie via 'en'."""
        r = DocumentRouter(documents=self._docs_web_first())
        result = r.route("What technologies are mentioned in the SRS document?")
        assert result.routed is True
        assert result.confidence == pytest.approx(1.0)
        assert result.scope.document_ids == ["doc-srs"]
        assert result.scope.filenames == [self._SRS]

    def test_url_substring_tokens_do_not_score(self) -> None:
        """URL tokens must not match when only present as substrings."""

        def _score(query: str, filename: str) -> float:
            r = DocumentRouter()
            normalized_query = r._normalize(query)
            return r._score_document(normalized_query, filename)

        # 'en' sits inside 'den'/'mentioned'; 'wiki' is not a whole query word;
        # neither should award any routing point.
        assert _score("cooking techniques are mentioned here", self._WEB) == 0.0
        assert _score("what is document review", self._WEB) == 0.0
        assert _score("how do they manage content", self._WEB) == 0.0

    def test_url_word_boundary_matches_still_work(self) -> None:
        """Literal whole-word URL tokens must still award routing points."""

        def _score(query: str, filename: str) -> float:
            r = DocumentRouter()
            normalized_query = r._normalize(query)
            return r._score_document(normalized_query, filename)

        # 'retrieval', 'augmented' and 'generation' are whole query words -> +3.0.
        assert _score("retrieval augmented generation overview", self._WEB) == 3.0
        # 'wiki' and 'wikipedia' as whole words.
        assert _score("read the wiki article", self._WEB) == 1.0
        assert _score("wikipedia reference", self._WEB) == 1.0

    def test_whole_word_url_tokens_route_to_web_doc(self) -> None:
        """A query genuinely about RAG routes to the website document."""
        r = DocumentRouter(documents=self._docs_web_first())
        result = r.route("retrieval augmented generation definition")
        assert result.routed is True
        assert result.scope.document_ids == ["doc-web"]

