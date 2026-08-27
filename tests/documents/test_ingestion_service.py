"""Unit tests for DocumentIngestionService.

All tests use mocks and do not require real embedding providers or
vector stores.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.documents.ingestion_service import DocumentIngestionService
from src.exceptions import ConfigurationError, ProviderResponseError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def mock_embedding_provider() -> MagicMock:
    provider = MagicMock()
    provider.embed_batch.side_effect = lambda texts: [[0.1, 0.2, 0.3]] * len(texts)
    return provider


@pytest.fixture
def mock_vector_store() -> MagicMock:
    store = MagicMock()
    store.create_collection.return_value = None
    store.upsert.return_value = None
    return store


@pytest.fixture
def service(
    mock_embedding_provider: MagicMock,
    mock_vector_store: MagicMock,
) -> DocumentIngestionService:
    return DocumentIngestionService(
        embedding_provider=mock_embedding_provider,
        vector_store=mock_vector_store,
        chunk_size=512,
        overlap=64,
        collection_name="test_collection",
    )


# ---------------------------------------------------------------------------
# Test successful ingestion flow
# ---------------------------------------------------------------------------
class TestSuccessfulIngestion:
    def test_ingest_txt_file(
        self,
        service: DocumentIngestionService,
        mock_embedding_provider: MagicMock,
        mock_vector_store: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Ingesting a .txt file should return a document_id and call providers."""
        file_path = tmp_path / "test_doc.txt"
        file_path.write_text("Hello, world!\n\nThis is a test document.", encoding="utf-8")

        doc_id = service.ingest_file(str(file_path))

        assert doc_id, "Expected a non-empty document_id"

        mock_embedding_provider.embed_batch.assert_called_once()
        call_args = mock_embedding_provider.embed_batch.call_args[0][0]
        assert isinstance(call_args, list)
        assert len(call_args) > 0
        assert all(isinstance(t, str) for t in call_args)

        mock_vector_store.upsert.assert_called_once()
        upsert_args = mock_vector_store.upsert.call_args[0]
        vectors, payloads = upsert_args
        assert len(vectors) == len(payloads)

    def test_ingest_pdf_file(
        self,
        service: DocumentIngestionService,
        tmp_path: Path,
    ) -> None:
        """Ingesting a .pdf file that is not a real PDF should raise."""
        file_path = tmp_path / "test_doc.pdf"
        file_path.write_text("Not a real PDF.", encoding="utf-8")

        with pytest.raises(Exception):
            service.ingest_file(str(file_path))

    def test_metadata_payload(
        self,
        service: DocumentIngestionService,
        mock_vector_store: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Payloads should contain all required metadata fields."""
        file_path = tmp_path / "meta_test.txt"
        file_path.write_text(
            "Paragraph one.\n\nParagraph two.\n\nParagraph three.",
            encoding="utf-8",
        )

        service.ingest_file(str(file_path))

        mock_vector_store.upsert.assert_called_once()
        _, payloads = mock_vector_store.upsert.call_args[0]

        for payload in payloads:
            assert "document_id" in payload
            assert "filename" in payload
            assert "chunk_index" in payload
            assert "chunk_count" in payload
            assert "text" in payload
            assert "created_at" in payload
            assert payload["filename"] == "meta_test.txt"
            assert isinstance(payload["chunk_count"], int)
            assert payload["chunk_count"] == len(payloads)


# ---------------------------------------------------------------------------
# Test error handling
# ---------------------------------------------------------------------------
class TestErrorHandling:
    def test_file_not_found_raises(self, service: DocumentIngestionService) -> None:
        """Non-existent file should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            service.ingest_file("/nonexistent/path/file.txt")

    def test_unsupported_extension_raises(
        self,
        service: DocumentIngestionService,
        tmp_path: Path,
    ) -> None:
        """Unsupported file extension should raise ConfigurationError."""
        file_path = tmp_path / "test.xyz"
        file_path.write_text("some content", encoding="utf-8")

        with pytest.raises(ConfigurationError, match="Unsupported file type"):
            service.ingest_file(str(file_path))

    def test_extraction_failure_for_invalid_pdf(
        self,
        service: DocumentIngestionService,
        tmp_path: Path,
    ) -> None:
        """A file with .pdf extension but not a real PDF should raise."""
        file_path = tmp_path / "fake.pdf"
        file_path.write_text("Not a PDF", encoding="utf-8")

        with pytest.raises(ConfigurationError):
            service.ingest_file(str(file_path))

    @patch("src.documents.extractors.extract_document")
    def test_embedding_failure_raises(
        self,
        mock_extract: MagicMock,
        service: DocumentIngestionService,
        tmp_path: Path,
    ) -> None:
        """Embedding failure should propagate."""
        mock_extract.return_value = "Some document text."
        file_path = tmp_path / "test.txt"
        file_path.write_text("dummy", encoding="utf-8")

        service._embedding_provider.embed_batch.side_effect = ProviderResponseError(
            "Embedding failed"
        )

        with pytest.raises(ProviderResponseError):
            service.ingest_file(str(file_path))

    @patch("src.documents.extractors.extract_document")
    def test_vector_store_failure_raises(
        self,
        mock_extract: MagicMock,
        service: DocumentIngestionService,
        mock_vector_store: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Vector store failure should propagate."""
        mock_extract.return_value = "Some document text."
        mock_vector_store.upsert.side_effect = ProviderResponseError("Store failed")

        file_path = tmp_path / "test.txt"
        file_path.write_text("dummy", encoding="utf-8")

        with pytest.raises(ProviderResponseError):
            service.ingest_file(str(file_path))


# ---------------------------------------------------------------------------
# Test website URL ingestion
# ---------------------------------------------------------------------------
class TestURLIngestion:
    @patch("src.documents.extractors.extract_website")
    def test_ingest_url_returns_document_id(
        self,
        mock_extract: MagicMock,
        service: DocumentIngestionService,
        mock_embedding_provider: MagicMock,
        mock_vector_store: MagicMock,
    ) -> None:
        """ingest_url should extract a URL, embed chunks, and store vectors."""
        mock_extract.return_value = "Hello from the web.\n\nSecond paragraph."

        doc_id = service.ingest_url("https://example.com/article")

        assert doc_id, "Expected a non-empty document_id"
        mock_extract.assert_called_once_with("https://example.com/article")
        mock_embedding_provider.embed_batch.assert_called_once()
        mock_vector_store.upsert.assert_called_once()

    @patch("src.documents.extractors.extract_website")
    def test_ingest_url_preserves_url_in_payload(
        self,
        mock_extract: MagicMock,
        service: DocumentIngestionService,
        mock_vector_store: MagicMock,
    ) -> None:
        """The URL should be preserved as the source (filename) in payloads."""
        mock_extract.return_value = "A single paragraph of website content."

        url = "https://example.com/report"
        service.ingest_url(url)

        mock_vector_store.upsert.assert_called_once()
        _, payloads = mock_vector_store.upsert.call_args[0]
        assert payloads, "Expected at least one chunk payload"
        for payload in payloads:
            assert payload["filename"] == url
            assert "text" in payload
            assert "document_id" in payload
            assert "chunk_index" in payload

    @patch("src.documents.extractors.extract_website")
    def test_ingest_url_extraction_failure_propagates(
        self,
        mock_extract: MagicMock,
        service: DocumentIngestionService,
        mock_vector_store: MagicMock,
        mock_embedding_provider: MagicMock,
    ) -> None:
        """A failed website extraction should raise and never reach the store."""
        mock_extract.side_effect = ConfigurationError("No extractable text content.")

        with pytest.raises(ConfigurationError):
            service.ingest_url("https://example.com/blank")

        mock_embedding_provider.embed_batch.assert_not_called()
        mock_vector_store.upsert.assert_not_called()

    @patch("src.documents.extractors.extract_website")
    def test_ingest_url_uses_shared_pipeline_like_file(
        self,
        mock_extract: MagicMock,
        service: DocumentIngestionService,
        mock_vector_store: MagicMock,
        tmp_path: Path,
    ) -> None:
        """URL ingestion should produce the same payload shape as file ingestion."""
        # ---- File ingestion (existing path) ----
        file_path = tmp_path / "doc.txt"
        file_path.write_text("Hello world.\n\nSecond paragraph.", encoding="utf-8")
        service.ingest_file(str(file_path))
        file_payloads = mock_vector_store.upsert.call_args[0][1]

        # ---- URL ingestion (new path) ----
        mock_extract.return_value = "Hello world.\n\nSecond paragraph."
        service.ingest_url("https://example.com/doc")
        url_payloads = mock_vector_store.upsert.call_args[0][1]

        # Both flows must share the same required payload keys.
        file_keys = set(file_payloads[0].keys())
        url_keys = set(url_payloads[0].keys())
        required = {
            "document_id",
            "filename",
            "chunk_index",
            "chunk_count",
            "text",
            "created_at",
        }
        assert required.issubset(file_keys)
        assert url_keys == file_keys
        assert url_payloads[0]["filename"] == "https://example.com/doc"


# ---------------------------------------------------------------------------
# Test constructor defaults
# ---------------------------------------------------------------------------
class TestConstructorDefaults:
    def test_default_parameters(self) -> None:
        """Default parameters should be set correctly."""
        provider = MagicMock()
        store = MagicMock()
        svc = DocumentIngestionService(
            embedding_provider=provider,
            vector_store=store,
        )
        assert svc.chunk_size == 1024
        assert svc.overlap == 128
        assert svc.collection_name == "documents"
        assert svc.embedding_provider is provider
        assert svc.vector_store is store

    def test_custom_parameters(self) -> None:
        """Custom parameters should be accepted."""
        provider = MagicMock()
        store = MagicMock()
        svc = DocumentIngestionService(
            embedding_provider=provider,
            vector_store=store,
            chunk_size=256,
            overlap=32,
            collection_name="custom_collection",
        )
        assert svc.chunk_size == 256
        assert svc.overlap == 32
        assert svc.collection_name == "custom_collection"
