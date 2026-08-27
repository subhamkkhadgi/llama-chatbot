"""Document extractors for PDF and TXT files.

Each extractor implements a common interface and returns plain text.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

from src.exceptions import ConfigurationError, ProviderConnectionError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------
class BaseDocumentExtractor(ABC):
    """Abstract interface for a document extractor.

    Subclasses must define:

    - ``supported_extensions`` — a frozenset of lowercase file extensions.
    - ``extract`` — return the plain-text content of a file.
    """

    @property
    @abstractmethod
    def supported_extensions(self) -> frozenset[str]:
        """Return the set of file extensions this extractor handles.

        Example: ``frozenset({".pdf"})`` or ``frozenset({".txt"})``.
        """

    @abstractmethod
    def extract(self, file_path: str) -> str:
        """Extract and return plain text from *file_path*.

        Parameters
        ----------
        file_path:
            Absolute or relative path to the document file.

        Returns
        -------
        str
            The full plain-text content of the document.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        ConfigurationError
            If the file type is not supported or extraction fails.
        """


# ---------------------------------------------------------------------------
# PDF extractor
# ---------------------------------------------------------------------------
class PDFExtractor(BaseDocumentExtractor):
    """Extract text from PDF files using ``pdfplumber``."""

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".pdf"})

    def extract(self, file_path: str) -> str:
        """Extract text from a PDF file.

        Uses ``pdfplumber`` to iterate over pages and concatenate text.
        Each page's text is separated by a form-feed character (``\\f``)
        so downstream chunking can optionally track page boundaries.

        Raises
        ------
        ConfigurationError
            If pdfplumber is not installed or extraction fails.
        FileNotFoundError
            If the file does not exist.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        try:
            import pdfplumber  # noqa: PLC0415
        except ImportError as exc:
            raise ConfigurationError(
                "pdfplumber is required for PDF extraction. "
                "Install it with: pip install pdfplumber"
            ) from exc

        pages: list[str] = []
        try:
            with pdfplumber.open(str(path)) as pdf:
                for page in pdf.pages:
                    text = page.extract_text() or ""
                    if text.strip():
                        pages.append(text.strip())
        except Exception as exc:
            logger.error("PDF extraction failed for %s: %s", file_path, exc)
            raise ConfigurationError(
                f"Failed to extract text from PDF: {file_path}"
            ) from exc

        result = "\f".join(pages)
        if not result.strip():
            raise ConfigurationError(
                f"PDF file '{file_path}' contains no extractable text."
            )

        return result


# ---------------------------------------------------------------------------
# TXT extractor
# ---------------------------------------------------------------------------
class TXTExtractor(BaseDocumentExtractor):
    """Extract text from plain text files using UTF-8 encoding."""

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".txt"})

    def extract(self, file_path: str) -> str:
        """Extract text from a plain text file.

        Reads the file with UTF-8 encoding.

        Raises
        ------
        ConfigurationError
            If the file is empty or cannot be decoded.
        FileNotFoundError
            If the file does not exist.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            logger.error("UTF-8 decode failed for %s: %s", file_path, exc)
            raise ConfigurationError(
                f"File '{file_path}' is not valid UTF-8 text."
            ) from exc
        except Exception as exc:
            logger.error("Failed to read %s: %s", file_path, exc)
            raise ConfigurationError(
                f"Failed to read file: {file_path}"
            ) from exc

        stripped = text.strip()
        if not stripped:
            raise ConfigurationError(
                f"Text file '{file_path}' is empty."
            )

        return stripped


# ---------------------------------------------------------------------------
# Website extractor
# ---------------------------------------------------------------------------

#: Reasonable request timeout (seconds) for fetching a website URL.  V1 targets
#: static HTML pages, so a moderately short timeout is used to avoid hanging the
#: UI on slow or unresponsive servers.
_HTTP_TIMEOUT_SECONDS: float = 30.0

#: Allowed URL schemes for website ingestion.
_HTTP_SCHEMES: frozenset[str] = frozenset({"http", "https"})


class WebsiteExtractor:
    """Extract plain text from a static HTML web page.

    This extractor intentionally does **not** subclass ``BaseDocumentExtractor``:
    that interface is keyed on local file extensions and consumes a file path,
    whereas a website is addressed by URL.  Returns plain text in the same
    format the file extractors produce, so the rest of the ingestion pipeline
    (``Document`` -> chunking -> embeddings -> Qdrant) is reusable unchanged.

    V1 scope is deliberately narrow: one publicly accessible, static,
    non-JavaScript-rendered HTML page.  Crawling, sitemap ingestion,
    authentication, and multi-page ingestion are out of scope.
    """

    def extract(self, url: str) -> str:
        """Fetch *url* and return the page's main text as plain text.

        Downloads the page with ``requests`` (with a request timeout) and
        extracts the main content with ``trafilatura``.

        Parameters
        ----------
        url:
            A publicly accessible ``http://`` or ``https://`` URL.

        Returns
        -------
        str
            The extracted plain-text content (stripped).

        Raises
        ------
        ConfigurationError
            If the URL is empty/unsupported, ``requests``/``trafilatura`` is not
            installed, extraction fails, or the page yields no text.
        ProviderConnectionError
            If the URL cannot be fetched (network failure or HTTP error).
        """
        sanitized = url.strip()
        if not sanitized:
            raise ConfigurationError("URL must not be empty.")

        self._validate_scheme(sanitized)

        try:
            import requests  # noqa: PLC0415
        except ImportError as exc:
            raise ConfigurationError(
                "requests is required for website extraction. "
                "Install it with: pip install requests"
            ) from exc

        try:
            import trafilatura  # noqa: PLC0415
        except ImportError as exc:
            raise ConfigurationError(
                "trafilatura is required for website extraction. "
                "Install it with: pip install trafilatura"
            ) from exc

        try:
            response = requests.get(
                sanitized,
                timeout=_HTTP_TIMEOUT_SECONDS,
                headers={"User-Agent": "Mozilla/5.0 (compatible; llama-chatbot/1.0)"},
            )
            response.raise_for_status()
        except Exception as exc:
            logger.error("Failed to fetch URL %s: %s", sanitized, exc)
            raise ProviderConnectionError(
                sanitized,
                safe_message=(
                    "Could not fetch the given URL. Check the address and "
                    "your network connection."
                ),
            ) from exc

        try:
            text = trafilatura.extract(response.text, include_comments=False)
        except Exception as exc:
            logger.error("Trafilatura extraction failed for %s: %s", sanitized, exc)
            raise ConfigurationError(
                f"Failed to extract text from URL: {sanitized}"
            ) from exc

        if not text or not text.strip():
            raise ConfigurationError(
                f"URL '{sanitized}' contains no extractable text content."
            )

        return text.strip()

    @staticmethod
    def _validate_scheme(url: str) -> None:
        """Reject anything that is not an ``http://`` or ``https://`` URL."""
        from urllib.parse import urlparse

        parsed = urlparse(url)
        scheme = parsed.scheme.lower()
        if scheme not in _HTTP_SCHEMES or not parsed.netloc:
            raise ConfigurationError(
                f"Unsupported URL '{url}'. Only 'http://' and 'https://' "
                "URLs are supported for ingestion."
            )


_website_extractor = WebsiteExtractor()


def extract_website(url: str) -> str:
    """Extract the plain-text content of a static web page at *url*.

    This is the URL-only entry point for website ingestion.  It is kept
    separate from ``extract_document()`` (which dispatches on file extension)
    so URLs are never forced into the file-extension registry.

    Returns
    -------
    str
        The page's plain-text content.

    Raises
    ------
    ConfigurationError
        If the URL is empty/unsupported, a required library is missing, or the
        page yields no text.
    ProviderConnectionError
        If the URL cannot be fetched.
    """
    return _website_extractor.extract(url)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
_extractor_registry: dict[str, BaseDocumentExtractor] = {}


def _register_extractor(extractor: BaseDocumentExtractor) -> None:
    """Register an extractor instance for its supported extensions."""
    for ext in extractor.supported_extensions:
        _extractor_registry[ext.lower()] = extractor


# Register known extractors
_register_extractor(PDFExtractor())
_register_extractor(TXTExtractor())


def extract_document(file_path: str) -> str:
    """Extract plain text from a document file.

    Selects the appropriate extractor based on the file extension.

    Parameters
    ----------
    file_path:
        Path to the document file.

    Returns
    -------
    str
        The full plain-text content of the document.

    Raises
    ------
    ConfigurationError
        If the file type is unsupported or extraction fails.
    FileNotFoundError
        If the file does not exist.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    extractor = _extractor_registry.get(ext)
    if extractor is None:
        supported = ", ".join(sorted(_extractor_registry.keys()))
        raise ConfigurationError(
            f"Unsupported file type '{ext}'. Supported types: {supported}."
        )

    logger.info("Extracting text from %s using %s", file_path, type(extractor).__name__)
    return extractor.extract(file_path)
