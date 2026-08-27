"""Unit tests for website URL extraction via WebsiteExtractor.

All network and extraction calls are mocked — no real HTTP requests are made.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests

from src.documents.extractors import WebsiteExtractor, extract_website
from src.exceptions import ConfigurationError, ProviderConnectionError

#: Minimal HTML that Trafilatura could extract text from.
_HTML = (
    "<html><body><article>"
    "<h1>Sample</h1>"
    "<p>First paragraph.</p><p>Second paragraph.</p>"
    "</article></body></html>"
)


class TestWebsiteExtractor:
    def test_successful_extraction(self) -> None:
        """extract should fetch a URL and return its plain text."""
        fake_response = MagicMock()
        fake_response.text = _HTML
        fake_response.raise_for_status.return_value = None

        with patch("requests.get", return_value=fake_response) as mock_get, patch(
            "trafilatura.extract", return_value="Hello\nFirst paragraph.\nSecond paragraph."
        ):
            result = extract_website("https://example.com/page")

        assert result == "Hello\nFirst paragraph.\nSecond paragraph."
        # A reasonable request timeout is required.
        assert mock_get.call_args.kwargs.get("timeout") == 30

    def test_extract_whitespace_url_raises(self) -> None:
        """An empty/whitespace-only URL should raise ConfigurationError."""
        with pytest.raises(ConfigurationError, match="empty"):
            extract_website("   ")

    def test_extract_unsupported_scheme_raises(self) -> None:
        """A non-http(s) URL should be rejected without any network call."""
        with patch("requests.get") as mock_get:
            with pytest.raises(ConfigurationError, match="http"):
                extract_website("ftp://example.com/file.txt")
        mock_get.assert_not_called()

    def test_extract_missing_port_raises(self) -> None:
        """A bare scheme with no host (e.g. ``http:``) should be rejected."""
        with pytest.raises(ConfigurationError, match="http"):
            extract_website("http://")

    def test_empty_extraction_raises(self) -> None:
        """A fetched page with no extractable text should raise."""
        fake_response = MagicMock()
        fake_response.text = "<html></html>"
        fake_response.raise_for_status.return_value = None

        with patch("requests.get", return_value=fake_response):
            with patch("trafilatura.extract", return_value=None):
                with pytest.raises(ConfigurationError, match="no extractable text"):
                    extract_website("https://example.com/blank")

    def test_extraction_returns_whitespace_only_raises(self) -> None:
        """Extraction yielding only whitespace should be treated as empty."""
        fake_response = MagicMock()
        fake_response.text = "<html><body>   </body></html>"
        fake_response.raise_for_status.return_value = None

        with patch("requests.get", return_value=fake_response):
            with patch("trafilatura.extract", return_value="   \n  "):
                with pytest.raises(ConfigurationError, match="no extractable text"):
                    extract_website("https://example.com/ws")

    def test_network_failure_raises(self) -> None:
        """A failed connection should raise ProviderConnectionError."""
        with patch(
            "requests.get",
            side_effect=requests.exceptions.ConnectionError("refused"),
        ):
            with pytest.raises(ProviderConnectionError):
                extract_website("https://example.com/unreachable")

    def test_http_error_raises(self) -> None:
        """A non-2xx HTTP response should raise ProviderConnectionError."""
        fake_response = MagicMock()
        fake_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            "404 Client Error"
        )

        with patch("requests.get", return_value=fake_response):
            with pytest.raises(ProviderConnectionError):
                extract_website("https://example.com/notfound")

    def test_missing_trafilatura_raises(self) -> None:
        """A missing trafilatura dependency should raise ConfigurationError."""
        # Simulate the package not being installed by hiding it from imports.
        with patch.dict("sys.modules", {"trafilatura": None}):
            with pytest.raises(ConfigurationError, match="trafilatura"):
                WebsiteExtractor().extract("https://example.com/page")

    def test_supported_extraction_is_stripped(self) -> None:
        """Returned text should be stripped of surrounding whitespace."""
        fake_response = MagicMock()
        fake_response.text = _HTML
        fake_response.raise_for_status.return_value = None

        with patch("requests.get", return_value=fake_response), patch(
            "trafilatura.extract", return_value="  Hello world.  "
        ):
            result = extract_website("https://example.com/page")

        assert result == "Hello world."
