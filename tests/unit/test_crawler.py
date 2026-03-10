"""Unit tests for the web crawler."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from gemlift.ingestion.crawler import WebCrawler, SOURCES


class TestWebCrawlerSources:
    def test_sources_defined(self):
        assert "rails" in SOURCES
        assert "ruby" in SOURCES

    def test_each_source_has_urls(self):
        for lib, urls in SOURCES.items():
            assert len(urls) > 0, f"{lib} has no URLs"
            for url in urls:
                assert url.startswith("http"), f"Bad URL in {lib}: {url}"


class TestWebCrawler:
    def setup_method(self):
        self.crawler = WebCrawler()

    @pytest.mark.asyncio
    async def test_crawl_returns_dict_with_required_keys(self):
        """crawl() always returns url, content, metadata even on failure."""
        with patch("crawl4ai.AsyncWebCrawler") as MockCrawler:
            mock_result = MagicMock()
            mock_result.markdown = MagicMock()
            mock_result.markdown.raw_markdown = "# Hello\nSome content"

            mock_instance = AsyncMock()
            mock_instance.arun = AsyncMock(return_value=mock_result)
            mock_instance.__aenter__ = AsyncMock(return_value=mock_instance)
            mock_instance.__aexit__ = AsyncMock(return_value=None)
            MockCrawler.return_value = mock_instance

            result = await self.crawler.crawl("https://example.com")

        assert "url" in result
        assert "content" in result
        assert "metadata" in result
        assert result["url"] == "https://example.com"

    @pytest.mark.asyncio
    async def test_crawl_handles_exception_gracefully(self):
        """crawl() returns empty content on error, does not raise."""
        with patch("builtins.__import__", side_effect=ImportError("no crawl4ai")):
            result = await self.crawler.crawl("https://example.com")

        assert result["url"] == "https://example.com"
        assert result["content"] == ""
        assert "error" in result["metadata"]

    @pytest.mark.asyncio
    async def test_crawl_all_returns_list(self):
        """crawl_all() returns one result per URL."""
        urls = ["https://example.com/1", "https://example.com/2"]
        with patch.object(self.crawler, "crawl", new_callable=AsyncMock) as mock_crawl:
            mock_crawl.return_value = {"url": "x", "content": "y", "metadata": {}}
            results = await self.crawler.crawl_all(urls)

        assert len(results) == 2
        assert mock_crawl.call_count == 2

    @pytest.mark.asyncio
    async def test_crawl_library_raises_for_unknown(self):
        with pytest.raises(ValueError, match="Unknown library"):
            await self.crawler.crawl_library("nonexistent_lib")

    @pytest.mark.asyncio
    async def test_crawl_library_uses_known_urls(self):
        with patch.object(self.crawler, "crawl_all", new_callable=AsyncMock) as mock_all:
            mock_all.return_value = []
            await self.crawler.crawl_library("rails")
            called_urls = mock_all.call_args[0][0]
            assert all(url.startswith("http") for url in called_urls)
