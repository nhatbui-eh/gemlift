"""Async web crawler using crawl4ai."""
import asyncio
import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

SOURCES: dict[str, list[str]] = {
    "rails": [
        "https://guides.rubyonrails.org/upgrading_ruby_on_rails.html",
        "https://github.com/rails/rails/releases",
    ],
    "ruby": [
        "https://www.ruby-lang.org/en/news/",
        "https://github.com/ruby/ruby/blob/master/NEWS.md",
    ],
    "bundler": [
        "https://bundler.io/guides/bundler_2_upgrade.html",
    ],
}


class WebCrawler:
    """Wraps crawl4ai for async, markdown-aware crawling."""

    def __init__(self, word_count_threshold: int = 50):
        self.word_count_threshold = word_count_threshold

    async def crawl(self, url: str) -> dict:
        """Crawl a single URL and return a document dict."""
        try:
            from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
            from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

            cfg = CrawlerRunConfig(
                markdown_generator=DefaultMarkdownGenerator(
                    options={"ignore_links": False}
                ),
                excluded_tags=["nav", "footer", "aside"],
                word_count_threshold=self.word_count_threshold,
            )
            async with AsyncWebCrawler() as crawler:
                result = await crawler.arun(url=url, config=cfg)
                content = ""
                if result.markdown:
                    content = result.markdown.raw_markdown if hasattr(result.markdown, "raw_markdown") else str(result.markdown)
                return {
                    "url": url,
                    "content": content,
                    "metadata": {
                        "source": url,
                        "crawled_at": datetime.now(timezone.utc).isoformat(),
                    },
                }
        except Exception as exc:
            logger.warning("Failed to crawl %s: %s", url, exc)
            return {
                "url": url,
                "content": "",
                "metadata": {"source": url, "crawled_at": datetime.now(timezone.utc).isoformat(), "error": str(exc)},
            }

    async def crawl_all(self, urls: list[str]) -> list[dict]:
        """Crawl multiple URLs concurrently."""
        tasks = [self.crawl(url) for url in urls]
        return await asyncio.gather(*tasks)

    async def crawl_library(self, library: str) -> list[dict]:
        """Crawl all known sources for a library."""
        urls = SOURCES.get(library, [])
        if not urls:
            raise ValueError(f"Unknown library: {library!r}. Known: {list(SOURCES)}")
        return await self.crawl_all(urls)

    async def crawl_libraries(self, libraries: list[str] | None = None) -> list[dict]:
        """Crawl all known libraries or a specific subset."""
        libs = libraries or list(SOURCES.keys())
        docs = []
        for lib in libs:
            try:
                lib_docs = await self.crawl_library(lib)
                docs.extend(lib_docs)
            except ValueError as e:
                logger.warning(str(e))
        return docs
