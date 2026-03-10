"""Scheduled knowledge refresh — re-crawls all sources periodically."""
import asyncio
import logging

import schedule
import time

logger = logging.getLogger(__name__)


class KnowledgeRefresher:
    def __init__(self, pipeline, libraries: list[str] | None = None):
        self.pipeline = pipeline
        self.libraries = libraries

    async def refresh_once(self) -> dict:
        """Run a single refresh cycle."""
        logger.info("Starting knowledge refresh...")
        docs = await self.pipeline.crawler.crawl_libraries(self.libraries)
        stats = self.pipeline._process_docs(docs)
        logger.info("Knowledge refresh complete: %s", stats)
        return stats

    def refresh_sync(self) -> dict:
        return asyncio.run(self.refresh_once())

    def schedule_daily(self, hour: str = "02:00"):
        schedule.every().day.at(hour).do(self.refresh_sync)
        logger.info("Scheduled daily refresh at %s", hour)

    def run_scheduler(self):
        """Block and run the scheduler loop."""
        self.refresh_sync()
        while True:
            schedule.run_pending()
            time.sleep(3600)
