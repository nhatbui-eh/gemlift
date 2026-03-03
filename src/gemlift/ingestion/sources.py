"""Source registry — URL list with metadata for each doc source."""

from __future__ import annotations

SOURCES: list[dict] = [
    # Rails release notes
    {
        "url": "https://guides.rubyonrails.org/7_2_release_notes.html",
        "library": "rails",
        "doc_type": "release_notes",
        "version": "7.2",
    },
    {
        "url": "https://guides.rubyonrails.org/7_1_release_notes.html",
        "library": "rails",
        "doc_type": "release_notes",
        "version": "7.1",
    },
    {
        "url": "https://guides.rubyonrails.org/7_0_release_notes.html",
        "library": "rails",
        "doc_type": "release_notes",
        "version": "7.0",
    },
    # Rails upgrade guide
    {
        "url": "https://guides.rubyonrails.org/upgrading_ruby_on_rails.html",
        "library": "rails",
        "doc_type": "upgrade_guide",
        "version": "all",
    },
    # Ruby release notes
    {
        "url": "https://www.ruby-lang.org/en/news/2024/02/08/ruby-3-3-0-released/",
        "library": "ruby",
        "doc_type": "release_notes",
        "version": "3.3",
    },
    {
        "url": "https://www.ruby-lang.org/en/news/2022/12/25/ruby-3-2-0-released/",
        "library": "ruby",
        "doc_type": "release_notes",
        "version": "3.2",
    },
    # Bundler docs
    {
        "url": "https://bundler.io/guides/gemfile.html",
        "library": "bundler",
        "doc_type": "guide",
        "version": "all",
    },
]


def get_sources_for_library(library: str) -> list[dict]:
    """Return sources for the given library name, or all sources for 'all'."""
    if library == "all":
        return SOURCES
    return [s for s in SOURCES if s["library"] == library]
