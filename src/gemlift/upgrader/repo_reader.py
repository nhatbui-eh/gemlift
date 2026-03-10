"""Reads relevant files from a Rails repo to build LLM context."""
from pathlib import Path

# Files to read for upgrade context
CONTEXT_FILES = [
    "Gemfile",
    ".ruby-version",
    "config/application.rb",
    "config/environments/production.rb",
    "db/migrate",  # directory — handled specially
]


class RepoReader:
    def __init__(self, repo_path: str):
        self.root = Path(repo_path)

    def read(self) -> dict:
        """Return a dict of relative_path → content for all relevant files."""
        files = {}
        for name in CONTEXT_FILES:
            p = self.root / name
            if p.is_file():
                files[name] = p.read_text(encoding="utf-8", errors="replace")
            elif p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.is_file() and child.suffix == ".rb":
                        rel = str(child.relative_to(self.root))
                        files[rel] = child.read_text(encoding="utf-8", errors="replace")
        return files

    def format_for_prompt(self) -> str:
        """Format repo files as a readable block for the LLM prompt."""
        files = self.read()
        parts = []
        for path, content in files.items():
            parts.append(f"=== {path} ===\n{content}")
        return "\n\n".join(parts)

    def get_current_versions(self) -> dict:
        """Extract current Ruby and Rails versions from repo files."""
        ruby = "unknown"
        rails = "unknown"

        rv_path = self.root / ".ruby-version"
        if rv_path.exists():
            ruby = rv_path.read_text().strip()

        gemfile_path = self.root / "Gemfile"
        if gemfile_path.exists():
            for line in gemfile_path.read_text().splitlines():
                if 'gem "rails"' in line or "gem 'rails'" in line:
                    import re
                    m = re.search(r'[\d]+\.[\d]+', line)
                    if m:
                        rails = m.group()
                    break

        return {"ruby": ruby, "rails": rails}
