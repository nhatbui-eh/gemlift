"""Data classes for a structured upgrade plan."""
from dataclasses import dataclass, field
from pathlib import Path
import json


@dataclass
class FileChange:
    path: str  # relative to repo root
    content: str  # complete new file content


@dataclass
class UpgradePlan:
    from_ruby: str
    to_ruby: str
    from_rails: str
    to_rails: str
    file_changes: list[FileChange] = field(default_factory=list)
    notes: str = ""

    def apply_to(self, repo_path: str) -> list[str]:
        """Write all file changes to disk. Returns list of modified paths."""
        root = Path(repo_path)
        modified = []
        for change in self.file_changes:
            target = root / change.path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(change.content, encoding="utf-8")
            modified.append(change.path)
        return modified

    @classmethod
    def from_json(cls, data: dict, from_ruby: str, to_ruby: str,
                  from_rails: str, to_rails: str) -> "UpgradePlan":
        changes = [
            FileChange(path=fc["path"], content=fc["content"])
            for fc in data.get("file_changes", [])
        ]
        return cls(
            from_ruby=from_ruby,
            to_ruby=to_ruby,
            from_rails=from_rails,
            to_rails=to_rails,
            file_changes=changes,
            notes=data.get("notes", ""),
        )
