"""Subprocess executor for Ruby/Rails commands in a repo directory."""
import logging
import os
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


class RailsExecutor:
    """Runs bundle, rspec, and rails commands inside a Rails project directory."""

    def __init__(self, repo_path: str, ruby_version: str | None = None, timeout: int = 300):
        self.repo_path = str(Path(repo_path).resolve())
        self.ruby_version = ruby_version
        self.timeout = timeout

    def _env(self) -> dict:
        env = os.environ.copy()
        if self.ruby_version:
            env["RBENV_VERSION"] = self.ruby_version
        # Ensure rbenv shims are on PATH
        rbenv_root = os.path.expanduser("~/.rbenv")
        shims = os.path.join(rbenv_root, "shims")
        bin_dir = os.path.join(rbenv_root, "bin")
        existing_path = env.get("PATH", "")
        env["PATH"] = f"{shims}:{bin_dir}:{existing_path}"
        return env

    def run(self, command: list[str], check: bool = False) -> subprocess.CompletedProcess:
        logger.info("Running %s in %s (ruby=%s)", " ".join(command), self.repo_path, self.ruby_version)
        result = subprocess.run(
            command,
            cwd=self.repo_path,
            env=self._env(),
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        if result.returncode != 0:
            logger.warning("Command failed (exit %d):\nSTDOUT: %s\nSTDERR: %s",
                           result.returncode, result.stdout[-2000:], result.stderr[-2000:])
        return result

    def bundle_install(self) -> subprocess.CompletedProcess:
        return self.run(["bundle", "install"], check=False)

    def bundle_update(self, gems: list[str] | None = None) -> subprocess.CompletedProcess:
        cmd = ["bundle", "update"]
        if gems:
            cmd.extend(gems)
        return self.run(cmd)

    def db_setup(self) -> None:
        """Create and migrate the test database."""
        self.run(["bundle", "exec", "rails", "db:create", "RAILS_ENV=test"])
        self.run(["bundle", "exec", "rails", "db:migrate", "RAILS_ENV=test"])

    def db_migrate(self) -> None:
        self.run(["bundle", "exec", "rails", "db:migrate", "RAILS_ENV=test"])

    def run_rspec(self, paths: list[str] | None = None) -> subprocess.CompletedProcess:
        cmd = ["bundle", "exec", "rspec", "--format", "progress", "--no-color"]
        if paths:
            cmd.extend(paths)
        return self.run(cmd)

    def run_rails_test(self) -> subprocess.CompletedProcess:
        return self.run(["bundle", "exec", "rails", "test", "RAILS_ENV=test"])
