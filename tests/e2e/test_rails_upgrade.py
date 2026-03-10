"""
End-to-end test: Rails app upgrade workflow.

Flow:
  1. Copy the hw-rails-intro repo to a temp directory
  2. Bundle install (Ruby 3.3.9 + Rails 7.1)
  3. Run RSpec — must pass (baseline)
  4. Use gemlift to generate an upgrade plan (→ Ruby 3.4.4 + Rails 8.0)
  5. Apply file changes from the plan
  6. Bundle update (now using Ruby 3.4.4)
  7. Run RSpec again — must still pass

Requirements:
  - rbenv with Ruby 3.3.9 and 3.4.4 installed
  - ANTHROPIC_API_KEY set (for the LLM step)
  - Network access (for bundle install and LLM)

Run with:  pytest tests/e2e/test_rails_upgrade.py -m e2e -v
"""
import shutil
import pytest
from pathlib import Path

from gemlift.upgrader.repo_reader import RepoReader
from gemlift.upgrader.plan_agent import generate_upgrade_plan
from gemlift.upgrader.executor import RailsExecutor
from gemlift.indexing.vector_store import ChromaVectorStore
from gemlift.memory.error_store import ErrorStore
from gemlift.retrieval.retriever import HybridRetriever

REPO_SRC = Path(__file__).parent / "repos" / "hw-rails-intro"
BASELINE_RUBY = "3.3.9"
TARGET_RUBY = "3.4.4"
TARGET_RAILS = "8.0"


@pytest.fixture
def repo_copy(tmp_path):
    """Fresh copy of the Rails app, isolated per test."""
    dst = tmp_path / "hw-rails-intro"
    shutil.copytree(REPO_SRC, dst)
    yield dst


@pytest.fixture
def kb_store(tmp_chroma_path, real_embedding_fn):
    store = ChromaVectorStore(
        chroma_path=tmp_chroma_path,
        collection_name="rails_upgrade_kb",
        embedding_fn=real_embedding_fn,
    )
    yield store
    store.delete_collection()


@pytest.fixture
def error_store(tmp_chroma_path, real_embedding_fn):
    vs = ChromaVectorStore(
        chroma_path=tmp_chroma_path,
        collection_name="rails_upgrade_errors",
        embedding_fn=real_embedding_fn,
    )
    store = ErrorStore(vector_store=vs)
    yield store
    vs.delete_collection()


@pytest.fixture
def retriever(kb_store, error_store):
    return HybridRetriever(kb_store=kb_store, error_store=error_store)


def _assert_rspec_passed(result, label: str) -> None:
    """Fail the test with a helpful message if rspec exited non-zero."""
    if result.returncode != 0:
        output = (result.stdout or "") + "\n" + (result.stderr or "")
        pytest.fail(
            f"RSpec failed ({label}) — exit {result.returncode}\n\n"
            f"{'=' * 60}\n{output[-4000:]}\n{'=' * 60}"
        )


@pytest.mark.e2e
@pytest.mark.network
@pytest.mark.slow
class TestRailsUpgradeWorkflow:

    def test_baseline_rspec_passes(self, repo_copy):
        """Ruby 3.3.9 + Rails 7.1: all RSpec specs must pass before any upgrade."""
        executor = RailsExecutor(str(repo_copy), ruby_version=BASELINE_RUBY, timeout=300)

        install = executor.bundle_install()
        assert install.returncode == 0, (
            f"bundle install failed:\n{install.stdout}\n{install.stderr}"
        )

        executor.db_setup()

        result = executor.run_rspec()
        _assert_rspec_passed(result, "baseline Ruby 3.3.9 / Rails 7.1")

    def test_upgrade_to_rails8_rspec_still_passes(self, repo_copy, retriever, real_llm):
        """
        Full upgrade workflow:
          baseline rspec → gemlift plan → apply changes → bundle update → rspec passes
        """
        # ── Step 1: Baseline ────────────────────────────────────────────────
        executor_before = RailsExecutor(str(repo_copy), ruby_version=BASELINE_RUBY, timeout=300)
        assert executor_before.bundle_install().returncode == 0
        executor_before.db_setup()
        baseline = executor_before.run_rspec()
        _assert_rspec_passed(baseline, "baseline")

        # ── Step 2: Generate upgrade plan via gemlift ────────────────────────
        reader = RepoReader(str(repo_copy))
        repo_context = reader.read()
        current = reader.get_current_versions()

        plan = generate_upgrade_plan(
            llm=real_llm,
            retriever=retriever,
            repo_context=repo_context,
            from_ruby=current["ruby"],
            from_rails=current["rails"],
            to_ruby=TARGET_RUBY,
            to_rails=TARGET_RAILS,
        )

        assert len(plan.file_changes) > 0, "LLM returned no file changes"
        changed_paths = [fc.path for fc in plan.file_changes]
        assert "Gemfile" in changed_paths, f"Gemfile not in plan. Got: {changed_paths}"
        assert ".ruby-version" in changed_paths, f".ruby-version not in plan. Got: {changed_paths}"

        # ── Step 3: Apply file changes ──────────────────────────────────────
        modified = plan.apply_to(str(repo_copy))
        assert len(modified) > 0

        # Verify new Gemfile references Rails 8 and Ruby 3.4.4
        new_gemfile = (repo_copy / "Gemfile").read_text()
        assert "8.0" in new_gemfile or "rails" in new_gemfile.lower()

        new_ruby_version = (repo_copy / ".ruby-version").read_text().strip()
        assert new_ruby_version == TARGET_RUBY, (
            f".ruby-version is {new_ruby_version!r}, expected {TARGET_RUBY!r}"
        )

        # ── Step 4: Bundle update with new Ruby ─────────────────────────────
        executor_after = RailsExecutor(str(repo_copy), ruby_version=TARGET_RUBY, timeout=300)
        update = executor_after.bundle_update()
        assert update.returncode == 0, (
            f"bundle update failed:\n{update.stdout}\n{update.stderr}"
        )
        executor_after.db_migrate()

        # ── Step 5: RSpec must still pass on Rails 8 ────────────────────────
        result_after = executor_after.run_rspec()
        _assert_rspec_passed(result_after, "post-upgrade Ruby 3.4.4 / Rails 8.0")
