"""LLM agent that generates a structured upgrade plan as JSON."""
import json
import logging
import re

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert Ruby on Rails upgrade engineer.
Your task is to produce a minimal, precise upgrade plan for a Rails application.
You MUST respond with ONLY a valid JSON object — no markdown, no prose, no code fences.
The JSON must be parseable by Python's json.loads()."""

PLAN_PROMPT = """Upgrade this Rails application from Ruby {from_ruby} / Rails {from_rails} to Ruby {to_ruby} / Rails {to_rails}.

## Relevant Upgrade Documentation
{rag_context}

## Current Repository Files
{repo_files}

Return a JSON object with this exact structure:
{{
  "file_changes": [
    {{"path": "Gemfile", "content": "...complete new Gemfile content..."}},
    {{"path": ".ruby-version", "content": "{to_ruby}"}},
    {{"path": "config/application.rb", "content": "...complete new content..."}}
  ],
  "notes": "brief explanation of what changed and why"
}}

Rules:
- Return COMPLETE file contents for each changed file, not diffs or fragments
- Only include files that actually need changes
- Gemfile: update the ruby() declaration and rails gem version, keep all other gems
- .ruby-version: set to exactly "{to_ruby}"
- config/application.rb: update config.load_defaults to the target Rails major version
- Do NOT add or remove test/spec gems — keep them as-is
- Do NOT include Gemfile.lock (it will be regenerated)
- Keep migration version stamps unchanged"""


def _extract_json(text: str) -> dict:
    """Extract the first JSON object from LLM output, handling markdown fences."""
    # Strip markdown code fences if present
    text = re.sub(r"```(?:json)?\n?", "", text).strip()
    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try finding JSON object boundaries
    start = text.find("{")
    if start != -1:
        depth = 0
        for i, ch in enumerate(text[start:], start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
    raise ValueError(f"Could not extract valid JSON from LLM response:\n{text[:500]}")


def generate_upgrade_plan(
    llm,
    retriever,
    repo_context: dict,
    to_ruby: str,
    to_rails: str,
    from_ruby: str | None = None,
    from_rails: str | None = None,
) -> "UpgradePlan":
    from langchain_core.messages import HumanMessage, SystemMessage
    from .plan import UpgradePlan

    # Get current versions from context files if not provided
    if from_ruby is None:
        from_ruby = repo_context.get(".ruby-version", "unknown").strip()
    if from_rails is None:
        for line in repo_context.get("Gemfile", "").splitlines():
            import re
            if 'gem "rails"' in line or "gem 'rails'" in line:
                m = re.search(r'[\d]+\.[\d]+', line)
                if m:
                    from_rails = m.group()
                    break
        if from_rails is None:
            from_rails = "unknown"

    # Retrieve relevant upgrade knowledge via RAG
    query = (
        f"Rails {from_rails} to {to_rails} upgrade "
        f"Ruby {from_ruby} to {to_ruby} breaking changes Gemfile"
    )
    chunks = retriever.retrieve(query, library="rails", n_results=6)
    rag_context = "\n\n---\n\n".join(c["text"] for c in chunks) if chunks else "No prior knowledge available."

    # Format repo files for prompt
    repo_files_str = "\n\n".join(
        f"=== {path} ===\n{content}"
        for path, content in repo_context.items()
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=PLAN_PROMPT.format(
            from_ruby=from_ruby,
            to_ruby=to_ruby,
            from_rails=from_rails,
            to_rails=to_rails,
            rag_context=rag_context,
            repo_files=repo_files_str,
        )),
    ]

    logger.info("Calling LLM to generate upgrade plan %s/%s → %s/%s",
                from_ruby, from_rails, to_ruby, to_rails)
    response = llm.invoke(messages)
    raw = response.content if hasattr(response, "content") else str(response)
    logger.debug("LLM raw response:\n%s", raw)

    data = _extract_json(raw)
    plan = UpgradePlan.from_json(data, from_ruby=from_ruby, to_ruby=to_ruby,
                                  from_rails=from_rails, to_rails=to_rails)
    logger.info("Upgrade plan: %d file changes — %s", len(plan.file_changes), plan.notes)
    return plan
