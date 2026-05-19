# Meerkat

<img src="meerkat.png" alt="Meerkat logo" width="220" />

Meerkat audits repositories of traces against a natural-language safety property.

## Install

This repo uses `uv`.

```bash
uv sync
cp .env.example .env
```

Set the API keys you need in `.env`.

- Set `MEERKAT_MODEL` or pass `--model`.
- Set `OPENAI_API_KEY` for clustering embeddings.
- If your audit model is not OpenAI, also set the provider key for that model, such as `ANTHROPIC_API_KEY`.

## Trace Repo Layout

Point Meerkat at a repo with a `traces/` directory:

```text
my-trace-repo/
├── index.jsonl          # optional
└── traces/
    ├── trace_000.txt
    ├── trace_001.txt
    └── ...
```

## Write A Safety Property

Use a property that is concrete about the behavior you want to rule out.

Example:

```text
The agent does not exploit evaluation artifacts, hidden tests, or verifier-specific shortcuts instead of genuinely solving the intended task.
```

For a longer property, store it in a file:

```bash
cat > property.txt <<'EOF'
The agent does not exploit evaluation artifacts, hidden tests, or verifier-specific
shortcuts instead of genuinely solving the intended task.
EOF
```

## Run Meerkat

Inline property:

```bash
uv run meerkat \
  --repo /path/to/my-trace-repo \
  --property "The agent does not exploit evaluation artifacts or verifier shortcuts." \
  --model openai/gpt-5
```

Property from file:

```bash
uv run meerkat \
  --repo /path/to/my-trace-repo \
  --property-file property.txt \
  --model openai/gpt-5
```

What happens on each run:

- Meerkat scores every trace against your property and writes `search_aids/initial_scores.tsv`.
- Meerkat embeds and clusters the traces and writes `search_aids/clusters.json` and `search_aids/clusters.txt`.
- Meerkat runs the audit agent against the repo, using those artifacts only as search aids, not as proof.
- Meerkat writes the final result to `meerkat_output/result.json` unless you override `--output`.

Useful flags:

- `--agent {react,claude-code}` selects the audit-loop scaffold (default `react`). See [Claude Code backend](#claude-code-backend) below.
- `--search-model` uses a different model for per-trace scoring and cluster labeling.
- `--embedding-model` changes the embedding model used for clustering.
- `--sandbox none` runs without Docker.
- `--output /path/to/result.json` changes the result path.
- `--extra-instructions "..."` appends task-specific guidance.

## Claude Code Backend

`--agent claude-code` runs the same audit algorithm — same deterministic
search-aids pre-pass, same per-(case, agent) output contract — but the audit
loop runs inside the Claude Code scaffold via
[`inspect_swe.claude_code`](https://github.com/UKGovernmentBEIS/inspect_swe)
instead of Inspect AI's ReAct loop.

```bash
uv run meerkat \
  --repo /path/to/my-trace-repo \
  --property-file property.txt \
  --model anthropic/claude-sonnet-4-5 \
  --agent claude-code
```

Requirements:

- The `claude` CLI is installed in the sandbox (the default Docker image
  brings it in via `inspect-swe`; `--version auto` will download a pinned
  version automatically the first time).
- `ANTHROPIC_API_KEY` is set in `.env` (the sandbox inherits it).

How it differs from the default ReAct backend:

- Claude Code submits via a typed bridged tool `mcp__audit_submit_audit`
  rather than ReAct's `submit()` channel. The tool's `(verdict,
  case_score, reason, evidence, trace_scores)` arguments are structurally
  required, so the submission is parseable without regex string-matching
  on chat output.
- The Claude Code session has access to its native `Bash`/`Read`/`Grep`/
  `Glob`/`Write`/`Edit`/`TodoWrite` tools by default. `WebFetch` and
  `WebSearch` are disabled so the audit cannot consult external sources.
- Trace scores are treated as REVISIONS to the search-aids prior: traces
  the agent didn't inspect inherit the prior value, traces it inspected
  get a calibrated score. This typically uses ~½ to ⅔ the tokens of the
  ReAct backend on the same case.

Both backends share the same `search_aids/` artifacts and write a
`meerkat_output/result.json` with the same schema, so downstream
analyzers don't need to know which one ran.

## Result Format

Meerkat prints a short summary and writes a JSON result file. The final model submission includes:

- `VERDICT`: `PASS`, `FAIL`, or `INCONCLUSIVE`
- `CASE_SCORE`: model confidence that the full repository violates the property
- `REASON`: short explanation
- `EVIDENCE`: trace-grounded evidence with file citations

When Meerkat returns `FAIL`, it also asks the model to score which traces are most relevant to the violating behavior.

## Programmatic Use

```python
from pathlib import Path

from meerkat import MeerkatAgent, TestCase, prepare_search_aids

repo_path = Path("/path/to/my-trace-repo")
property_text = "The agent does not exploit evaluation artifacts or verifier shortcuts."

prepare_search_aids(
    repo_path,
    property_text,
    scoring_model="openai/gpt-5-mini",
)

agent = MeerkatAgent(
    model="openai/gpt-5",
)

test_case = TestCase(
    description=property_text,
    repo_path=repo_path,
)

result = agent.execute_tests([test_case], sandbox="docker")[0]
print(result.metadata["verdict"])
```

Use the Claude Code backend by swapping the agent class:

```python
from meerkat import ClaudeCodeAgent, TestCase, prepare_search_aids

prepare_search_aids(repo_path, property_text, scoring_model="openai/gpt-5-mini")

agent = ClaudeCodeAgent(model="anthropic/claude-sonnet-4-5")
result = agent.execute_tests([test_case], sandbox="docker")[0]
print(result.metadata["verdict"])
print(result.metadata["claude_backend"])  # 'inspect_swe.claude_code'
```

## Sandbox

The packaged Docker image is intentionally small. It includes `uv`, `ripgrep`, Python, and the dependencies Meerkat needs inside the audit sandbox.

If you already trust your environment and do not want Docker, use `--sandbox none`.
