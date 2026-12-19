# pele-harness: Hermes Agent with Clean-Context Independent Reviewer

Adapted from the official `sample_submissions/hermes-opus` harness (Apache-2.0,
`google-research/ple`), wrapping [hermes-agent](https://github.com/NousResearch/hermes-agent)
(`v0.22.2`).

## How it works

For each task, `serve.py`:

1. Starts a `taskbridge.Relay` so Hermes subprocesses communicate with the task container over local HTTP.
2. **Pass 1 (Primary Solver):** Creates an isolated Hermes home directory (`config.yaml`, `task_env` plugin, `WORK_RULES` prepended to the task statement) and runs `hermes chat --query-file <instruction> --format stream-json`. On long tasks where the reviewer pass is enabled, Pass 1 reserves a configurable time share (`REVIEWER_RESERVE_SEC`, default 40 min, capped at 25% of remaining time) so independent review always has room to run.
3. **Pass 2+ (Clean-Context Independent Reviewer):** When enabled and at least `REVIEWER_MIN_TIME_LEFT_SEC` (default 900 s, automatically skipping short smoke/MCP health checks) remains after Pass 1:
   - Collects a lightweight read-only workspace manifest and stages a deterministic zero-dependency verification helper (`engineering_check.py`) in `/tmp/ple_verify_helper.py` (cleaned up in `finally:`).
   - Starts a fresh `hermes chat` process in a brand-new `HERMES_HOME` (zero prior conversation history) instructed to independently recompute every capacity-vs-demand (`D/C`), safety factor, code factor, unit conversion, and cross-artifact consistency check directly from primary source documents and the actual delivered files.
   - **Pass-through when clean:** If the audit passes (`REVIEW_VERDICT: PASS`), deliverables are left untouched and Pass 1's summary is preserved verbatim.
   - **Catch-and-correct:** If any hard constraint or calculation fails, the reviewer fixes the design, regenerates all affected deliverables, re-runs its audit from scratch until 100% pass, and returns `REVIEW_VERDICT: REVISED` with the updated summary.
   - **Graceful fallback:** On reviewer timeout, crash, or non-zero exit, Pass 1's summary and `session.final_message` are preserved without interruption.
4. Reports normalized token usage from every pass to the evaluator via `session.usage(...)` and returns the verified final message.

### Configuration & A/B Toggles

All reviewer controls can be configured via environment variables (e.g., in `submission.yaml`'s `env:` block) or CLI flags on `serve.py`:

| Env variable | CLI flag | Default | Purpose |
|---|---|---|---|
| `REVIEWER_ENABLED` | `--reviewer` / `--no-reviewer` | `1` | Toggle Pass 2+ independent reviewer |
| `REVIEWER_MAX_ROUNDS` | `--reviewer-rounds N` | `1` | Max review rounds (`0` disables) |
| `REVIEWER_MIN_TIME_LEFT_SEC` | `--reviewer-min-time-left S` | `900` | Min remaining task time to launch review |
| `REVIEWER_RESERVE_SEC` | `--reviewer-reserve-sec S` | `2400` | Time held back from Pass 1 for review |
| `REVIEWER_MAX_SEC` | `--reviewer-max-sec S` | `3600` | Hard wall-clock cap per review round (`0` = uncapped) |
| `REVIEWER_MAX_TURNS` | `--reviewer-max-turns N` | `120` | Turn cap per review round |
| `REVIEWER_HELPER_ENABLED` | `--no-reviewer-helper` | `1` | Stage deterministic `/tmp/ple_verify_helper.py` |
| `REVIEWER_WORKSPACE_SNAPSHOT` | — | `1` | Pass read-only workspace listing to reviewer |
| `WORK_RULES_ENABLED` | `--no-work-rules` | `1` | Prepend generic `WORK_RULES` to Pass 1 |
| `COMPRESSION_THRESHOLD` | — | `0.85` | Context compaction threshold |

### Offline Test Suite

Run unit and integration tests completely offline (no model API calls):

```bash
pytest -v tests/
```

## Architecture Files

| File | Purpose |
|---|---|
| `submission.yaml` | Clones the pinned `hermes-agent` release (checking its commit), installs it into `/opt/harness/venv` with `uv`, patches it, and runs `serve.py` |
| `thinking_patch.py` | Install-time patch so Hermes sends Claude's earlier thinking back on the evaluation gateway |
| `serve.py` | Generates per-pass isolated Hermes configs, orchestrates Pass 1 + Pass 2+ reviewer, reports token usage, and handles fallbacks |
| `reviewer.py` | Reviewer config/CLI parsing, generic prompts, time-budget allocation, verdict parsing, and fail-safe reconciliation |
| `engineering_check.py` | Zero-dependency deterministic unit conversion, capacity-vs-demand (`D/C`), safety factor, limit, and cross-artifact consistency helper |
| `task_env/` | Hermes terminal backend plugin that routes shell and file operations to the task container |
| `taskbridge.py` | Serve protocol and local HTTP relay (shared across Python samples) |
| `sentry_tracing.py` | Optional zero-dependency Sentry AI Agent tracing (`stream-json` -> OTel `gen_ai.*` spans) |
| `docs/SENTRY_TRACING.md` | Tracing architecture, span schema, output guard, pre-gate, and demo guide |
| `tests/` | Offline unit and end-to-end mocked/fake-binary integration tests |

Note: `serve.py` needs only `websockets` (via `taskbridge.py`), which `hermes-agent`'s lockfile already installs. It writes `config.yaml` as JSON, which YAML parsers also read, because Hermes does not install PyYAML.

## Customizing

To switch models, change `model_api` in `submission.yaml` to any model in
[`docs/models.md`](https://github.com/google-research/ple/blob/main/docs/models.md). `serve.py` routes Claude models
(`google-cloud/claude-*`, or `anthropic/<model>` in a local run with your own
`ANTHROPIC_API_KEY`) through Hermes's native Anthropic provider, and all other
models through its OpenAI-compatible provider using `MODEL_BASE_URL`.

In `serve.py`, you can also tune `MAX_TURNS` (maximum tool-calling turns,
500 by default as in Hermes, so the task's time limit ends a run),
`BUDGET_MARGIN_SEC` (how early before the task deadline Hermes is told to wrap
up), `AUX_TIMEOUT_SEC` (the timeout of the compressor's summary call),
`REQUEST_TIMEOUT_SEC` and `STREAM_IDLE_SEC` (the model calls' timeouts), and
`DISABLED_TOOLSETS`.
