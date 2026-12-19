# Sentry AI Agent Tracing for `ple-harness`

`ple-harness` spawns `hermes chat --format stream-json` as an isolated child subprocess (`serve.py`), so in-process SDK auto-instrumentation (`OpenAIIntegration`, `AnthropicIntegration`) cannot see model turns, tool executions, or retries happening inside the child process.

`sentry_tracing.py` solves that gap without adding any required runtime dependency: it parses Hermes `stream-json` events plus SQLite `state.db` fallback telemetry directly in the parent process and emits OpenTelemetry-aligned `gen_ai.*` spans via the `sentry-sdk` v3 span API.

## Span Hierarchy

```text
ple.solve (sentry.op = "ai.pipeline")
  |-- invoke_agent ple-primary (sentry.op = "gen_ai.invoke_agent")
  |     |-- chat <model> (sentry.op = "gen_ai.chat")
  |     |-- execute_tool <tool> (sentry.op = "gen_ai.execute_tool")  # sibling of chat
  |     `-- chat <model> (sentry.op = "gen_ai.chat")
  |-- deterministic_pre_gate (sentry.op = "ple.pre_gate")             # optional
  `-- invoke_agent ple-review1 (sentry.op = "gen_ai.invoke_agent")    # same conversation id
```

Design notes:
- **Strict sibling ordering:** Each `gen_ai.chat` span is closed before its `gen_ai.execute_tool` span starts so LLM latency never falsely absorbs tool execution time.
- **Conversation grouping:** `sentry_sdk.ai.set_conversation_id()` binds the same `gen_ai.conversation.id` across Pass 1 (`ple-primary`) and Pass 2+ (`ple-review1`).
- **Zero-overhead opt-in:** When `sentry-sdk` is absent or `SENTRY_DSN` is unset, every tracing call degrades to a no-op so offline tests and baseline deployments stay unchanged.
- **Secret redaction:** Bearer tokens, Sentry DSNs, and common API key prefixes are redacted and clipped before span attributes leave the process.

## Anti-Patterns Flagged on Spans

1. **Broken tool calls and retry loops:** Sets `status = error`, `error.type = "BrokenToolCall"`, `ple.tool.error_reason`, and `ple.consecutive_tool_errors` (with `ple.tool.retry_loop = true` at streak >= 2) when `is_error`, Python tracebacks, or non-zero exit codes occur.
2. **Wasted-token risks:** Flags `binary_read_file` (`read_file` on `.pdf`, `.xlsx`, `.docx`, `.dxf`, `.zip`, images, or `%PDF-`/`PK` headers), `base64_readback`, and `oversized_tool_output` (>= 4,500 chars unguarded).
3. **Timeout telemetry rescue:** Reports `ple.usage_source = "stream_result"` vs `"state_db_fallback"` (plus `ple.api_call_count`, `ple.reasoning_tokens`, and `ple.estimated_cost_usd` when `state.db` contains them).

## Harness Fixes Verified via Traces

1. **Tool output & base64 guard (`task_env/__init__.py`):** Optional `PLE_TOOL_OUTPUT_GUARD=1` (`--tool-output-guard`, `--max-tool-output-chars`) truncates oversized/binary/base64 command outputs with a `[ple-guard: ...]` banner before tokens hit the model context, and replaces Linux-only `stat -c %s` with POSIX `wc -c`.
2. **Hermes retry-loop warnings (`serve.py`):** Enables `tool_loop_guardrails` in isolated `config.yaml` and moves `run_budget` into `agent.run_budget_seconds` for Hermes v1.0.6 gateway compatibility.
3. **Fail-closed deterministic pre-gate (`reviewer.py`, `serve.py`):** Optional `REVIEWER_PREGATE_CMD` (`--pre-gate-cmd`) runs a verification script before Pass 2. It skips redundant full-LLM Pass 2 (`PRE_GATE_CLEAN_SKIP`) only when exit code is `0`, output is non-empty, and zero `FAIL`/`WARN`/`ERROR`/`Traceback` markers appear; otherwise it injects exact findings directly into Round 1's reviewer prompt.

## Configuration

| Env var | CLI flag | Default | Purpose |
| --- | --- | --- | --- |
| `SENTRY_DSN` | - | unset (disabled) | Enables Sentry tracing when set |
| `SENTRY_ENVIRONMENT` | - | `ple-harness` | Sentry environment tag |
| `SENTRY_RELEASE` | - | `ple-harness@sentry-tracing` | Sentry release tag |
| `SENTRY_TRACES_SAMPLE_RATE` | - | `1.0` | Trace sampling rate (`0.0`-`1.0`) |
| `SENTRY_CONVERSATION_ID` | - | derived from task id/hash | Overrides `gen_ai.conversation.id` |
| `PLE_TOOL_OUTPUT_GUARD` | `--tool-output-guard` | `false` | Truncates oversized/binary/base64 outputs |
| `PLE_MAX_TOOL_OUTPUT_CHARS` | `--max-tool-output-chars` | `8000` | Inline character cap for output guard |
| `REVIEWER_PREGATE_CMD` | `--pre-gate-cmd` | empty | Deterministic script run before Pass 2 |
| `TOOL_LOOP_GUARDRAILS` | - | `true` | Enables Hermes retry-loop warnings |

## Verification & Reproducing the Demo

Run offline tests both with and without `sentry-sdk`:

```bash
uv run --with pytest --with websockets --with sentry-sdk pytest -v
uv run --with pytest --with websockets pytest -v
```

Run the self-contained synthetic structural-engineering demo against any OpenAI-compatible model endpoint:

```bash
export MODEL_NAME="your-model-id"
export MODEL_BASE_URL="https://your-endpoint/v1"
export MODEL_API_KEY="your-api-key"
export SENTRY_DSN="https://your-public-key@o0.ingest.us.sentry.io/0"
export HERMES_BIN="$(command -v hermes)"

uv run --with websockets --with sentry-sdk python3 demo/run_sentry_demo.py
```

The runner writes non-secret trace IDs, conversation IDs, latencies, and token totals to `demo/results_summary.json`.
