# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Hermes agent harness with an optional clean-context independent reviewer pass.

Pass 1 runs `hermes chat` in an isolated home directory to solve the task.
When enabled and sufficient time budget remains, Pass 2 launches a fresh
`hermes chat` session with clean context that independently audits source
documents and actual delivered files (recomputing capacity vs. load and hard
constraint checks), passes through clean solutions untouched, or fixes and
re-verifies any discrepancies before returning the final answer.

The `task_env` plugin runs Hermes terminal commands in the task container, and
Hermes file tools operate through that terminal. The task's MCP servers are
reached through the local relay.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import pathlib
import shlex
import shutil
import sqlite3
import sys
import tempfile
from typing import Any, Callable

import reviewer
import sentry_tracing
import taskbridge

HERE = pathlib.Path(__file__).resolve().parent
HERMES = "/opt/harness/venv/bin/hermes"
# hermes's own default turn cap: the task's time limit is what ends a run
MAX_TURNS = 500
# hermes is told to wrap up this long before the limit: at max effort one model
# call can take minutes
BUDGET_MARGIN_SEC = 600
STOP_BEFORE_SEC = 60
# Claude models come with an Anthropic endpoint (ANTHROPIC_BASE_URL) and use
# hermes's Anthropic provider. Any other model uses an OpenAI-compatible
# provider on MODEL_BASE_URL, defined in config.yaml under this name.
OPENAI_PROVIDER = "task-model"
OPENAI_KEY_ENV = "TASK_MODEL_API_KEY"
# thinking_patch.py makes hermes send Claude's earlier signed thinking back to
# the endpoint this variable names (otherwise hermes strips it for any endpoint
# but Anthropic's own)
NATIVE_THINKING_ENV = "HERMES_NATIVE_THINKING_BASE_URL"
# request timeout of hermes's side calls (the compressor's summary, image
# descriptions), and how long the summary may stream nothing: at max effort it
# can think for minutes before its first token
AUX_TIMEOUT_SEC = 1800
# Request timeout and stream-idle timeout for model calls, raised from hermes's
# defaults (1800 s and 90 to 180 s) so a max-effort reply that thinks silently
# for minutes is not cut off. They are set both in the provider config and in
# the environment, which some hermes code paths read instead.
REQUEST_TIMEOUT_SEC = 3600
STREAM_IDLE_SEC = 1800
TIMEOUTS = {
    "request_timeout_seconds": REQUEST_TIMEOUT_SEC,
    "stale_timeout_seconds": STREAM_IDLE_SEC,
}
TIMEOUT_ENV = {
    "HERMES_API_TIMEOUT": str(REQUEST_TIMEOUT_SEC),
    "HERMES_STREAM_STALE_TIMEOUT": str(STREAM_IDLE_SEC),
    "HERMES_API_CALL_STALE_TIMEOUT": str(STREAM_IDLE_SEC),
    "HERMES_STREAM_READ_TIMEOUT": str(STREAM_IDLE_SEC),
}
# Claude's context window, which the compressor's summary call is told (any
# other model's window hermes looks up itself)
CLAUDE_CONTEXT = 1_000_000
# turns a delegated subagent may take (hermes's default is 250)
DELEGATE_MAX_ITERATIONS = 50
# The model's highest reasoning level, as the evaluation server picks for a
# request that names none: max for Claude and GLM, high for the others (Gemini
# and gpt-oss refuse max). REASONING_EFFORT overrides it.
HIGHEST_EFFORT = (("claude", "max"), ("glm", "max"))
# Toolsets switched off: they need the internet, a display or a person, keep
# state between runs, or are not needed for one task in a container.
DISABLED_TOOLSETS = [
    "web",
    "search",
    "x_search",
    "browser",
    "vision",
    "video",
    "image_gen",
    "video_gen",
    "tts",
    "memory",
    "session_search",
    "cronjob",
    "clarify",
    "code_execution",
    "computer_use",
    "kanban",
    "connections",
]

# Re-exported for compatibility with callers/tests expecting WORK_RULES here.
WORK_RULES = reviewer.WORK_RULES

# Active CLI-configured ReviewerConfig when started via `__main__`.
_ACTIVE_CONFIG: reviewer.ReviewerConfig | None = None


def hermes_binary() -> str:
  """Returns the Hermes executable path (`HERMES_BIN` override or default)."""
  return os.environ.get("HERMES_BIN") or HERMES


def reasoning_effort() -> str:
  """Returns the reasoning level hermes asks the task's model for.

  Returns:
    `REASONING_EFFORT` if set, else the model's level in `HIGHEST_EFFORT`, else
    `high`.
  """
  model = os.environ.get("MODEL_NAME", "").lower()
  return os.environ.get("REASONING_EFFORT") or next(
      (level for name, level in HIGHEST_EFFORT if name in model), "high"
  )


def run_budget(left: float) -> int:
  """Computes the time budget in seconds passed to Hermes.

  Hermes emits a wrap-up notice at 80% of `--run-budget`. Dividing the desired
  wrap-up time by 0.8 triggers that notice `BUDGET_MARGIN_SEC` (or 40% of
  remaining time on short tasks) before the deadline, ahead of `run_process`
  stopping Hermes at `STOP_BEFORE_SEC`.

  Args:
    left: Remaining task time in seconds.

  Returns:
    The time budget in seconds (at least 1).
  """
  wrap_up = taskbridge.time_share(left, BUDGET_MARGIN_SEC, fraction=0.4)
  return max(1, int(wrap_up / 0.8))


def model_provider() -> tuple[str, dict[str, Any], dict[str, str]]:
  """Returns the Hermes provider, its config entries, and its environment.

  Returns:
    A tuple of `(provider_name, config_dict, env_dict)` for the task's model.
    `config_dict` names the model and the provider with its `TIMEOUTS`.
    `env_dict` holds the API key under `OPENAI_KEY_ENV` and, for Claude,
    the endpoint whose thinking is sent back under `NATIVE_THINKING_ENV`.
  """
  name = os.environ["MODEL_NAME"]
  # the key of the OpenAI-compatible endpoint, which `summary_route` uses too
  env = {OPENAI_KEY_ENV: os.environ.get("MODEL_API_KEY", "")}
  if os.environ.get("ANTHROPIC_BASE_URL"):
    env[NATIVE_THINKING_ENV] = os.environ["ANTHROPIC_BASE_URL"]
    config = {"model": name, "providers": {"anthropic": TIMEOUTS}}
    return "anthropic", config, env
  entry = {
      "base_url": os.environ["MODEL_BASE_URL"],
      "key_env": OPENAI_KEY_ENV,
      "api_mode": "chat_completions",
      **TIMEOUTS,
  }
  return (
      OPENAI_PROVIDER,
      {
          "model": {"default": name, "provider": OPENAI_PROVIDER},
          "providers": {OPENAI_PROVIDER: entry},
      },
      env,
  )


def summary_route() -> dict[str, Any]:
  """Builds the configuration for Hermes's context-compaction summary calls.

  Hermes summarizes older turns via a side call, but its Anthropic helper
  rejects non-Anthropic URLs (such as the evaluation gateway) and drops turns
  without summarizing. Routing compaction through the OpenAI-compatible
  endpoint (`MODEL_BASE_URL`) avoids this check. For Claude, `context_length` is
  also set explicitly so Hermes does not fall back to a smaller guess.

  Returns:
    The `auxiliary.compression` entry of `config.yaml`.
  """
  route = {
      "provider": "custom",
      "model": os.environ["MODEL_NAME"],
      "base_url": os.environ["MODEL_BASE_URL"],
      "key_env": OPENAI_KEY_ENV,
      "timeout": AUX_TIMEOUT_SEC,
      "no_progress_timeout": AUX_TIMEOUT_SEC,
  }
  if os.environ.get("ANTHROPIC_BASE_URL"):
    route["context_length"] = CLAUDE_CONTEXT
  return route


def hermes_config(
    session: taskbridge.Session,
    relay: taskbridge.Relay,
    model: dict[str, Any],
    *,
    max_turns: int = MAX_TURNS,
    compression_threshold: float = reviewer.DEFAULT_COMPRESSION_THRESHOLD,
    tool_loop_guardrails: bool = True,
    run_budget_sec: int | None = None,
) -> dict[str, Any]:
  """Builds the Hermes `config.yaml` dictionary for a task session.

  Args:
    session: The active task session.
    relay: The local HTTP relay for the task container.
    model: Model configuration entries from `model_provider`.
    max_turns: Turn cap for this Hermes session.
    compression_threshold: Context fraction that triggers compaction.
    tool_loop_guardrails: Whether to enable Hermes retry-loop warnings.
    run_budget_sec: Optional wall-clock run budget written to `agent.run_budget_seconds`.

  Returns:
    The configuration dictionary to serialize as `config.yaml`.
  """
  agent_cfg: dict[str, Any] = {
      "max_turns": max_turns,
      "disabled_toolsets": DISABLED_TOOLSETS,
      "reasoning_effort": reasoning_effort(),
  }
  if run_budget_sec is not None:
    agent_cfg["run_budget_seconds"] = run_budget_sec
  config: dict[str, Any] = {
      **model,
      "toolsets": ["hermes-cli"],
      "agent": agent_cfg,
      "memory": {"memory_enabled": False, "user_profile_enabled": False},
      "compression": {"enabled": True, "threshold": compression_threshold},
      "terminal": {"backend": "task", "cwd": session.workdir, "timeout": 180},
      "delegation": {"max_iterations": DELEGATE_MAX_ITERATIONS},
      "checkpoints": {"enabled": False},
      "auxiliary": {
          "title_generation": {"enabled": False},
          "compression": summary_route(),
          "vision": {"timeout": AUX_TIMEOUT_SEC},
      },
      "curator": {"enabled": False},
      "security": {"allow_lazy_installs": False},
      "updates": {"check": False},
      "plugins": {"enabled": ["task_env"]},
      "mcp_servers": {
          s["name"]: {"url": relay.mcp_url(s["name"])}
          for s in session.mcp_servers
      },
  }
  if tool_loop_guardrails:
    config["tool_loop_guardrails"] = {
        "warnings_enabled": True,
        "hard_stop_enabled": False,
        "warn_after": {
            "exact_failure": 2,
            "same_tool_failure": 3,
            "idempotent_no_progress": 2,
        },
    }
  return config


class Events:
  """Collects Hermes stream-json events and tracks the latest response text.

  When `update_session_final` is True (Pass 1), text emitted after the last
  tool call is stored as `session.final_message`, ensuring a cancelled task or
  early exit still has an answer. For reviewer passes (`update_session_final=False`),
  text is tracked locally so intermediate reviewer chatter never overwrites a
  valid Pass 1 summary if the task is interrupted.
  """

  def __init__(
      self,
      session: taskbridge.Session,
      *,
      update_session_final: bool = True,
      on_event: Callable[[dict[str, Any]], None] | None = None,
  ):
    self.session = session
    self.update_session_final = update_session_final
    self.on_event = on_event
    self.result: dict[str, Any] = {}
    self.tail: list[str] = []
    self.latest_text: str = ""
    self.had_tool_activity: bool = False
    self.had_stream_text: bool = False

  @property
  def failed(self) -> bool:
    """Returns True if the terminal `result` event reported an error."""
    return bool(self.result.get("failed") or self.result.get("error"))

  async def on_line(self, line: bytes) -> None:
    """Processes one line of stream-json output from Hermes.

    Args:
      line: Raw line bytes read from the Hermes stdout stream.
    """
    try:
      event = json.loads(line)
    except ValueError:
      return
    if not isinstance(event, dict):
      return
    if self.on_event is not None:
      with contextlib.suppress(Exception):
        self.on_event(event)
    kind = event.get("type")
    if kind == "result":
      self.result = event
      is_error = bool(event.get("failed") or event.get("error"))
      text = event.get("text")
      if isinstance(text, str) and text.strip():
        if not is_error:
          self.latest_text = text.strip()
          if self.update_session_final:
            self.session.final_message = self.latest_text
    elif kind in ("tool_use", "tool_result"):
      self.had_tool_activity = True
      self.tail = []
    elif kind == "text" and isinstance(event.get("text"), str):
      self.tail.append(event["text"])
      joined = "".join(self.tail).strip()
      if joined:
        self.had_stream_text = True
        self.latest_text = joined
        if self.update_session_final:
          self.session.final_message = joined

  @property
  def answer(self) -> str:
    """Returns the final answer text from a non-error result event."""
    if self.failed:
      return ""
    text = self.result.get("text")
    return text.strip() if isinstance(text, str) else ""

  @property
  def best_text(self) -> str:
    """Returns the result text if present, else the latest assistant text."""
    return self.answer or self.latest_text


def _normalize_token_totals(
    inp: int, out: int, cache_read: int, cache_write: int
) -> dict[str, int] | None:
  total_in = max(0, inp) + max(0, cache_read) + max(0, cache_write)
  total_out = max(0, out)
  if total_in <= 0 and total_out <= 0:
    return None
  return {
      "input_tokens": total_in,
      "output_tokens": total_out,
      "cache_read_tokens": max(0, cache_read),
  }


def extract_usage(events: Events) -> dict[str, int] | None:
  """Extracts positive normalized token counts from a Hermes `result` event."""
  tokens = events.result.get("tokens")
  if not isinstance(tokens, dict) or not tokens:
    return None
  n = {
      k: v
      for k, v in tokens.items()
      if isinstance(v, int) and not isinstance(v, bool)
  }
  if not n:
    return None
  # input_tokens counts cached prompt tokens too
  return _normalize_token_totals(
      n.get("input", 0),
      n.get("output", 0),
      n.get("cache_read", 0),
      n.get("cache_write", 0),
  )


def read_state_db_usage(home: pathlib.Path) -> dict[str, int] | None:
  """Reads accumulated per-call token totals from Hermes `state.db` as fallback.

  When Hermes is terminated by `stop_before_sec` or `hard_timeout_sec`, it
  exits without emitting a final `result` event containing token totals.
  Hermes writes per-call usage into `state.db` (`session_model_usage` and
  `sessions`) throughout the run; reading it before deleting `HERMES_HOME`
  preserves accurate cost reporting.
  """
  db_path = home / "state.db"
  if not db_path.is_file():
    return None
  queries = (
      "SELECT COALESCE(SUM(input_tokens), 0),"
      " COALESCE(SUM(output_tokens), 0),"
      " COALESCE(SUM(cache_read_tokens), 0),"
      " COALESCE(SUM(cache_write_tokens), 0)"
      " FROM session_model_usage",
      "SELECT COALESCE(SUM(input_tokens), 0),"
      " COALESCE(SUM(output_tokens), 0),"
      " COALESCE(SUM(cache_read_tokens), 0),"
      " COALESCE(SUM(cache_write_tokens), 0)"
      " FROM sessions",
  )
  try:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
  except sqlite3.Error:
    return None
  try:
    for sql in queries:
      try:
        row = conn.execute(sql).fetchone()
      except sqlite3.Error:
        continue
      if row and len(row) == 4:
        usage = _normalize_token_totals(
            int(row[0] or 0),
            int(row[1] or 0),
            int(row[2] or 0),
            int(row[3] or 0),
        )
        if usage is not None:
          return usage
  finally:
    conn.close()
  return None


def read_state_db_telemetry(home: pathlib.Path) -> dict[str, Any] | None:
  """Reads optional API call, reasoning token, and cost telemetry from `state.db`."""
  db_path = home / "state.db"
  if not db_path.is_file():
    return None
  try:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
  except sqlite3.Error:
    return None
  try:
    row = conn.execute(
        "SELECT COALESCE(SUM(api_call_count), 0),"
        " COALESCE(SUM(reasoning_tokens), 0),"
        " COALESCE(SUM(estimated_cost_usd), 0.0)"
        " FROM session_model_usage"
    ).fetchone()
    if row and len(row) == 3:
      calls = int(row[0] or 0)
      reasoning = int(row[1] or 0)
      cost = float(row[2] or 0.0)
      if calls > 0 or reasoning > 0 or cost > 0.0:
        return {
            "api_call_count": calls,
            "reasoning_tokens": reasoning,
            "estimated_cost_usd": round(cost, 6),
        }
  except sqlite3.Error:
    return None
  finally:
    conn.close()
  return None


async def report_usage(
    session: taskbridge.Session,
    model_name: str,
    events: Events,
    *,
    fallback_usage: dict[str, int] | None = None,
) -> dict[str, int] | None:
  """Reports positive token usage from `events` (or DB fallback) to `session`."""
  usage = extract_usage(events) or fallback_usage
  if usage is not None:
    await session.usage(
        model_name,
        cache_read_tokens=usage["cache_read_tokens"],
        output_tokens=usage["output_tokens"],
        input_tokens=usage["input_tokens"],
    )
  return usage


@dataclasses.dataclass(frozen=True)
class PassOutcome:
  """Structured result of one isolated Hermes subprocess run."""

  answer: str
  exit_code: int
  stopped: bool
  timed_out: bool
  usage: dict[str, int] | None
  failed: bool = False
  telemetry: dict[str, Any] | None = None


async def _run_hermes_pass(
    session: taskbridge.Session,
    relay: taskbridge.Relay,
    *,
    role: str,
    query_text: str,
    provider: str,
    model: dict[str, Any],
    model_env: dict[str, str],
    run_budget_sec: int | None,
    stop_before_sec: float,
    hard_timeout_sec: float | None = None,
    max_turns: int = MAX_TURNS,
    compression_threshold: float = reviewer.DEFAULT_COMPRESSION_THRESHOLD,
    update_session_final: bool = True,
    log_prefix: str = "hermes: ",
    conversation_id: str = "",
    tool_output_guard: bool = False,
    max_tool_output_chars: int = reviewer.DEFAULT_MAX_TOOL_OUTPUT_CHARS,
    tool_loop_guardrails: bool = True,
) -> PassOutcome:
  """Runs one Hermes subprocess in a brand-new isolated `HERMES_HOME`."""
  model_name = os.environ["MODEL_NAME"]
  with sentry_tracing.trace_agent_pass(
      role,
      model_name=model_name,
      provider=provider,
      conversation_id=conversation_id,
      query_text=query_text,
      max_turns=max_turns,
  ) as (agent_span, tracker):
    with tempfile.TemporaryDirectory(
        prefix=f"hermes-{role}-", ignore_cleanup_errors=True
    ) as scratch:
      home = pathlib.Path(scratch)
      shutil.copytree(HERE / "task_env", home / "plugins" / "task_env")
      # hermes saves long command output to a local file and points the model at
      # it, but the model's file tools read the task container. A file at that
      # directory's path turns this off.
      (home / "cache").mkdir()
      (home / "cache" / "terminal-output").touch()
      query = home / "task.md"
      query.write_text(query_text, encoding="utf-8")
      # written as JSON, which is valid YAML, so serve.py does not need PyYAML
      (home / "config.yaml").write_text(
          json.dumps(
              hermes_config(
                  session,
                  relay,
                  model,
                  max_turns=max_turns,
                  compression_threshold=compression_threshold,
                  tool_loop_guardrails=tool_loop_guardrails,
                  run_budget_sec=run_budget_sec,
              ),
              indent=2,
          ),
          encoding="utf-8",
      )
      # hermes would pick up OPENAI_* on its own; it gets the key only under the
      # names its config reads (ANTHROPIC_API_KEY, OPENAI_KEY_ENV in model_env)
      env = {
          k: v
          for k, v in relay.env().items()
          if not k.startswith(("OPENAI_", "MODEL_"))
      }
      env.update(
          model_env,
          **TIMEOUT_ENV,
          HERMES_HOME=str(home),
          TERMINAL_ENV="task",
          TERMINAL_CWD=session.workdir,
          TASK_WORKDIR=session.workdir,
          TASKBRIDGE_DIR=str(HERE),
          NO_COLOR="1",
          TERM="dumb",
      )
      if tool_output_guard:
        env["PLE_TOOL_OUTPUT_GUARD"] = "1"
        env["PLE_MAX_TOOL_OUTPUT_CHARS"] = str(max(1000, int(max_tool_output_chars)))
      argv = [
          hermes_binary(),
          "--yolo",
          "chat",
          "--query-file",
          str(query),
          "--format",
          "stream-json",
          "--model",
          model_name,
          "--provider",
          provider,
          "--ignore-rules",
          "--source",
          "tool",
      ]
      events = Events(
          session,
          update_session_final=update_session_final,
          on_event=tracker.on_event,
      )
      timed_out = False
      proc_coro = taskbridge.run_process(
          argv,
          session,
          env=env,
          cwd=str(home),
          on_line=events.on_line,
          stop_before_sec=stop_before_sec,
          log_prefix=log_prefix,
      )
      if hard_timeout_sec is not None:
        try:
          done = await asyncio.wait_for(proc_coro, timeout=hard_timeout_sec)
        except asyncio.TimeoutError:
          timed_out = True
          done = taskbridge.Finished(code=-1, stderr="", stopped=True)
          await session.log(
              f"{log_prefix}hit per-round timeout ({hard_timeout_sec:.0f} s)"
          )
      else:
        done = await proc_coro

      stream_usage = extract_usage(events)
      db_usage = None if stream_usage is not None else read_state_db_usage(home)
      extra_db = read_state_db_telemetry(home)

    usage = await report_usage(
        session, model_name, events, fallback_usage=db_usage
    )
    usage_source = (
        "stream_result"
        if stream_usage is not None
        else ("state_db_fallback" if db_usage is not None else "none")
    )
    summary = tracker.finalize(
        answer=events.best_text,
        usage=usage,
        usage_source=usage_source,
        exit_code=done.code,
        stopped=done.stopped,
        timed_out=timed_out,
        failed=events.failed,
        extra_telemetry=extra_db,
    )
    if extra_db:
      summary.update(extra_db)
    sentry_tracing.attach_agent_summary(
        agent_span,
        answer=events.best_text,
        summary=summary,
        timed_out=timed_out,
        failed=events.failed,
        exit_code=done.code,
        stopped=done.stopped,
    )
    return PassOutcome(
        answer=events.best_text,
        exit_code=done.code,
        stopped=done.stopped,
        timed_out=timed_out,
        usage=usage,
        failed=events.failed,
        telemetry=summary,
    )


async def _collect_workspace_manifest(
    session: taskbridge.Session,
) -> tuple[str, str | None]:
  """Collects a lightweight read-only workspace file listing and fingerprint."""
  try:
    result = await session.exec(reviewer.MANIFEST_COMMAND, timeout_sec=15)
  except taskbridge.Cancelled:
    raise
  except Exception:  # pylint: disable=broad-exception-caught
    return "", None
  if not isinstance(result, dict) or result.get("exit_code") != 0:
    return "", None
  output = str(result.get("output") or "")
  return output, reviewer.parse_manifest_fingerprint(output)


async def _stage_verify_helper(session: taskbridge.Session) -> str | None:
  """Uploads `engineering_check.py` to `/tmp` inside the task container."""
  helper_src = HERE / "engineering_check.py"
  if not helper_src.is_file():
    return None
  try:
    await session.write_file(
        reviewer.HELPER_CONTAINER_PATH, helper_src.read_bytes()
    )
    return reviewer.HELPER_CONTAINER_PATH
  except taskbridge.Cancelled:
    raise
  except Exception as exc:  # pylint: disable=broad-exception-caught
    await session.log(f"reviewer: helper staging skipped ({exc})")
    return None


async def _cleanup_verify_helper(
    session: taskbridge.Session, helper_path: str | None
) -> None:
  """Removes the staged verification helper from `/tmp` after review."""
  if not helper_path or session.cancelled.is_set():
    return
  with contextlib.suppress(Exception):
    await session.exec(
        f"rm -f {shlex.quote(helper_path)} /tmp/independent_audit*.py",
        timeout_sec=15,
    )


def _format_usage(usage: dict[str, int] | None) -> str:
  if not usage:
    return "none"
  return (
      f"in={usage['input_tokens']}"
      f" cached={usage['cache_read_tokens']}"
      f" out={usage['output_tokens']}"
  )


async def _run_pre_gate(
    session: taskbridge.Session,
    pre_gate_cmd: str,
    conversation_id: str,
) -> tuple[bool, str, str]:
  """Runs deterministic verification command before Pass 2 review."""
  with sentry_tracing.trace_pre_gate(
      conversation_id, command=pre_gate_cmd
  ) as span:
    try:
      res = await session.exec(pre_gate_cmd, timeout_sec=60)
    except taskbridge.Cancelled:
      raise
    except Exception as exc:  # pylint: disable=broad-exception-caught
      out = f"pre_gate_error: {type(exc).__name__}: {exc}"
      span.set_attribute("ple.pre_gate.exit_code", -1)
      span.set_attribute("ple.pre_gate.decision", "needs_review")
      span.set_attribute("ple.pre_gate.output", sentry_tracing.redact_and_clip(out, 1500))
      return False, "needs_review", out
    exit_code = int(res.get("exit_code", 1)) if isinstance(res, dict) else 1
    out = str(res.get("output") or "") if isinstance(res, dict) else ""
    clean_skip, decision = reviewer.evaluate_pre_gate_output(exit_code, out)
    span.set_attribute("ple.pre_gate.exit_code", exit_code)
    span.set_attribute("ple.pre_gate.decision", decision)
    span.set_attribute(
        "ple.pre_gate.output", sentry_tracing.redact_and_clip(out, 1500)
    )
    return clean_skip, decision, out


async def solve(
    session: taskbridge.Session,
    config: reviewer.ReviewerConfig | None = None,
) -> str:
  """Runs Pass 1 and optional Pass 2+ independent reviewer passes on `session`.

  Args:
    session: The active task session.
    config: Optional `ReviewerConfig` override (defaults to CLI/env config).

  Returns:
    The final message produced by the primary solver or verified reviewer pass.
  """
  cfg = (
      config
      if config is not None
      else (_ACTIVE_CONFIG or reviewer.ReviewerConfig.from_env())
  )
  provider, model, model_env = model_provider()
  model_name = os.environ["MODEL_NAME"]
  conv_id = sentry_tracing.resolve_conversation_id(session)
  total_in = 0
  total_out = 0
  final_outcome = "PASS1_ONLY"

  with sentry_tracing.bind_conversation(conv_id):
    with sentry_tracing.trace_pipeline(
        conv_id,
        model_name=model_name,
        provider=provider,
        reviewer_enabled=cfg.active,
        instruction=session.instruction,
    ) as pipe_span:
      async with taskbridge.Relay(session) as relay:
        p1_budget, p1_stop_before = reviewer.allocate_pass1_budget(
            session.time_left(),
            cfg,
            stop_before_sec=STOP_BEFORE_SEC,
            budget_margin_sec=BUDGET_MARGIN_SEC,
        )
        pass1 = await _run_hermes_pass(
            session,
            relay,
            role="primary",
            query_text=reviewer.build_primary_query(session.instruction, cfg),
            provider=provider,
            model=model,
            model_env=model_env,
            run_budget_sec=p1_budget,
            stop_before_sec=p1_stop_before,
            max_turns=MAX_TURNS,
            compression_threshold=cfg.compression_threshold,
            update_session_final=True,
            log_prefix="hermes: ",
            conversation_id=conv_id,
            tool_output_guard=cfg.tool_output_guard,
            max_tool_output_chars=cfg.max_tool_output_chars,
            tool_loop_guardrails=cfg.tool_loop_guardrails,
        )
        if pass1.usage:
          total_in += int(pass1.usage.get("input_tokens", 0))
          total_out += int(pass1.usage.get("output_tokens", 0))
        await session.log(
            f"pass1: exit={pass1.exit_code} stopped={pass1.stopped}"
            f" tokens=({_format_usage(pass1.usage)})"
        )
        current_answer = pass1.answer or session.final_message
        if current_answer:
          session.final_message = current_answer
        has_positive_tokens = bool(
            pass1.usage
            and (
                pass1.usage.get("input_tokens", 0) > 0
                or pass1.usage.get("output_tokens", 0) > 0
            )
        )
        pass1_has_signal = (
            (pass1.exit_code == 0 and not pass1.failed)
            or pass1.stopped
            or has_positive_tokens
            or (bool(current_answer) and not pass1.failed)
        )

        run_rev, reason = reviewer.should_run_reviewer(
            session.time_left(),
            cfg,
            cancelled=session.cancelled.is_set(),
            pass1_has_signal=pass1_has_signal,
        )
        if not run_rev:
          final_outcome = f"SKIPPED_{reason}"
          pipe_span.set_attribute("ple.reviewer_outcome", final_outcome)
          pipe_span.set_attribute("ple.total_input_tokens", total_in)
          pipe_span.set_attribute("ple.total_output_tokens", total_out)
          await session.log(f"reviewer: skipped ({reason})")
          return (
              current_answer
              or f"hermes exited with code {pass1.exit_code} without a final answer."
          )

        helper_path: str | None = None
        if cfg.helper_enabled:
          helper_path = await _stage_verify_helper(session)

        pre_gate_report = ""
        try:
          if cfg.pre_gate_cmd.strip():
            clean_skip, decision, pre_gate_out = await _run_pre_gate(
                session, cfg.pre_gate_cmd.strip(), conv_id
            )
            await session.log(f"reviewer: pre_gate decision={decision}")
            if clean_skip:
              final_outcome = "PRE_GATE_CLEAN_SKIP"
              pipe_span.set_attribute("ple.reviewer_outcome", final_outcome)
              pipe_span.set_attribute("ple.total_input_tokens", total_in)
              pipe_span.set_attribute("ple.total_output_tokens", total_out)
              await session.log("reviewer: skipped (pre_gate_clean_skip)")
              return current_answer or session.final_message
            pre_gate_report = pre_gate_out

          for round_idx in range(1, cfg.max_rounds + 1):
            ok_round, round_reason = reviewer.should_run_reviewer(
                session.time_left(),
                cfg,
                cancelled=session.cancelled.is_set(),
                pass1_has_signal=True,
            )
            if not ok_round:
              final_outcome = f"SKIPPED_{round_reason}"
              await session.log(
                  f"reviewer[{round_idx}]: skipped ({round_reason})"
              )
              break

            pre_manifest, pre_fp = ("", None)
            if cfg.workspace_snapshot:
              pre_manifest, pre_fp = await _collect_workspace_manifest(session)

            rev_query = reviewer.build_reviewer_query(
                session.instruction,
                current_answer,
                workspace_manifest=pre_manifest,
                helper_path=helper_path,
                round_index=round_idx,
                max_rounds=cfg.max_rounds,
                pre_gate_report=pre_gate_report if round_idx == 1 else "",
            )
            rev_budget, rev_hard_timeout = reviewer.allocate_reviewer_budget(
                session.time_left(),
                cfg,
                stop_before_sec=STOP_BEFORE_SEC,
                budget_margin_sec=BUDGET_MARGIN_SEC,
            )
            try:
              rev = await _run_hermes_pass(
                  session,
                  relay,
                  role=f"review{round_idx}",
                  query_text=rev_query,
                  provider=provider,
                  model=model,
                  model_env=model_env,
                  run_budget_sec=rev_budget,
                  stop_before_sec=STOP_BEFORE_SEC,
                  hard_timeout_sec=rev_hard_timeout,
                  max_turns=cfg.max_turns,
                  compression_threshold=cfg.compression_threshold,
                  update_session_final=False,
                  log_prefix=f"reviewer[{round_idx}]: ",
                  conversation_id=conv_id,
                  tool_output_guard=cfg.tool_output_guard,
                  max_tool_output_chars=cfg.max_tool_output_chars,
                  tool_loop_guardrails=cfg.tool_loop_guardrails,
              )
            except taskbridge.Cancelled:
              raise
            except Exception as exc:  # pylint: disable=broad-exception-caught
              final_outcome = f"FALLBACK_EXCEPTION_{type(exc).__name__}"
              await session.log(
                  f"reviewer[{round_idx}]: failed ({type(exc).__name__}: {exc});"
                  " keeping prior answer"
              )
              break

            if rev.usage:
              total_in += int(rev.usage.get("input_tokens", 0))
              total_out += int(rev.usage.get("output_tokens", 0))

            workspace_changed: bool | None = None
            if (
                cfg.workspace_snapshot
                and pre_fp is not None
                and not rev.timed_out
                and not session.cancelled.is_set()
            ):
              _, post_fp = await _collect_workspace_manifest(session)
              if post_fp is not None:
                workspace_changed = post_fp != pre_fp

            new_answer, outcome_tag, should_continue = (
                reviewer.reconcile_review_result(
                    current_answer,
                    rev.answer,
                    exit_code=rev.exit_code,
                    stopped=rev.stopped,
                    timed_out=rev.timed_out,
                    workspace_changed=workspace_changed,
                )
            )
            final_outcome = outcome_tag
            await session.log(
                f"reviewer[{round_idx}]: verdict={outcome_tag}"
                f" exit={rev.exit_code} stopped={rev.stopped}"
                f" workspace_changed={workspace_changed}"
                f" tokens=({_format_usage(rev.usage)})"
            )
            if new_answer and new_answer != current_answer:
              current_answer = new_answer
              session.final_message = new_answer
            if not should_continue:
              break
        finally:
          await _cleanup_verify_helper(session, helper_path)

      pipe_span.set_attribute("ple.reviewer_outcome", final_outcome)
      pipe_span.set_attribute("ple.total_input_tokens", total_in)
      pipe_span.set_attribute("ple.total_output_tokens", total_out)

  return (
      current_answer
      or session.final_message
      or f"hermes exited with code {pass1.exit_code} without a final answer."
  )


def main(argv: list[str] | None = None) -> None:
  """Parses CLI flags and starts the taskbridge WebSocket server."""
  global _ACTIVE_CONFIG
  cfg, port = reviewer.parse_cli_args(
      sys.argv[1:] if argv is None else argv
  )
  _ACTIVE_CONFIG = cfg
  sentry_tracing.init_sentry()
  taskbridge.run(solve, port=port)


if __name__ == "__main__":
  main()
