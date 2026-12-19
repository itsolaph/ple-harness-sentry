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

"""Unit tests for optional Sentry AI Agent tracing, output guard, and pre-gate."""

from __future__ import annotations

import asyncio
import json
import pathlib
import sqlite3
import sys
import types
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import reviewer
import sentry_tracing
import serve
import taskbridge


class _FakeSession:
  """Minimal in-memory Session compatible with `serve.solve()`."""

  def __init__(
      self,
      instruction: str = "Verify steel diaphragm shear capacity.",
      *,
      task_id: str = "task-diaphragm-001",
      workdir: str = "/app",
      time_left_sec: float | None = 21600.0,
      pre_gate_result: dict[str, Any] | None = None,
  ):
    self.task = {"task_id": task_id}
    self.instruction = instruction
    self.workdir = workdir
    self.mcp_servers: list[dict[str, Any]] = []
    self.final_message = ""
    self.cancelled = asyncio.Event()
    self._time_left = time_left_sec
    self._pre_gate_result = pre_gate_result
    self.logs: list[str] = []
    self.usages: list[dict[str, Any]] = []
    self.exec_calls: list[str] = []
    self.written_files: dict[str, bytes] = {}

  def time_left(self) -> float | None:
    return self._time_left

  async def log(self, text: str) -> None:
    self.logs.append(text)

  async def usage(
      self,
      model: str,
      input_tokens: int = 0,
      output_tokens: int = 0,
      cache_read_tokens: int = 0,
  ) -> None:
    self.usages.append({
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read_tokens,
    })

  async def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]:
    del timeout_sec
    self.exec_calls.append(command)
    if command == reviewer.MANIFEST_COMMAND:
      return {
          "exit_code": 0,
          "output": "1200\t1700000000\t./deliverables/schedule.csv\n",
          "truncated": False,
          "timed_out": False,
      }
    if command.startswith("rm -f "):
      self.written_files.pop(reviewer.HELPER_CONTAINER_PATH, None)
      return {"exit_code": 0, "output": "", "truncated": False, "timed_out": False}
    if self._pre_gate_result is not None:
      return dict(self._pre_gate_result)
    return {"exit_code": 0, "output": "PASS all checks", "truncated": False, "timed_out": False}

  async def write_file(
      self, path: str, data: bytes | str, append: bool = False
  ) -> int:
    raw = data.encode() if isinstance(data, str) else bytes(data)
    if append and path in self.written_files:
      self.written_files[path] += raw
    else:
      self.written_files[path] = raw
    return len(self.written_files[path])


@pytest.fixture(autouse=True)
def _base_env(monkeypatch):
  monkeypatch.setenv("MODEL_NAME", "deepseek/deepseek-v4.1-flash-1214")
  monkeypatch.setenv("MODEL_BASE_URL", "http://127.0.0.1:1/v1")
  monkeypatch.setenv("MODEL_API_KEY", "dummy-key")
  monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
  monkeypatch.delenv("SENTRY_DSN", raising=False)
  monkeypatch.delenv("SENTRY_CONVERSATION_ID", raising=False)
  monkeypatch.setattr(serve, "_ACTIVE_CONFIG", None)


async def _emit(on_line, events: list[dict[str, Any]]) -> None:
  for ev in events:
    await on_line(json.dumps(ev).encode("utf-8"))


def _attr_val(span: dict[str, Any], key: str) -> Any:
  entry = (span.get("attributes") or {}).get(key)
  if isinstance(entry, dict) and "value" in entry:
    return entry["value"]
  return entry


def _extract_spans(transport: Any) -> list[dict[str, Any]]:
  spans: list[dict[str, Any]] = []
  for env in transport.envelopes:
    for item in env.items:
      try:
        payload = json.loads(item.get_bytes())
      except ValueError:
        continue
      if isinstance(payload, dict) and isinstance(payload.get("items"), list):
        spans.extend(payload["items"])
  return spans


def test_noop_without_dsn(monkeypatch):
  assert sentry_tracing.init_sentry(dsn="") is False
  monkeypatch.setattr(sentry_tracing, "_INITIALIZED", False)

  session = _FakeSession()

  async def fake_run(argv, sess, *, env, cwd, on_line, stop_before_sec, log_prefix):
    del argv, sess, env, cwd, stop_before_sec, log_prefix
    await _emit(on_line, [
        {"type": "system", "subtype": "init"},
        {"type": "text", "text": "Done cleanly."},
        {"type": "result", "text": "Done cleanly.", "tokens": {"input": 100, "output": 20}},
    ])
    return taskbridge.Finished(code=0, stderr="", stopped=False)

  monkeypatch.setattr(taskbridge, "run_process", fake_run)
  answer = asyncio.run(serve.solve(session, config=reviewer.ReviewerConfig(enabled=False)))
  assert answer == "Done cleanly."


def test_redaction_and_detectors():
  redacted = sentry_tracing.redact_and_clip(
      "Authorization: Bearer super_secret_token_123456 "
      "https://abcdef123456@o999999.ingest.us.sentry.io/123456 sk-abcdefghij1234567890"
  )
  assert "super_secret_token_123456" not in redacted
  assert "abcdef123456@" not in redacted
  assert "sk-abcdefghij1234567890" not in redacted

  broken, reason = sentry_tracing.detect_broken_tool_call(
      "terminal", None, "Traceback (most recent call last):\nModuleNotFoundError: foo", False
  )
  assert broken is True and reason == "python_traceback"

  clean, _ = sentry_tracing.detect_broken_tool_call(
      "terminal", None, "exit_code: 0\nPASS 12 checks, 0 failed", False
  )
  assert clean is False

  risk, est, guarded = sentry_tracing.detect_wasted_token_risk(
      "read_file", {"path": "/app/spec.pdf"}, "%PDF-1.7 raw bytes"
  )
  assert risk == "binary_read_file" and est > 0 and guarded is False

  risk_b64, _, _ = sentry_tracing.detect_wasted_token_risk(
      "terminal", {"command": "base64 spec.pdf"}, "A" * 600
  )
  assert risk_b64 == "base64_readback"

  risk_big, _, _ = sentry_tracing.detect_wasted_token_risk(
      "terminal", {"command": "cat solver.log"}, "line\n" * 1200
  )
  assert risk_big == "oversized_tool_output"

  risk_guarded, _, is_guarded = sentry_tracing.detect_wasted_token_risk(
      "terminal",
      {"command": "cat solver.log"},
      "head\n[ple-guard: output truncated from 60000 chars (oversized_output) to 5400 chars]\ntail",
  )
  assert risk_guarded is None and is_guarded is True


def test_pre_gate_evaluator():
  assert reviewer.evaluate_pre_gate_output(0, "PASS 6/6 checks | max D/C=0.84") == (
      True,
      "clean_skip",
  )
  assert reviewer.evaluate_pre_gate_output(0, "") == (False, "needs_review")
  assert reviewer.evaluate_pre_gate_output(0, "WARN Zone A D/C=0.97") == (
      False,
      "needs_review",
  )
  assert reviewer.evaluate_pre_gate_output(1, "FAIL Zone A D/C=1.18") == (
      False,
      "needs_review",
  )


def test_pre_gate_clean_skip_and_findings_injection(monkeypatch):
  calls = []

  async def fake_run(argv, sess, *, env, cwd, on_line, stop_before_sec, log_prefix):
    del sess, env, cwd, stop_before_sec, log_prefix
    query = pathlib.Path(argv[argv.index("--query-file") + 1]).read_text()
    calls.append(query)
    if len(calls) == 1:
      text = "Pass 1 completed schedule."
    else:
      text = "REVIEW_VERDICT: REVISED\n\nFixed Zone A D/C from 1.18 to 0.84."
    await _emit(on_line, [{"type": "result", "text": text, "tokens": {"input": 200, "output": 50}}])
    return taskbridge.Finished(code=0, stderr="", stopped=False)

  monkeypatch.setattr(taskbridge, "run_process", fake_run)

  clean_session = _FakeSession(
      pre_gate_result={"exit_code": 0, "output": "PASS 5/5 checks, max D/C=0.83"}
  )
  cfg = reviewer.ReviewerConfig(enabled=True, max_rounds=1, pre_gate_cmd="python3 verify.py")
  ans_clean = asyncio.run(serve.solve(clean_session, config=cfg))
  assert len(calls) == 1
  assert ans_clean == "Pass 1 completed schedule."
  assert any("pre_gate_clean_skip" in line for line in clean_session.logs)

  calls.clear()
  fail_session = _FakeSession(
      pre_gate_result={"exit_code": 1, "output": "FAIL Zone A D/C=1.18 (> 1.00)"}
  )
  ans_fail = asyncio.run(serve.solve(fail_session, config=cfg))
  assert len(calls) == 2
  assert "Deterministic Pre-Gate Findings" in calls[1]
  assert "FAIL Zone A D/C=1.18" in calls[1]
  assert "Fixed Zone A D/C" in ans_fail


def test_task_env_output_guard(monkeypatch):
  # Stub Hermes base classes only if not present in the offline test env.
  if "agent.terminal_env_provider" not in sys.modules:
    agent_mod = types.ModuleType("agent")
    provider_mod = types.ModuleType("agent.terminal_env_provider")
    provider_mod.TerminalEnvironmentProvider = object
    tools_mod = types.ModuleType("tools")
    envs_mod = types.ModuleType("tools.environments")
    base_mod = types.ModuleType("tools.environments.base")
    base_mod.BaseEnvironment = object
    out_mod = types.ModuleType("tools.environments.base_output")
    out_mod._ThreadedProcessHandle = object
    monkeypatch.setitem(sys.modules, "agent", agent_mod)
    monkeypatch.setitem(sys.modules, "agent.terminal_env_provider", provider_mod)
    monkeypatch.setitem(sys.modules, "tools", tools_mod)
    monkeypatch.setitem(sys.modules, "tools.environments", envs_mod)
    monkeypatch.setitem(sys.modules, "tools.environments.base", base_mod)
    monkeypatch.setitem(sys.modules, "tools.environments.base_output", out_mod)

  import importlib.util

  spec = importlib.util.spec_from_file_location("task_env_test_mod", ROOT / "task_env" / "__init__.py")
  assert spec and spec.loader
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)

  monkeypatch.setenv("PLE_TOOL_OUTPUT_GUARD", "1")
  monkeypatch.setenv("PLE_MAX_TOOL_OUTPUT_CHARS", "2000")
  big = "HEAD_MARKER\n" + ("solver iteration log line 12345\n" * 400) + "\nTAIL_MARKER"
  guarded = mod._apply_output_guard(big, "cat fea.log")
  assert "[ple-guard:" in guarded
  assert "HEAD_MARKER" in guarded
  assert "TAIL_MARKER" in guarded
  assert len(guarded) < len(big)

  b64_dump = "prefix " + ("A" * 1500) + " suffix"
  guarded_b64 = mod._apply_output_guard(b64_dump, "base64 spec.pdf")
  assert "[ple-guard:" in guarded_b64
  assert "base64_blob" in guarded_b64
  assert "A" * 1200 not in guarded_b64


def test_full_sentry_span_hierarchy_and_state_db_fallback(monkeypatch):
  if not sentry_tracing.is_available():
    pytest.skip("sentry-sdk not installed in this environment")

  import sentry_sdk
  from sentry_sdk.transport import Transport

  class MemTransport(Transport):
    def __init__(self, options=None):
      super().__init__(options)
      self.envelopes = []

    def capture_envelope(self, envelope):
      self.envelopes.append(envelope)

  transport = MemTransport()
  assert sentry_tracing.init_sentry(
      dsn="https://public@example.ingest.sentry.io/1",
      environment="test",
      transport=transport,
  )

  session = _FakeSession(task_id="conv-test-42")
  call_num = 0

  async def fake_run(argv, sess, *, env, cwd, on_line, stop_before_sec, log_prefix):
    nonlocal call_num
    del argv, sess, cwd, stop_before_sec, log_prefix
    call_num += 1
    if call_num == 1:
      await _emit(on_line, [
          {"type": "system", "subtype": "init"},
          {"type": "text", "text": "Inspecting workspace..."},
          {"type": "tool_use", "name": "read_file", "tool_call_id": "c1", "input": {"path": "docs/spec.pdf"}},
          {"type": "tool_result", "name": "read_file", "tool_call_id": "c1", "output": "%PDF-1.7\n" + "X" * 5000, "duration_ms": 18, "is_error": False},
          {"type": "tool_use", "name": "terminal", "tool_call_id": "c2", "input": {"command": "python3 missing.py"}},
          {"type": "tool_result", "name": "terminal", "tool_call_id": "c2", "output": "FileNotFoundError: missing.py", "duration_ms": 9, "is_error": True},
          {"type": "tool_use", "name": "terminal", "tool_call_id": "c3", "input": {"command": "python3 missing.py"}},
          {"type": "tool_result", "name": "terminal", "tool_call_id": "c3", "output": "FileNotFoundError: missing.py", "duration_ms": 7, "is_error": True},
          {"type": "text", "text": "Draft ready."},
          {"type": "result", "text": "Draft ready.", "tokens": {"input": 1000, "cache_read": 3000, "output": 200}},
      ])
      return taskbridge.Finished(code=0, stderr="", stopped=False)

    # Pass 2 simulates timeout without terminal `result` event; write state.db usage!
    db_path = pathlib.Path(env["HERMES_HOME"]) / "state.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE session_model_usage ("
        "input_tokens INT, output_tokens INT, cache_read_tokens INT, "
        "cache_write_tokens INT, api_call_count INT, reasoning_tokens INT, estimated_cost_usd REAL)"
    )
    conn.execute("INSERT INTO session_model_usage VALUES (400, 150, 900, 0, 3, 75, 0.0123)")
    conn.commit()
    conn.close()
    await _emit(on_line, [
        {"type": "system", "subtype": "init"},
        {"type": "text", "text": "Starting independent review..."},
    ])
    await asyncio.sleep(5)
    return taskbridge.Finished(code=0, stderr="", stopped=False)

  monkeypatch.setattr(taskbridge, "run_process", fake_run)
  cfg = reviewer.ReviewerConfig(enabled=True, max_rounds=1, max_sec=0.25)
  answer = asyncio.run(serve.solve(session, config=cfg))
  assert answer == "Draft ready."
  sentry_sdk.flush(timeout=5.0)

  spans = _extract_spans(transport)
  by_name = {}
  for sp in spans:
    by_name.setdefault(sp.get("name"), []).append(sp)

  assert "ple.solve" in by_name
  root = by_name["ple.solve"][0]
  assert _attr_val(root, "sentry.op") == "ai.pipeline"
  assert _attr_val(root, "gen_ai.conversation.id") == "conv-test-42"
  assert _attr_val(root, "ple.reviewer_outcome") == "FALLBACK_TIMEOUT"

  agents = by_name.get("invoke_agent ple-primary", []) + by_name.get("invoke_agent ple-review1", [])
  assert len(agents) == 2
  for ag in agents:
    assert ag.get("parent_span_id") == root["span_id"]
    assert _attr_val(ag, "gen_ai.conversation.id") == "conv-test-42"

  p1_id = by_name["invoke_agent ple-primary"][0]["span_id"]
  p2_id = by_name["invoke_agent ple-review1"][0]["span_id"]

  p1_children = [sp for sp in spans if sp.get("parent_span_id") == p1_id]
  ops = {_attr_val(sp, "sentry.op") for sp in p1_children}
  assert ops == {"gen_ai.chat", "gen_ai.execute_tool"}

  # Verify broken retry loop & wasted token attributes on tool spans.
  tool_spans = [sp for sp in p1_children if _attr_val(sp, "sentry.op") == "gen_ai.execute_tool"]
  assert len(tool_spans) == 3
  assert any(_attr_val(sp, "ple.wasted_token_risk") == "binary_read_file" for sp in tool_spans)
  error_tools = [sp for sp in tool_spans if sp.get("status") == "error"]
  assert len(error_tools) == 2
  assert any(_attr_val(sp, "ple.consecutive_tool_errors") == 2 for sp in error_tools)
  assert any(_attr_val(sp, "ple.tool.retry_loop") is True for sp in error_tools)

  # Verify exact usage attached once on Pass 1 final chat span.
  p1_usage_spans = [
      sp for sp in p1_children if _attr_val(sp, "gen_ai.usage.input_tokens") is not None
  ]
  assert len(p1_usage_spans) == 1
  assert _attr_val(p1_usage_spans[0], "gen_ai.usage.input_tokens") == 4000
  assert _attr_val(p1_usage_spans[0], "gen_ai.usage.cache_read.input_tokens") == 3000
  assert _attr_val(p1_usage_spans[0], "gen_ai.usage.output_tokens") == 200
  assert _attr_val(p1_usage_spans[0], "gen_ai.usage.total_tokens") == 4200
  assert _attr_val(p1_usage_spans[0], "ple.usage_source") == "stream_result"

  # Verify state.db fallback rescued Pass 2 telemetry despite timeout.
  p2_children = [sp for sp in spans if sp.get("parent_span_id") == p2_id]
  p2_usage_spans = [
      sp for sp in p2_children if _attr_val(sp, "gen_ai.usage.input_tokens") is not None
  ]
  assert len(p2_usage_spans) == 1
  assert _attr_val(p2_usage_spans[0], "ple.usage_source") == "state_db_fallback"
  assert _attr_val(p2_usage_spans[0], "gen_ai.usage.input_tokens") == 1300
  assert _attr_val(p2_usage_spans[0], "gen_ai.usage.output_tokens") == 150
  assert _attr_val(p2_usage_spans[0], "ple.api_call_count") == 3
  assert _attr_val(p2_usage_spans[0], "ple.reasoning_tokens") == 75
