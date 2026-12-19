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

"""Offline integration tests for `serve.py` with mocked and fake-binary Hermes."""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import stat
import sys
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import reviewer
import serve
import taskbridge


class FakeSession:
  """In-memory stand-in for `taskbridge.Session` with zero network I/O."""

  def __init__(
      self,
      instruction: str = "Design component X per /app/spec.txt.",
      *,
      workdir: str = "/app",
      time_left_sec: float | None = 21600.0,
      manifest_outputs: list[str] | None = None,
  ):
    self.instruction = instruction
    self.workdir = workdir
    self.mcp_servers: list[dict[str, Any]] = []
    self.final_message = ""
    self.cancelled = asyncio.Event()
    self._time_left = time_left_sec
    self._manifest_outputs = list(
        manifest_outputs
        if manifest_outputs is not None
        else ["1024\t1700000000\t./out.xlsx\n"]
    )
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
      out = self._manifest_outputs.pop(0) if self._manifest_outputs else ""
      return {"exit_code": 0, "output": out, "truncated": False, "timed_out": False}
    if command.startswith("rm -f "):
      self.written_files.pop(reviewer.HELPER_CONTAINER_PATH, None)
      return {"exit_code": 0, "output": "", "truncated": False, "timed_out": False}
    return {"exit_code": 0, "output": "", "truncated": False, "timed_out": False}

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
def model_env(monkeypatch):
  monkeypatch.setenv("MODEL_NAME", "gemini-4-hydrogen")
  monkeypatch.setenv("MODEL_BASE_URL", "http://127.0.0.1:1/v1")
  monkeypatch.setenv("MODEL_API_KEY", "dummy-offline-test-key")
  monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
  monkeypatch.setattr(serve, "_ACTIVE_CONFIG", None)


async def _emit(on_line, events: list[dict[str, Any]]) -> None:
  for ev in events:
    await on_line(json.dumps(ev).encode("utf-8"))


def test_pass_through_when_clean_and_token_accounting(monkeypatch):
  session = FakeSession(
      manifest_outputs=[
          "500\t1700000000\t./deliverable.xlsx\n",
          "500\t1700000000\t./deliverable.xlsx\n",
      ]
  )
  calls: list[dict[str, Any]] = []

  async def fake_run_process(argv, sess, *, env, cwd, on_line, stop_before_sec, log_prefix):
    del sess
    query_path = pathlib.Path(argv[argv.index("--query-file") + 1])
    config = json.loads((pathlib.Path(cwd) / "config.yaml").read_text())
    calls.append({
        "hermes_home": env["HERMES_HOME"],
        "query": query_path.read_text(),
        "max_turns": config["agent"]["max_turns"],
        "stop_before_sec": stop_before_sec,
        "log_prefix": log_prefix,
    })
    if len(calls) == 1:
      await _emit(on_line, [
          {"type": "text", "text": "Primary final summary: wrote /app/deliverable.xlsx."},
          {
              "type": "result",
              "text": "Primary final summary: wrote /app/deliverable.xlsx.",
              "tokens": {"input": 1000, "cache_read": 4000, "cache_write": 200, "output": 300},
          },
      ])
    else:
      # Intermediate reviewer chatter must NOT overwrite session.final_message.
      await _emit(on_line, [
          {"type": "text", "text": "Checking /app/deliverable.xlsx now..."},
          {"type": "tool_use", "name": "terminal"},
          {"type": "text", "text": "REVIEW_VERDICT: PASS"},
          {
              "type": "result",
              "text": "REVIEW_VERDICT: PASS",
              "tokens": {"input": 500, "cache_read": 1000, "output": 120},
          },
      ])
    return taskbridge.Finished(code=0, stderr="", stopped=False)

  monkeypatch.setattr(taskbridge, "run_process", fake_run_process)

  cfg = reviewer.ReviewerConfig(enabled=True, max_rounds=1)
  answer = asyncio.run(serve.solve(session, config=cfg))

  assert len(calls) == 2
  # Distinct isolated HERMES_HOME per pass (clean context).
  assert calls[0]["hermes_home"] != calls[1]["hermes_home"]
  assert calls[0]["max_turns"] == serve.MAX_TURNS
  assert calls[1]["max_turns"] == cfg.max_turns
  assert "Primary final summary" in calls[1]["query"]
  assert "./deliverable.xlsx" in calls[1]["query"]
  # Pass-through preserves Pass 1 answer verbatim.
  assert answer == "Primary final summary: wrote /app/deliverable.xlsx."
  assert session.final_message == answer
  # Token usage reported for BOTH passes accurately.
  assert len(session.usages) == 2
  assert session.usages[0] == {
      "model": "gemini-4-hydrogen",
      "input_tokens": 5200,
      "output_tokens": 300,
      "cache_read_tokens": 4000,
  }
  assert session.usages[1] == {
      "model": "gemini-4-hydrogen",
      "input_tokens": 1500,
      "output_tokens": 120,
      "cache_read_tokens": 1000,
  }
  # Helper staged during review and cleaned up afterwards.
  assert reviewer.HELPER_CONTAINER_PATH not in session.written_files
  assert any(cmd.startswith("rm -f ") for cmd in session.exec_calls)


def test_catch_and_correct_capacity_lt_load(monkeypatch):
  session = FakeSession(
      manifest_outputs=[
          "500\t1700000000\t./design.xlsx\n",
          "540\t1700000500\t./design.xlsx\n",
      ]
  )
  call_idx = 0

  async def fake_run_process(argv, sess, *, env, cwd, on_line, stop_before_sec, log_prefix):
    nonlocal call_idx
    del argv, sess, env, cwd, stop_before_sec, log_prefix
    call_idx += 1
    if call_idx == 1:
      await _emit(on_line, [
          {
              "type": "result",
              "text": "Initial design complete: Zone A uses 16-ga deck.",
              "tokens": {"input": 2000, "cache_read": 8000, "output": 500},
          }
      ])
    else:
      await _emit(on_line, [
          {
              "type": "result",
              "text": (
                  "REVIEW_VERDICT: REVISED\n\n"
                  "Caught Zone A capacity < demand (D/C = 1.18). Upgraded Zone A to 14-ga deck "
                  "(D/C = 0.87), regenerated /app/design.xlsx, and re-verified 100% pass."
              ),
              "tokens": {"input": 1500, "cache_read": 3000, "output": 450},
          }
      ])
    return taskbridge.Finished(code=0, stderr="", stopped=False)

  monkeypatch.setattr(taskbridge, "run_process", fake_run_process)

  answer = asyncio.run(
      serve.solve(session, config=reviewer.ReviewerConfig(enabled=True, max_rounds=1))
  )
  assert "REVIEW_VERDICT" not in answer
  assert "Caught Zone A capacity < demand" in answer
  assert "D/C = 0.87" in answer
  assert session.final_message == answer
  assert len(session.usages) == 2


def test_multi_round_converges_after_revision(monkeypatch):
  session = FakeSession(
      manifest_outputs=[
          "100\t1\t./out.csv\n",
          "120\t2\t./out.csv\n",
          "120\t2\t./out.csv\n",
          "120\t2\t./out.csv\n",
      ]
  )
  step = 0

  async def fake_run_process(argv, sess, *, env, cwd, on_line, stop_before_sec, log_prefix):
    nonlocal step
    del argv, sess, env, cwd, stop_before_sec, log_prefix
    step += 1
    if step == 1:
      text = "Pass 1 draft."
    elif step == 2:
      text = "REVIEW_VERDICT: REVISED\n\nRevised after round 1."
    else:
      text = "REVIEW_VERDICT: PASS"
    await _emit(on_line, [{"type": "result", "text": text, "tokens": {"input": 100, "output": 20}}])
    return taskbridge.Finished(code=0, stderr="", stopped=False)

  monkeypatch.setattr(taskbridge, "run_process", fake_run_process)

  answer = asyncio.run(
      serve.solve(session, config=reviewer.ReviewerConfig(enabled=True, max_rounds=3))
  )
  # Pass 1 + Round 1 (REVISED) + Round 2 (PASS -> early exit, no Round 3!).
  assert step == 3
  assert answer == "Revised after round 1."
  assert len(session.usages) == 3


def test_reviewer_timeout_graceful_fallback(monkeypatch):
  session = FakeSession()
  step = 0

  async def fake_run_process(argv, sess, *, env, cwd, on_line, stop_before_sec, log_prefix):
    nonlocal step
    del argv, sess, env, cwd, stop_before_sec, log_prefix
    step += 1
    if step == 1:
      await _emit(on_line, [
          {"type": "text", "text": "Solid Pass 1 answer."},
          {"type": "result", "text": "Solid Pass 1 answer.", "tokens": {"input": 800, "output": 100}},
      ])
      return taskbridge.Finished(code=0, stderr="", stopped=False)
    # Emit partial chatter then hang past hard_timeout_sec.
    await _emit(on_line, [{"type": "text", "text": "Working on audit..."}])
    await asyncio.sleep(5)
    return taskbridge.Finished(code=0, stderr="", stopped=False)

  monkeypatch.setattr(taskbridge, "run_process", fake_run_process)

  cfg = reviewer.ReviewerConfig(enabled=True, max_rounds=1, max_sec=0.05)
  answer = asyncio.run(serve.solve(session, config=cfg))

  assert step == 2
  # Must fall back cleanly to Pass 1 and never clobber session.final_message.
  assert answer == "Solid Pass 1 answer."
  assert session.final_message == "Solid Pass 1 answer."
  assert any("FALLBACK_TIMEOUT" in log for log in session.logs)
  assert len(session.usages) == 1


def test_reviewer_error_and_exception_graceful_fallback(monkeypatch):
  # Case A: non-zero exit code in Pass 2.
  session_a = FakeSession()
  step_a = 0

  async def fake_nonzero(argv, sess, *, env, cwd, on_line, stop_before_sec, log_prefix):
    nonlocal step_a
    del argv, sess, env, cwd, stop_before_sec, log_prefix
    step_a += 1
    if step_a == 1:
      await _emit(on_line, [{"type": "result", "text": "Pass 1 OK.", "tokens": {"input": 100, "output": 50}}])
      return taskbridge.Finished(code=0, stderr="", stopped=False)
    await _emit(on_line, [{"type": "text", "text": "Half-written error text"}])
    return taskbridge.Finished(code=2, stderr="boom", stopped=False)

  monkeypatch.setattr(taskbridge, "run_process", fake_nonzero)
  ans_a = asyncio.run(serve.solve(session_a, config=reviewer.ReviewerConfig(enabled=True)))
  assert ans_a == "Pass 1 OK."
  assert session_a.final_message == "Pass 1 OK."
  assert any("FALLBACK_ERROR" in log for log in session_a.logs)

  # Case B: unexpected runtime exception launching Pass 2.
  session_b = FakeSession()
  step_b = 0

  async def fake_boom(argv, sess, *, env, cwd, on_line, stop_before_sec, log_prefix):
    nonlocal step_b
    del argv, sess, env, cwd, stop_before_sec, log_prefix
    step_b += 1
    if step_b == 1:
      await _emit(on_line, [{"type": "result", "text": "Pass 1 survived.", "tokens": {"input": 100, "output": 50}}])
      return taskbridge.Finished(code=0, stderr="", stopped=False)
    raise RuntimeError("subprocess spawn failed")

  monkeypatch.setattr(taskbridge, "run_process", fake_boom)
  ans_b = asyncio.run(serve.solve(session_b, config=reviewer.ReviewerConfig(enabled=True)))
  assert ans_b == "Pass 1 survived."
  assert any("subprocess spawn failed" in log for log in session_b.logs)


def test_toggle_off_and_short_task_skip(monkeypatch):
  calls = 0

  async def fake_run_process(argv, sess, *, env, cwd, on_line, stop_before_sec, log_prefix):
    nonlocal calls
    del argv, sess, env, cwd, stop_before_sec, log_prefix
    calls += 1
    await _emit(on_line, [{"type": "result", "text": "Single pass only.", "tokens": {"input": 300, "output": 40}}])
    return taskbridge.Finished(code=0, stderr="", stopped=False)

  monkeypatch.setattr(taskbridge, "run_process", fake_run_process)

  # 1) Disabled via config.
  s1 = FakeSession(time_left_sec=21600.0)
  ans1 = asyncio.run(serve.solve(s1, config=reviewer.ReviewerConfig(enabled=False)))
  assert ans1 == "Single pass only."
  assert calls == 1
  assert not s1.written_files

  # 2) Short smoke task (600s < 900s) auto-skips even when enabled=True.
  s2 = FakeSession(time_left_sec=600.0)
  ans2 = asyncio.run(serve.solve(s2, config=reviewer.ReviewerConfig(enabled=True)))
  assert ans2 == "Single pass only."
  assert calls == 2
  assert not s2.written_files
  assert any("insufficient_time_left" in log for log in s2.logs)


def test_pass1_startup_crash_does_not_mask_with_reviewer(monkeypatch):
  calls = 0

  async def fake_crash(argv, sess, *, env, cwd, on_line, stop_before_sec, log_prefix):
    nonlocal calls
    del argv, sess, env, cwd, on_line, stop_before_sec, log_prefix
    calls += 1
    return taskbridge.Finished(code=127, stderr="hermes not found", stopped=False)

  monkeypatch.setattr(taskbridge, "run_process", fake_crash)

  session = FakeSession(time_left_sec=21600.0)
  answer = asyncio.run(serve.solve(session, config=reviewer.ReviewerConfig(enabled=True)))
  assert calls == 1
  assert "exited with code 127" in answer
  assert any("pass1_no_output" in log for log in session.logs)


def test_pass1_reserve_stop_still_runs_reviewer(monkeypatch):
  calls = 0

  async def fake_reserve_handoff(argv, sess, *, env, cwd, on_line, stop_before_sec, log_prefix):
    nonlocal calls
    del argv, sess, env, cwd, stop_before_sec, log_prefix
    calls += 1
    if calls == 1:
      await _emit(on_line, [
          {"type": "text", "text": "Partial summary before reserve stop."},
      ])
      return taskbridge.Finished(code=-1, stderr="", stopped=True)
    await _emit(on_line, [
        {
            "type": "result",
            "text": "REVIEW_VERDICT: REVISED\n\nCompleted verification and finalized deliverables.",
            "tokens": {"input": 400, "output": 90},
        }
    ])
    return taskbridge.Finished(code=0, stderr="", stopped=False)

  monkeypatch.setattr(taskbridge, "run_process", fake_reserve_handoff)

  # 2400s remaining after Pass 1 reserve stop >= 900s min_time_left_sec.
  session = FakeSession(time_left_sec=2400.0)
  answer = asyncio.run(serve.solve(session, config=reviewer.ReviewerConfig(enabled=True)))
  assert calls == 2
  assert answer == "Completed verification and finalized deliverables."


def test_end_to_end_real_subprocess_fake_hermes(tmp_path, monkeypatch):
  """Exercises real `taskbridge.Relay`, `taskbridge.run_process`, and `Events`."""
  marker_log = tmp_path / "invocations.jsonl"
  fake_hermes = tmp_path / "fake_hermes.py"
  fake_hermes.write_text(
      f"""#!{sys.executable}
import json, os, pathlib, sys

args = sys.argv[1:]
qfile = pathlib.Path(args[args.index("--query-file") + 1])
query = qfile.read_text(encoding="utf-8")
home = os.environ["HERMES_HOME"]
cfg = json.loads((pathlib.Path(home) / "config.yaml").read_text(encoding="utf-8"))

log_path = pathlib.Path({str(marker_log)!r})
with log_path.open("a", encoding="utf-8") as f:
  f.write(json.dumps({{
      "home": home,
      "max_turns": cfg["agent"]["max_turns"],
      "is_reviewer": "independent senior engineering reviewer" in query.lower(),
      "has_relay_url": bool(os.environ.get("TASK_RELAY_URL")),
  }}) + "\\n")

if "independent senior engineering reviewer" in query.lower():
  out = "REVIEW_VERDICT: REVISED\\n\\nVerified and corrected capacity mismatch (D/C = 0.85)."
  toks = {{"input": 250, "cache_read": 100, "output": 60}}
else:
  out = "Pass 1 initial answer."
  toks = {{"input": 500, "cache_read": 200, "output": 80}}

print(json.dumps({{"type": "text", "text": out}}), flush=True)
print(json.dumps({{"type": "result", "text": out, "tokens": toks}}), flush=True)
""",
      encoding="utf-8",
  )
  fake_hermes.chmod(fake_hermes.stat().st_mode | stat.S_IXUSR)
  monkeypatch.setenv("HERMES_BIN", str(fake_hermes))

  session = FakeSession(time_left_sec=18000.0)
  answer = asyncio.run(
      serve.solve(session, config=reviewer.ReviewerConfig(enabled=True, max_rounds=1))
  )

  records = [json.loads(line) for line in marker_log.read_text().splitlines()]
  assert len(records) == 2
  assert records[0]["is_reviewer"] is False
  assert records[1]["is_reviewer"] is True
  assert records[0]["home"] != records[1]["home"]
  assert records[0]["has_relay_url"] is True
  assert records[1]["has_relay_url"] is True
  assert records[0]["max_turns"] == serve.MAX_TURNS
  assert records[1]["max_turns"] == 120
  assert answer == "Verified and corrected capacity mismatch (D/C = 0.85)."
  assert len(session.usages) == 2
  assert sum(u["input_tokens"] for u in session.usages) == (500 + 200) + (250 + 100)
  assert sum(u["output_tokens"] for u in session.usages) == 80 + 60


def test_websocket_wire_protocol_roundtrip(tmp_path, monkeypatch):
  """Tests full PLE WebSocket serve protocol (`task` -> `usage`/`log` -> `done`)."""
  fake_hermes = tmp_path / "fake_hermes_ws.py"
  fake_hermes.write_text(
      f"""#!{sys.executable}
import json, pathlib, sys

args = sys.argv[1:]
query = pathlib.Path(args[args.index("--query-file") + 1]).read_text(encoding="utf-8")
if "independent senior engineering reviewer" in query.lower():
  out = "REVIEW_VERDICT: PASS"
  toks = {{"input": 120, "cache_read": 30, "output": 15}}
else:
  out = "Wire-protocol deliverable verified at /app/output.json."
  toks = {{"input": 400, "cache_read": 100, "output": 50}}
print(json.dumps({{"type": "result", "text": out, "tokens": toks}}), flush=True)
""",
      encoding="utf-8",
  )
  fake_hermes.chmod(fake_hermes.stat().st_mode | stat.S_IXUSR)
  monkeypatch.setenv("HERMES_BIN", str(fake_hermes))
  monkeypatch.setattr(
      serve, "_ACTIVE_CONFIG", reviewer.ReviewerConfig(enabled=True, max_rounds=1)
  )

  async def run_ws_roundtrip():
    import websockets

    server = await websockets.serve(
        lambda ws: taskbridge._session(ws, serve.solve),
        "127.0.0.1",
        0,
        ping_interval=None,
    )
    port = server.sockets[0].getsockname()[1]
    received_usages: list[dict[str, Any]] = []
    done_frame: dict[str, Any] | None = None
    try:
      async with websockets.connect(f"ws://127.0.0.1:{port}/") as ws:
        await ws.send(
            json.dumps({
                "type": "task",
                "protocol": 1,
                "session": "offline-ws-test",
                "instruction": "Produce /app/output.json.",
                "workdir": "/app",
                "limits": {"agent_timeout_sec": 21600},
                "mcp_servers": [],
            })
        )
        while True:
          msg = json.loads(await ws.recv())
          kind = msg.get("type")
          if kind == "exec":
            await ws.send(
                json.dumps({
                    "type": "result",
                    "id": msg["id"],
                    "ok": True,
                    "exit_code": 0,
                    "output": "100\t1700000000\t./output.json\n",
                    "truncated": False,
                    "timed_out": False,
                })
            )
          elif kind == "write_file":
            await ws.send(
                json.dumps({"type": "result", "id": msg["id"], "ok": True, "size": 100})
            )
          elif kind == "usage":
            received_usages.append(msg)
          elif kind == "done":
            done_frame = msg
            break
          elif kind == "error":
            raise AssertionError(f"unexpected protocol error: {msg}")
    finally:
      server.close()
      await server.wait_closed()
    return done_frame, received_usages

  done_frame, usages = asyncio.run(run_ws_roundtrip())
  assert done_frame is not None
  assert done_frame["final_message"] == "Wire-protocol deliverable verified at /app/output.json."
  assert len(usages) == 2
  assert sum(u["input_tokens"] for u in usages) == 650
  assert sum(u["output_tokens"] for u in usages) == 65
  assert sum(u["cache_read_tokens"] for u in usages) == 130


def test_pass1_http_error_zero_tokens_does_not_trigger_reviewer_or_usage(
    tmp_path, monkeypatch
):
  """First-turn provider error with zero-token JSON result must not launch Pass 2."""
  fake_hermes = tmp_path / "fake_hermes_err.py"
  fake_hermes.write_text(
      f"""#!{sys.executable}
import json, sys
print(json.dumps({{
    "type": "result",
    "failed": True,
    "error": "HTTP 400 Bad Request",
    "text": "Error: HTTP 400 Bad Request",
    "tokens": {{"input": 0, "output": 0, "total": 0, "cache_read": 0, "cache_write": 0}},
}}), flush=True)
sys.exit(1)
""",
      encoding="utf-8",
  )
  fake_hermes.chmod(fake_hermes.stat().st_mode | stat.S_IXUSR)
  monkeypatch.setenv("HERMES_BIN", str(fake_hermes))

  session = FakeSession(time_left_sec=21600)
  cfg = reviewer.ReviewerConfig(enabled=True, max_rounds=1)
  answer = asyncio.run(serve.solve(session, config=cfg))

  assert session.usages == []
  assert session.final_message == ""
  assert "exited with code 1" in answer
  assert any("reviewer: skipped (pass1_no_output)" in line for line in session.logs)


def test_stopped_pass1_recovers_usage_from_state_db_and_runs_reviewer(
    tmp_path, monkeypatch
):
  """Pass 1 stopped without stdout result recovers tokens from state.db and hands off."""
  fake_hermes = tmp_path / "fake_hermes_db.py"
  fake_hermes.write_text(
      f"""#!{sys.executable}
import json, os, pathlib, sqlite3, sys

args = sys.argv[1:]
query = pathlib.Path(args[args.index("--query-file") + 1]).read_text(encoding="utf-8")
home = pathlib.Path(os.environ["HERMES_HOME"])
if "independent senior engineering reviewer" in query.lower():
  print(json.dumps({{
      "type": "result",
      "text": "REVIEW_VERDICT: REVISED\\n\\nCompleted final verification from workspace.",
      "tokens": {{"input": 300, "cache_read": 50, "output": 40}},
  }}), flush=True)
  sys.exit(0)

conn = sqlite3.connect(str(home / "state.db"))
conn.execute(
    "CREATE TABLE session_model_usage ("
    "input_tokens INTEGER, output_tokens INTEGER,"
    " cache_read_tokens INTEGER, cache_write_tokens INTEGER)"
)
conn.execute("INSERT INTO session_model_usage VALUES (1000, 120, 400, 100)")
conn.commit()
conn.close()
sys.exit(-15)
""",
      encoding="utf-8",
  )
  fake_hermes.chmod(fake_hermes.stat().st_mode | stat.S_IXUSR)
  monkeypatch.setenv("HERMES_BIN", str(fake_hermes))

  session = FakeSession(time_left_sec=21600)
  cfg = reviewer.ReviewerConfig(enabled=True, max_rounds=1)
  answer = asyncio.run(serve.solve(session, config=cfg))

  assert answer == "Completed final verification from workspace."
  assert len(session.usages) == 2
  assert session.usages[0]["input_tokens"] == 1500
  assert session.usages[0]["output_tokens"] == 120
  assert session.usages[0]["cache_read_tokens"] == 400
  assert session.usages[1]["input_tokens"] == 350
  assert session.usages[1]["output_tokens"] == 40


