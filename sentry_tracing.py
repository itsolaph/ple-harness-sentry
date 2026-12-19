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

"""Optional Sentry AI Agent tracing for subprocess Hermes runs.

`serve.py` spawns `hermes chat --format stream-json` as an isolated child
process, so in-process LLM auto-instrumentation cannot observe model turns or
tool calls inside the child. This module maps Hermes `stream-json` events and
`state.db` fallback telemetry onto Sentry's OpenTelemetry `gen_ai.*` span
hierarchy using the `sentry-sdk` v3 span API:

  ple.solve (ai.pipeline)
    +-- invoke_agent ple-primary (gen_ai.invoke_agent)
    |     +-- chat <model> (gen_ai.chat)
    |     +-- execute_tool <tool> (gen_ai.execute_tool)   # sibling of chat
    |     +-- chat <model> (gen_ai.chat)
    +-- deterministic_pre_gate (ple.pre_gate)             # optional
    +-- invoke_agent ple-review1 (gen_ai.invoke_agent)    # same conversation id

Zero hard dependency: when `sentry-sdk` is not installed or `SENTRY_DSN` is
unset, every helper becomes a lightweight no-op so offline tests and baseline
deployments stay unaffected.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import os
import re
import time
from typing import Any, Iterator

try:
  import sentry_sdk  # type: ignore[import-not-found]
  from sentry_sdk.ai import set_conversation_id as _set_conversation_id  # type: ignore[import-not-found]
  from sentry_sdk.ai.utils import set_data_normalized  # type: ignore[import-not-found]
  from sentry_sdk.consts import OP, SPANDATA  # type: ignore[import-not-found]
  from sentry_sdk.traces import SpanStatus  # type: ignore[import-not-found]

  _SENTRY_IMPORT_OK = True
except Exception:  # pylint: disable=broad-exception-caught
  sentry_sdk = None  # type: ignore[assignment]
  _set_conversation_id = None  # type: ignore[assignment]
  set_data_normalized = None  # type: ignore[assignment]
  OP = None  # type: ignore[assignment]
  SPANDATA = None  # type: ignore[assignment]
  SpanStatus = None  # type: ignore[assignment]
  _SENTRY_IMPORT_OK = False

SPAN_ORIGIN = "manual.ai.ple_harness"
DEFAULT_ENVIRONMENT = "ple-harness"
DEFAULT_RELEASE = "ple-harness@sentry-tracing"
DEFAULT_SAMPLE_RATE = 1.0
MAX_PROMPT_CHARS = 4000
MAX_OUTPUT_CHARS = 2000
OVERSIZED_TOOL_OUTPUT_CHARS = 4500

_BINARY_EXTS = (
    ".pdf",
    ".xlsx",
    ".xls",
    ".docx",
    ".pptx",
    ".dxf",
    ".dwg",
    ".zip",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bin",
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-+/=]{12,}"), "Bearer [REDACTED]"),
    (
        re.compile(r"https://[^@\s/]+@[^\s/]*ingest[^\s/]*sentry\.io/\d+"),
        "https://[REDACTED]@sentry.invalid/0",
    ),
    (re.compile(r"\b(?:sk|pk|rk|ghp|gho|github_pat)_[A-Za-z0-9_\-]{12,}\b"), "[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED]"),
)

_BROKEN_TOOL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Traceback \(most recent call last\):"), "python_traceback"),
    (re.compile(r"\bFileNotFoundError\b"), "file_not_found"),
    (re.compile(r"\bModuleNotFoundError\b"), "module_not_found"),
    (re.compile(r"\bSyntaxError\b"), "syntax_error"),
    (re.compile(r"\bPermissionError\b"), "permission_error"),
    (re.compile(r"\bJSONDecodeError\b"), "json_decode_error"),
    (re.compile(r"command not found", re.IGNORECASE), "command_not_found"),
    (re.compile(r"No such file or directory", re.IGNORECASE), "no_such_file"),
    (re.compile(r"returned non-zero exit status\s+[1-9]\d*"), "nonzero_exit_status"),
    (re.compile(r"(?i)\bexit(?:_| )code\b\s*[:=]\s*[1-9]\d*"), "nonzero_exit_code"),
    (re.compile(r'"exit_code"\s*:\s*[1-9]\d*'), "nonzero_exit_code"),
)

_BASE64_BLOB_RE = re.compile(r"[A-Za-z0-9+/]{512,}={0,2}")
_INITIALIZED = False


class _NoopSpan:
  """Minimal stand-in mirroring `sentry_sdk.traces.Span` when tracing is off."""

  trace_id: str | None = None
  span_id: str | None = None
  status: Any = None

  def set_attribute(self, key: str, value: Any) -> None:
    del key, value

  def set_attributes(self, attributes: dict[str, Any]) -> None:
    del attributes

  def end(self) -> None:
    pass


def is_available() -> bool:
  """Returns True when `sentry-sdk` v3 imported cleanly."""
  return _SENTRY_IMPORT_OK


def enabled() -> bool:
  """Returns True when Sentry tracing has an active client configured."""
  if not _SENTRY_IMPORT_OK:
    return False
  try:
    client = sentry_sdk.get_client()
    if client is None or not client.is_active():
      return False
    opts = getattr(client, "options", {}) or {}
    return bool(opts.get("dsn") or opts.get("transport") or _INITIALIZED)
  except Exception:  # pylint: disable=broad-exception-caught
    return False


def _parse_sample_rate(raw: str | None, default: float = DEFAULT_SAMPLE_RATE) -> float:
  if raw is None or not raw.strip():
    return default
  try:
    val = float(raw.strip())
  except ValueError:
    return default
  if val != val:
    return default
  return min(1.0, max(0.0, val))


def init_sentry(
    *,
    dsn: str | None = None,
    environment: str | None = None,
    release: str | None = None,
    traces_sample_rate: float | None = None,
    transport: Any = None,
) -> bool:
  """Initializes `sentry-sdk` when a DSN (or test transport) is configured."""
  global _INITIALIZED
  if not _SENTRY_IMPORT_OK:
    return False
  resolved_dsn = (os.environ.get("SENTRY_DSN", "") if dsn is None else dsn).strip()
  if not resolved_dsn and transport is None:
    return False
  env_name = (
      environment
      or os.environ.get("SENTRY_ENVIRONMENT")
      or DEFAULT_ENVIRONMENT
  ).strip()
  rel_name = (
      release
      or os.environ.get("SENTRY_RELEASE")
      or DEFAULT_RELEASE
  ).strip()
  rate = (
      _parse_sample_rate(os.environ.get("SENTRY_TRACES_SAMPLE_RATE"))
      if traces_sample_rate is None
      else min(1.0, max(0.0, float(traces_sample_rate)))
  )
  init_kwargs: dict[str, Any] = {
      "dsn": resolved_dsn,
      "environment": env_name,
      "release": rel_name,
      "traces_sample_rate": rate,
      "data_collection": {"gen_ai": {"inputs": True, "outputs": True}},
  }
  if transport is not None:
    init_kwargs["transport"] = transport
  sentry_sdk.init(**init_kwargs)
  _INITIALIZED = True
  return True


def flush_sentry(timeout: float = 10.0) -> None:
  """Flushes buffered spans if Sentry tracing is active."""
  if not enabled():
    return
  with contextlib.suppress(Exception):
    sentry_sdk.flush(timeout=timeout)


def resolve_conversation_id(session: Any) -> str:
  """Derives a stable conversation ID linking Pass 1 and Pass 2 traces."""
  env_id = os.environ.get("SENTRY_CONVERSATION_ID", "").strip()
  if env_id:
    return env_id[:128]
  task = getattr(session, "task", None)
  if isinstance(task, dict):
    for key in ("task_id", "id", "conversation_id"):
      raw = task.get(key)
      if isinstance(raw, str) and raw.strip():
        return raw.strip()[:128]
  instruction = str(getattr(session, "instruction", "") or "")
  digest = hashlib.sha256(instruction.encode("utf-8")).hexdigest()[:12]
  return f"ple-{digest}"


def redact_and_clip(text: str, max_chars: int = MAX_OUTPUT_CHARS) -> str:
  """Redacts obvious credentials and middle-clips long payloads."""
  out = text or ""
  for pattern, replacement in _SECRET_PATTERNS:
    out = pattern.sub(replacement, out)
  if max_chars <= 0 or len(out) <= max_chars:
    return out
  if max_chars == 1:
    return out[:1]
  half = max_chars // 2
  omitted = len(out) - max_chars
  return f"{out[:half]}\n[... {omitted} chars omitted ...]\n{out[-half:]}"


def get_trace_id(span: Any) -> str | None:
  """Returns the hex trace ID attached to a Sentry span, if present."""
  tid = getattr(span, "trace_id", None)
  return str(tid) if tid else None


def _safe_set_attr(span: Any, key: str, value: Any) -> None:
  if value is None:
    return
  if isinstance(value, (bool, int, float, str)):
    attr_val: Any = value
  else:
    attr_val = redact_and_clip(json.dumps(value, ensure_ascii=False), MAX_OUTPUT_CHARS)
  with contextlib.suppress(Exception):
    span.set_attribute(key, attr_val)


def _safe_set_error(span: Any, error_type: str, reason: str = "") -> None:
  if SpanStatus is not None:
    with contextlib.suppress(Exception):
      span.status = SpanStatus.ERROR
  _safe_set_attr(span, "error.type", error_type)
  if reason:
    _safe_set_attr(span, "ple.error.reason", redact_and_clip(reason, 300))


def _safe_set_messages(span: Any, attr_name: str, messages: list[dict[str, Any]]) -> None:
  if not messages or set_data_normalized is None:
    return
  with contextlib.suppress(Exception):
    set_data_normalized(span, attr_name, messages, unpack=False)


def _safe_set_text_payload(span: Any, attr_name: str, text: str) -> None:
  if not text:
    return
  clipped = redact_and_clip(text, MAX_PROMPT_CHARS)
  if set_data_normalized is not None:
    with contextlib.suppress(Exception):
      set_data_normalized(span, attr_name, clipped, unpack=False)
      return
  _safe_set_attr(span, attr_name, clipped)


def _start_span(name: str, attributes: dict[str, Any]) -> Any:
  if not enabled():
    return _NoopSpan()
  try:
    return sentry_sdk.start_span(name=name, attributes=attributes)
  except Exception:  # pylint: disable=broad-exception-caught
    return _NoopSpan()


def _end_span(span: Any) -> None:
  with contextlib.suppress(Exception):
    span.end()


@contextlib.contextmanager
def bind_conversation(conversation_id: str) -> Iterator[None]:
  """Binds `gen_ai.conversation.id` to the active Sentry scope safely."""
  if not enabled() or _set_conversation_id is None or not conversation_id:
    yield
    return
  _set_conversation_id(conversation_id)
  try:
    yield
  finally:
    with contextlib.suppress(Exception):
      scope = sentry_sdk.get_current_scope()
      if hasattr(scope, "remove_conversation_id"):
        scope.remove_conversation_id()


@contextlib.contextmanager
def trace_pipeline(
    conversation_id: str,
    *,
    model_name: str,
    provider: str,
    reviewer_enabled: bool,
    instruction: str,
    new_trace: bool = True,
) -> Iterator[Any]:
  """Wraps one `solve()` invocation in a root `ai.pipeline` span."""
  if not enabled():
    yield _NoopSpan()
    return
  if new_trace:
    with contextlib.suppress(Exception):
      sentry_sdk.new_trace()
  attrs: dict[str, Any] = {
      "sentry.op": "ai.pipeline",
      "sentry.origin": SPAN_ORIGIN,
      SPANDATA.GEN_AI_CONVERSATION_ID: conversation_id,
      "ple.model": model_name,
      "ple.provider": provider,
      "ple.reviewer_enabled": bool(reviewer_enabled),
      "ple.instruction_chars": len(instruction or ""),
  }
  with sentry_sdk.start_span(name="ple.solve", attributes=attrs) as span:
    yield span


@contextlib.contextmanager
def trace_pre_gate(conversation_id: str, *, command: str) -> Iterator[Any]:
  """Wraps the deterministic pre-gate command executed before Pass 2."""
  if not enabled():
    yield _NoopSpan()
    return
  attrs: dict[str, Any] = {
      "sentry.op": "ple.pre_gate",
      "sentry.origin": SPAN_ORIGIN,
      SPANDATA.GEN_AI_CONVERSATION_ID: conversation_id,
      "ple.pre_gate.command": redact_and_clip(command, 500),
  }
  with sentry_sdk.start_span(name="deterministic_pre_gate", attributes=attrs) as span:
    yield span


def detect_broken_tool_call(
    tool_name: str,
    args: dict[str, Any] | None,
    output: str,
    is_error: bool,
) -> tuple[bool, str]:
  """Detects failed or crashing tool invocations from stream-json output."""
  del tool_name, args
  if is_error:
    return True, "is_error_flag"
  text = output or ""
  for pattern, reason in _BROKEN_TOOL_PATTERNS:
    if pattern.search(text):
      return True, reason
  return False, ""


def detect_wasted_token_risk(
    tool_name: str,
    args: dict[str, Any] | None,
    output: str,
) -> tuple[str | None, int, bool]:
  """Flags binary reads, base64 read-backs, and oversized tool payloads."""
  text = output or ""
  guarded = "[ple-guard:" in text
  est_tokens = max(0, len(text) // 4)
  path = ""
  if isinstance(args, dict):
    for key in ("path", "file_path", "target", "filename"):
      val = args.get(key)
      if isinstance(val, str) and val.strip():
        path = val.strip().lower()
        break
  if (
      tool_name == "read_file"
      and path.endswith(_BINARY_EXTS)
      or text.startswith("%PDF-")
      or text.startswith("PK\x03\x04")
  ):
    return "binary_read_file", est_tokens, guarded
  if _BASE64_BLOB_RE.search(text):
    return "base64_readback", est_tokens, guarded
  if len(text) >= OVERSIZED_TOOL_OUTPUT_CHARS and not guarded:
    return "oversized_tool_output", est_tokens, guarded
  return None, 0, guarded


class StreamSpanTracker:
  """Translates Hermes `stream-json` events into sibling Sentry gen_ai spans."""

  def __init__(
      self,
      *,
      role: str,
      model_name: str,
      provider: str,
      conversation_id: str,
      user_prompt: str = "",
      active: bool | None = None,
  ):
    self.role = role
    self.agent_name = f"ple-{role}"
    self.model_name = model_name
    self.provider = provider
    self.conversation_id = conversation_id
    self._user_prompt = redact_and_clip(user_prompt, MAX_PROMPT_CHARS)
    self._active = enabled() if active is None else bool(active)

    self._turn_index = 0
    self._chat_span: Any = None
    self._chat_started_at = 0.0
    self._chat_first_token_recorded = False
    self._chat_text_parts: list[str] = []
    self._chat_pending_input = self._user_prompt
    self._chat_has_recorded_any = False

    self._open_tools_by_id: dict[str, tuple[Any, str, dict[str, Any] | None, float]] = {}
    self._open_tools_by_name: dict[str, collections.deque[str]] = {}
    self._tool_seq = 0

    self.tool_calls = 0
    self.broken_tool_calls = 0
    self.consecutive_tool_errors = 0
    self.max_consecutive_tool_errors = 0
    self.wasted_token_events = 0
    self.estimated_wasted_tokens = 0
    self.guarded_tool_outputs = 0

  def _open_chat_span(self) -> None:
    if self._chat_span is not None:
      return
    self._turn_index += 1
    self._chat_started_at = time.monotonic()
    self._chat_first_token_recorded = False
    self._chat_text_parts = []
    self._chat_has_recorded_any = True
    if not self._active:
      self._chat_span = _NoopSpan()
      return
    attrs: dict[str, Any] = {
        "sentry.op": OP.GEN_AI_CHAT,
        "sentry.origin": SPAN_ORIGIN,
        SPANDATA.GEN_AI_OPERATION_NAME: "chat",
        SPANDATA.GEN_AI_PROVIDER_NAME: self.provider,
        SPANDATA.GEN_AI_REQUEST_MODEL: self.model_name,
        SPANDATA.GEN_AI_AGENT_NAME: self.agent_name,
        SPANDATA.GEN_AI_CONVERSATION_ID: self.conversation_id,
        SPANDATA.GEN_AI_RESPONSE_STREAMING: True,
        "ple.role": self.role,
        "ple.turn_index": self._turn_index,
    }
    self._chat_span = _start_span(f"chat {self.model_name}", attrs)
    if self._chat_pending_input:
      _safe_set_messages(
          self._chat_span,
          SPANDATA.GEN_AI_REQUEST_MESSAGES,
          [
              {
                  "role": "user",
                  "content": [{"type": "text", "text": self._chat_pending_input}],
              }
          ],
      )

  def _close_chat_span(
      self,
      *,
      finish_reason: str,
      tool_calls: list[dict[str, Any]] | None = None,
      response_text: str = "",
      usage: dict[str, int] | None = None,
      usage_source: str | None = None,
      extra_telemetry: dict[str, Any] | None = None,
      is_error: bool = False,
      error_type: str = "",
  ) -> None:
    span = self._chat_span
    if span is None:
      return
    self._chat_span = None
    final_text = response_text or "".join(self._chat_text_parts).strip()
    if self._active:
      _safe_set_attr(span, SPANDATA.GEN_AI_RESPONSE_MODEL, self.model_name)
      _safe_set_attr(
          span, SPANDATA.GEN_AI_RESPONSE_FINISH_REASONS, json.dumps([finish_reason])
      )
      if final_text:
        _safe_set_text_payload(span, SPANDATA.GEN_AI_RESPONSE_TEXT, final_text)
      if tool_calls:
        _safe_set_attr(
            span,
            SPANDATA.GEN_AI_RESPONSE_TOOL_CALLS,
            redact_and_clip(json.dumps(tool_calls, ensure_ascii=False), MAX_OUTPUT_CHARS),
        )
      if usage is not None:
        inp = max(0, int(usage.get("input_tokens", 0)))
        out = max(0, int(usage.get("output_tokens", 0)))
        cache_read = max(0, int(usage.get("cache_read_tokens", 0)))
        _safe_set_attr(span, SPANDATA.GEN_AI_USAGE_INPUT_TOKENS, inp)
        _safe_set_attr(span, SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS, out)
        _safe_set_attr(span, SPANDATA.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS, cache_read)
        _safe_set_attr(span, SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS, inp + out)
      if usage_source:
        _safe_set_attr(span, "ple.usage_source", usage_source)
      if extra_telemetry:
        for key, span_key in (
            ("reasoning_tokens", "ple.reasoning_tokens"),
            ("api_call_count", "ple.api_call_count"),
            ("estimated_cost_usd", "ple.estimated_cost_usd"),
        ):
          if key in extra_telemetry and extra_telemetry[key] is not None:
            _safe_set_attr(span, span_key, extra_telemetry[key])
      if is_error:
        _safe_set_error(span, error_type or "ModelError")
    _end_span(span)
    self._chat_text_parts = []
    self._chat_pending_input = ""

  def on_event(self, event: dict[str, Any]) -> None:
    """Consumes one parsed Hermes `stream-json` event dict."""
    if not isinstance(event, dict):
      return
    kind = event.get("type")
    if kind == "system" and event.get("subtype") == "init":
      self._open_chat_span()
    elif kind == "text":
      text = event.get("text")
      if isinstance(text, str) and text:
        if self._chat_span is None:
          self._open_chat_span()
        if self._active and not self._chat_first_token_recorded:
          self._chat_first_token_recorded = True
          ttft = max(0.0, time.monotonic() - self._chat_started_at)
          _safe_set_attr(
              self._chat_span, SPANDATA.GEN_AI_RESPONSE_TIME_TO_FIRST_TOKEN, round(ttft, 4)
          )
        self._chat_text_parts.append(text)
    elif kind == "tool_use":
      tool_name = str(event.get("name") or "unknown")
      raw_args = event.get("input")
      args = raw_args if isinstance(raw_args, dict) else None
      self._tool_seq += 1
      call_id = str(event.get("tool_call_id") or f"{tool_name}-{self._tool_seq}")
      self.tool_calls += 1

      # Close the active chat span FIRST so tool execution is a sibling, not a child.
      if self._chat_span is not None:
        self._close_chat_span(
            finish_reason="tool_calls",
            tool_calls=[{"id": call_id, "name": tool_name, "arguments": args or {}}],
        )

      if self._active:
        attrs: dict[str, Any] = {
            "sentry.op": OP.GEN_AI_EXECUTE_TOOL,
            "sentry.origin": SPAN_ORIGIN,
            SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
            SPANDATA.GEN_AI_TOOL_NAME: tool_name,
            SPANDATA.GEN_AI_AGENT_NAME: self.agent_name,
            SPANDATA.GEN_AI_CONVERSATION_ID: self.conversation_id,
            SPANDATA.GEN_AI_TOOL_CALL_ARGUMENTS: redact_and_clip(
                json.dumps(args or {}, ensure_ascii=False), MAX_OUTPUT_CHARS
            ),
            "ple.role": self.role,
            "ple.tool.call_id": call_id,
        }
        tool_span = _start_span(f"execute_tool {tool_name}", attrs)
      else:
        tool_span = _NoopSpan()
      self._open_tools_by_id[call_id] = (tool_span, tool_name, args, time.monotonic())
      self._open_tools_by_name.setdefault(tool_name, collections.deque()).append(call_id)
    elif kind == "tool_result":
      tool_name = str(event.get("name") or "unknown")
      raw_id = event.get("tool_call_id")
      call_id = str(raw_id) if raw_id else ""
      entry = None
      if call_id and call_id in self._open_tools_by_id:
        entry = self._open_tools_by_id.pop(call_id)
        queue = self._open_tools_by_name.get(entry[1])
        if queue:
          with contextlib.suppress(ValueError):
            queue.remove(call_id)
      elif self._open_tools_by_name.get(tool_name):
        fallback_id = self._open_tools_by_name[tool_name].popleft()
        call_id = fallback_id
        entry = self._open_tools_by_id.pop(fallback_id, None)

      output = str(event.get("output") or "")
      is_err_flag = bool(event.get("is_error", False))
      args = entry[2] if entry is not None else None
      started_at = entry[3] if entry is not None else time.monotonic()
      tool_span = entry[0] if entry is not None else None
      if tool_span is None and self._active:
        tool_span = _start_span(
            f"execute_tool {tool_name}",
            {
                "sentry.op": OP.GEN_AI_EXECUTE_TOOL,
                "sentry.origin": SPAN_ORIGIN,
                SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
                SPANDATA.GEN_AI_TOOL_NAME: tool_name,
                SPANDATA.GEN_AI_AGENT_NAME: self.agent_name,
                SPANDATA.GEN_AI_CONVERSATION_ID: self.conversation_id,
                "ple.role": self.role,
            },
        )
      elif tool_span is None:
        tool_span = _NoopSpan()

      duration_ms = event.get("duration_ms")
      if not isinstance(duration_ms, (int, float)):
        duration_ms = int((time.monotonic() - started_at) * 1000)

      broken, err_reason = detect_broken_tool_call(tool_name, args, output, is_err_flag)
      risk_kind, est_wasted, guarded = detect_wasted_token_risk(tool_name, args, output)

      if guarded:
        self.guarded_tool_outputs += 1
      if broken:
        self.broken_tool_calls += 1
        self.consecutive_tool_errors += 1
        self.max_consecutive_tool_errors = max(
            self.max_consecutive_tool_errors, self.consecutive_tool_errors
        )
      else:
        self.consecutive_tool_errors = 0
      if risk_kind is not None:
        self.wasted_token_events += 1
        self.estimated_wasted_tokens += est_wasted

      if self._active:
        _safe_set_attr(
            tool_span,
            SPANDATA.GEN_AI_TOOL_CALL_RESULT,
            redact_and_clip(output, MAX_OUTPUT_CHARS),
        )
        _safe_set_attr(tool_span, "ple.tool.duration_ms", int(duration_ms))
        _safe_set_attr(tool_span, "ple.tool.output_chars", len(output))
        _safe_set_attr(tool_span, "ple.tool.guarded", guarded)
        if broken:
          _safe_set_error(tool_span, "BrokenToolCall", err_reason)
          _safe_set_attr(tool_span, "ple.tool.is_error", True)
          _safe_set_attr(tool_span, "ple.tool.error_reason", err_reason)
          _safe_set_attr(
              tool_span, "ple.consecutive_tool_errors", self.consecutive_tool_errors
          )
          if self.consecutive_tool_errors >= 2:
            _safe_set_attr(tool_span, "ple.tool.retry_loop", True)
        if risk_kind is not None:
          _safe_set_attr(tool_span, "ple.wasted_token_risk", risk_kind)
          _safe_set_attr(tool_span, "ple.estimated_wasted_tokens", est_wasted)

      _end_span(tool_span)

      # Compact context hint for the subsequent chat turn once parallel calls finish.
      if not self._open_tools_by_id:
        status_note = f"ERROR ({err_reason})" if broken else "OK"
        preview = redact_and_clip(output, 400)
        self._chat_pending_input = (
            f"Tool `{tool_name}` returned {status_note} ({len(output)} chars): {preview}"
        )
        self._open_chat_span()

  def finalize(
      self,
      *,
      answer: str,
      usage: dict[str, int] | None,
      usage_source: str,
      exit_code: int,
      stopped: bool,
      timed_out: bool,
      failed: bool,
      extra_telemetry: dict[str, Any] | None = None,
  ) -> dict[str, Any]:
    """Closes open spans, attaches pass-level usage once, and returns metrics."""
    interrupted = timed_out or stopped or failed or exit_code != 0
    for call_id, (tool_span, _name, _args, _started) in list(self._open_tools_by_id.items()):
      if self._active and interrupted:
        _safe_set_error(
            tool_span,
            "ToolInterrupted",
            "timeout" if timed_out else ("stopped" if stopped else f"exit_{exit_code}"),
        )
      _end_span(tool_span)
      self._open_tools_by_id.pop(call_id, None)
    self._open_tools_by_name.clear()

    if self._chat_span is None:
      # Ensures token accounting attaches even if no system/init or text event arrived.
      self._open_chat_span()

    if timed_out:
      finish_reason = "timeout"
    elif stopped:
      finish_reason = "stopped"
    elif failed or exit_code != 0:
      finish_reason = "error"
    else:
      finish_reason = "stop"

    self._close_chat_span(
        finish_reason=finish_reason,
        response_text=answer,
        usage=usage,
        usage_source=usage_source,
        extra_telemetry=extra_telemetry,
        is_error=bool(timed_out or failed or (exit_code != 0 and not stopped)),
        error_type="AgentTimeout" if timed_out else ("AgentError" if failed else ""),
    )

    return {
        "role": self.role,
        "agent_name": self.agent_name,
        "turns": self._turn_index,
        "tool_calls": self.tool_calls,
        "broken_tool_calls": self.broken_tool_calls,
        "max_consecutive_tool_errors": self.max_consecutive_tool_errors,
        "wasted_token_events": self.wasted_token_events,
        "estimated_wasted_tokens": self.estimated_wasted_tokens,
        "guarded_tool_outputs": self.guarded_tool_outputs,
        "usage_source": usage_source,
        "input_tokens": int(usage["input_tokens"]) if usage else 0,
        "output_tokens": int(usage["output_tokens"]) if usage else 0,
        "cache_read_tokens": int(usage["cache_read_tokens"]) if usage else 0,
        "timed_out": timed_out,
        "exit_code": exit_code,
    }


@contextlib.contextmanager
def trace_agent_pass(
    role: str,
    *,
    model_name: str,
    provider: str,
    conversation_id: str,
    query_text: str,
    max_turns: int,
) -> Iterator[tuple[Any, StreamSpanTracker]]:
  """Wraps one isolated Hermes pass in a `gen_ai.invoke_agent` span."""
  agent_name = f"ple-{role}"
  tracker = StreamSpanTracker(
      role=role,
      model_name=model_name,
      provider=provider,
      conversation_id=conversation_id,
      user_prompt=query_text,
      active=enabled(),
  )
  if not enabled():
    yield _NoopSpan(), tracker
    return
  attrs: dict[str, Any] = {
      "sentry.op": OP.GEN_AI_INVOKE_AGENT,
      "sentry.origin": SPAN_ORIGIN,
      SPANDATA.GEN_AI_OPERATION_NAME: "invoke_agent",
      SPANDATA.GEN_AI_AGENT_NAME: agent_name,
      SPANDATA.GEN_AI_PROVIDER_NAME: provider,
      SPANDATA.GEN_AI_CONVERSATION_ID: conversation_id,
      "ple.role": role,
      "ple.max_turns": int(max_turns),
  }
  with sentry_sdk.start_span(name=f"invoke_agent {agent_name}", attributes=attrs) as span:
    _safe_set_messages(
        span,
        SPANDATA.GEN_AI_REQUEST_MESSAGES,
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": redact_and_clip(query_text, MAX_PROMPT_CHARS),
                    }
                ],
            }
        ],
    )
    yield span, tracker


def attach_agent_summary(
    span: Any,
    *,
    answer: str,
    summary: dict[str, Any],
    timed_out: bool,
    failed: bool,
    exit_code: int,
    stopped: bool,
) -> None:
  """Attaches final output and rolled-up counters onto an `invoke_agent` span."""
  if not enabled() or isinstance(span, _NoopSpan):
    return
  if answer:
    _safe_set_text_payload(span, SPANDATA.GEN_AI_RESPONSE_TEXT, answer)
  for key in (
      "turns",
      "tool_calls",
      "broken_tool_calls",
      "max_consecutive_tool_errors",
      "wasted_token_events",
      "estimated_wasted_tokens",
      "guarded_tool_outputs",
      "usage_source",
      "input_tokens",
      "output_tokens",
      "cache_read_tokens",
  ):
    if key in summary:
      _safe_set_attr(span, f"ple.{key}", summary[key])
  _safe_set_attr(span, "ple.exit_code", exit_code)
  _safe_set_attr(span, "ple.stopped", bool(stopped))
  _safe_set_attr(span, "ple.timed_out", bool(timed_out))
  if timed_out:
    _safe_set_error(span, "AgentTimeout", "per_round_timeout")
  elif failed:
    _safe_set_error(span, "AgentError", f"exit_code_{exit_code}")
