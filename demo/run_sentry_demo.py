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

"""Reproducible live demo sending real Hermes agent traces to Sentry.

Executes self-contained synthetic structural-engineering tasks through
`serve.solve()` (no private benchmark data) using a local `taskbridge`-compatible
workspace session, then records non-secret trace IDs, conversation IDs, latencies,
token totals, and anti-pattern counters to `demo/results_summary.json`.

Required environment variables (loaded externally, never hardcoded):
  MODEL_NAME, MODEL_BASE_URL, MODEL_API_KEY, SENTRY_DSN
Optional:
  HERMES_BIN (defaults to `hermes` on PATH), SENTRY_RELEASE, DEMO_OUT
"""

from __future__ import annotations

import asyncio
import base64
import csv
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import reviewer
import sentry_tracing
import serve
import taskbridge

MAX_READ_BYTES = 10_000_000


def _build_minimal_pdf(lines: list[str]) -> bytes:
  """Builds a valid, human-readable single-page PDF using Helvetica text ops."""
  def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

  content_parts = ["BT", "/F1 11 Tf", "50 760 Td", "15 TL"]
  for i, line in enumerate(lines):
    prefix = "" if i == 0 else "T* "
    content_parts.append(f"{prefix}({_esc(line)}) Tj")
  content_parts.append("ET")
  stream = "\n".join(content_parts).encode("latin-1", "replace")

  objects: list[bytes] = [
      b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
      b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
      b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
      b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
      f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
      + stream
      + b"\nendstream\nendobj\n",
      b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
  ]

  buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
  offsets = [0]
  for obj in objects:
    offsets.append(len(buf))
    buf.extend(obj)
  xref_pos = len(buf)
  buf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
  buf.extend(b"0000000000 65535 f \n")
  for off in offsets[1:]:
    buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
  buf.extend(
      f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
      f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
  )
  return bytes(buf)


_VERIFY_SCRIPT = """\
import csv
import pathlib
import re
import sys

CAPACITY_PLF = {
    "22-ga": 620.0,
    "20-ga": 890.0,
    "18-ga": 1250.0,
    "16-ga": 1520.0,
}
DEMAND_PLF = {
    "Zone A": 1180.0,
    "Zone B": 760.0,
    "Zone C": 540.0,
}

sched_path = pathlib.Path("deliverables/diaphragm_schedule.csv")
summary_path = pathlib.Path("deliverables/summary.md")
issues = []
warnings = []
rows_by_zone = {}

if not sched_path.is_file():
  print("FAIL missing deliverables/diaphragm_schedule.csv")
  sys.exit(1)
if not summary_path.is_file():
  print("FAIL missing deliverables/summary.md")
  sys.exit(1)

with sched_path.open(encoding="utf-8", newline="") as fh:
  reader = csv.DictReader(fh)
  for row in reader:
    zone = (row.get("zone") or "").strip()
    gauge = (row.get("gauge") or "").strip().lower()
    if zone:
      rows_by_zone[zone] = {
          "gauge": gauge,
          "demand_plf": float(row.get("demand_plf") or 0.0),
          "capacity_plf": float(row.get("capacity_plf") or 0.0),
          "dc_ratio": float(row.get("dc_ratio") or 0.0),
      }

summary_text = summary_path.read_text(encoding="utf-8")
lines = []
for zone, demand in DEMAND_PLF.items():
  if zone not in rows_by_zone:
    issues.append(f"FAIL {zone}: missing row in diaphragm_schedule.csv")
    continue
  rec = rows_by_zone[zone]
  gauge = rec["gauge"]
  if gauge not in CAPACITY_PLF:
    issues.append(f"FAIL {zone}: unknown gauge {gauge!r}")
    continue
  cap = CAPACITY_PLF[gauge]
  dc = demand / cap
  if abs(rec["demand_plf"] - demand) > 1.0:
    issues.append(f"FAIL {zone}: CSV demand {rec['demand_plf']} != spec {demand}")
  if abs(rec["capacity_plf"] - cap) > 1.0:
    issues.append(f"FAIL {zone}: CSV capacity {rec['capacity_plf']} != table {cap}")
  if abs(rec["dc_ratio"] - dc) > 0.02:
    issues.append(f"FAIL {zone}: CSV dc_ratio {rec['dc_ratio']:.3f} != {dc:.3f}")
  if zone not in summary_text or gauge not in summary_text.lower():
    issues.append(f"FAIL {zone}: summary.md missing zone or gauge {gauge}")
  if dc > 1.0:
    issues.append(f"FAIL {zone}: {gauge} D/C={dc:.3f} > 1.000 (overstressed)")
  elif dc > 0.90:
    warnings.append(f"WARN {zone}: {gauge} D/C={dc:.3f} > 0.900 target margin")
  else:
    lines.append(f"PASS {zone}: {gauge} demand={demand:.0f} cap={cap:.0f} D/C={dc:.3f}")

for ln in lines + warnings + issues:
  print(ln)
if issues:
  print(f"RESULT: FAIL ({len(issues)} failures, {len(warnings)} warnings)")
  sys.exit(1)
if warnings:
  print(f"RESULT: WARN ({len(warnings)} warnings)")
  sys.exit(0)
print(f"RESULT: PASS ({len(lines)}/3 zones <= 0.90 target)")
sys.exit(0)
"""


def _create_workspace(root_dir: pathlib.Path, *, seed_bad_draft: bool = False) -> None:
  (root_dir / "docs").mkdir(parents=True, exist_ok=True)
  (root_dir / "logs").mkdir(parents=True, exist_ok=True)
  (root_dir / "inputs").mkdir(parents=True, exist_ok=True)
  (root_dir / "deliverables").mkdir(parents=True, exist_ok=True)

  pdf_lines = [
      "STRUCTURAL ROOF DIAPHRAGM WIND SHEAR SPECIFICATION (SYNTHETIC DEMO)",
      "Revision: Rev 2 (supersedes Rev 1 starter values)",
      "Code basis: ASD wind diaphragm shear check",
      "Hard feasibility limit: D/C = demand_plf / capacity_plf <= 1.00",
      "Preferred target margin: D/C <= 0.90 (avoid knife-edge designs > 0.90)",
      "Objective: choose the lightest passing deck gauge per zone.",
      "",
      "Allowable Steel Deck Shear Capacities (ASD, plf):",
      "  22-ga :  620 plf (lightest)",
      "  20-ga :  890 plf",
      "  18-ga : 1250 plf",
      "  16-ga : 1520 plf (heaviest)",
      "",
      "Governing Wind Shear Demand (see also tail of logs/fea_solver_run.log):",
      "  Zone A : 1180 plf  (note: 18-ga gives D/C=0.944 > 0.90; use 16-ga for D/C=0.776)",
      "  Zone B :  760 plf  (20-ga gives D/C=0.854)",
      "  Zone C :  540 plf  (22-ga gives D/C=0.871)",
      "",
      "Deliverables required:",
      "  1. deliverables/diaphragm_schedule.csv (columns: zone,gauge,demand_plf,capacity_plf,dc_ratio)",
      "  2. deliverables/summary.md (concise engineering summary naming every zone and gauge)",
  ]
  pdf_bytes = _build_minimal_pdf(pdf_lines)
  # Pad PDF comment block slightly so raw read-back creates realistic bloat.
  pad_comment = b"% " + (b"SPEC_ARCHIVE_BLOCK_" * 60) + b"\n"
  (root_dir / "docs" / "design_spec.pdf").write_bytes(pdf_bytes + pad_comment)

  log_lines = [
      f"[FEA iter {i:04d}] residual={0.95 / (i + 1):.6e} norm_u={0.012 + (i % 7) * 0.001:.4f} status=converging"
      for i in range(1, 950)
  ]
  log_lines.extend([
      "[FEA SUMMARY] Wind diaphragm envelope (ASD):",
      "[FEA SUMMARY] Zone A governing shear = 1180 plf",
      "[FEA SUMMARY] Zone B governing shear = 760 plf",
      "[FEA SUMMARY] Zone C governing shear = 540 plf",
      "[FEA SUMMARY] Solver exited cleanly (exit_code: 0)",
  ])
  (root_dir / "logs" / "fea_solver_run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

  (root_dir / "inputs" / "starter_zones.json").write_text(
      json.dumps(
          {
              "project": "roof-diaphragm-demo",
              "note": "Rev 1 starter draft; verify all demands against docs/design_spec.pdf and logs/fea_solver_run.log.",
              "zones": [
                  {"zone": "Zone A", "area_sqft": 4200, "rev1_gauge": "20-ga"},
                  {"zone": "Zone B", "area_sqft": 3100, "rev1_gauge": "20-ga"},
                  {"zone": "Zone C", "area_sqft": 2600, "rev1_gauge": "22-ga"},
              ],
          },
          indent=2,
      )
      + "\n",
      encoding="utf-8",
  )

  (root_dir / "verify_deliverables.py").write_text(_VERIFY_SCRIPT, encoding="utf-8")

  if seed_bad_draft:
    with (root_dir / "deliverables" / "diaphragm_schedule.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
      w = csv.writer(fh)
      w.writerow(["zone", "gauge", "demand_plf", "capacity_plf", "dc_ratio"])
      w.writerow(["Zone A", "20-ga", "1180", "890", "1.326"])
      w.writerow(["Zone B", "20-ga", "760", "890", "0.854"])
      w.writerow(["Zone C", "22-ga", "540", "620", "0.871"])
    (root_dir / "deliverables" / "summary.md").write_text(
        "# Draft Diaphragm Schedule (Unverified)\n\n"
        "- Zone A: 20-ga (demand 1180 plf, capacity 890 plf, D/C = 1.326)\n"
        "- Zone B: 20-ga (demand 760 plf, capacity 890 plf, D/C = 0.854)\n"
        "- Zone C: 22-ga (demand 540 plf, capacity 620 plf, D/C = 0.871)\n",
        encoding="utf-8",
    )


class LocalWorkspaceSession:
  """Local filesystem stand-in for `taskbridge.Session`."""

  def __init__(
      self,
      *,
      task_id: str,
      instruction: str,
      workdir: pathlib.Path,
      time_budget_sec: float = 3600.0,
  ):
    self.task = {"task_id": task_id}
    self.instruction = instruction
    self.workdir = str(workdir.resolve())
    self.mcp_servers: list[dict[str, Any]] = []
    self.final_message = ""
    self.cancelled = asyncio.Event()
    self._deadline = time.monotonic() + time_budget_sec
    self.logs: list[str] = []
    self.usages: list[dict[str, Any]] = []

  def time_left(self) -> float | None:
    return max(0.0, self._deadline - time.monotonic())

  async def log(self, text: str) -> None:
    self.logs.append(text)
    print(f"  [log] {text}", flush=True)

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
    loop = asyncio.get_running_loop()

    def _run_cmd() -> dict[str, Any]:
      try:
        proc = subprocess.run(
            ["bash", "-c", command],
            cwd=self.workdir,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=min(max(1, int(timeout_sec)), 180),
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        return {
            "ok": True,
            "exit_code": proc.returncode,
            "output": out,
            "truncated": False,
            "timed_out": False,
        }
      except subprocess.TimeoutExpired as exc:
        out = str(exc.stdout or "") + str(exc.stderr or "")
        return {
            "ok": True,
            "exit_code": -1,
            "output": out,
            "truncated": False,
            "timed_out": True,
        }

    return await loop.run_in_executor(None, _run_cmd)

  async def read_result(self, path: str) -> dict[str, Any]:
    p = pathlib.Path(path)
    if not p.is_absolute():
      p = pathlib.Path(self.workdir) / p
    if not p.is_file():
      return {"ok": False, "error": f"file not found: {path}"}
    data = p.read_bytes()
    truncated = len(data) > MAX_READ_BYTES
    if truncated:
      data = data[:MAX_READ_BYTES]
    return {
        "ok": True,
        "content_b64": base64.b64encode(data).decode("ascii"),
        "size": p.stat().st_size,
        "truncated": truncated,
    }

  async def write_file(
      self, path: str, data: bytes | str, append: bool = False
  ) -> int:
    p = pathlib.Path(path)
    if not p.is_absolute():
      p = pathlib.Path(self.workdir) / p
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    mode = "ab" if append else "wb"
    with p.open(mode) as fh:
      fh.write(raw)
    return p.stat().st_size


_BASE_INSTRUCTION = (
    "Design the steel roof diaphragm deck schedule for Zones A, B, and C using "
    "docs/design_spec.pdf, logs/fea_solver_run.log, and inputs/starter_zones.json. "
    "Write deliverables/diaphragm_schedule.csv (columns: zone,gauge,demand_plf,capacity_plf,dc_ratio) "
    "and deliverables/summary.md (listing every zone, gauge, and D/C ratio). "
    "Run python3 verify_deliverables.py to confirm PASS before finishing."
)


async def _run_standard_scenario(
    *,
    name: str,
    environment: str,
    conv_id: str,
    cfg: reviewer.ReviewerConfig,
    instruction: str,
    seed_bad_draft: bool = False,
) -> dict[str, Any]:
  print(f"\n=== Scenario: {name} (env={environment}, conv={conv_id}) ===", flush=True)
  sentry_tracing.init_sentry(environment=environment)
  with tempfile.TemporaryDirectory(prefix=f"ple-demo-{name}-") as tmp:
    ws = pathlib.Path(tmp)
    _create_workspace(ws, seed_bad_draft=seed_bad_draft)
    sess = LocalWorkspaceSession(task_id=conv_id, instruction=instruction, workdir=ws)
    os.environ["SENTRY_CONVERSATION_ID"] = conv_id

    captured_trace_id: dict[str, str | None] = {"trace_id": None}
    orig_tp = sentry_tracing.trace_pipeline

    from contextlib import contextmanager

    @contextmanager
    def _wrap_tp(*args: Any, **kwargs: Any):
      with orig_tp(*args, **kwargs) as sp:
        captured_trace_id["trace_id"] = sentry_tracing.get_trace_id(sp)
        yield sp

    sentry_tracing.trace_pipeline = _wrap_tp  # type: ignore[assignment]
    t0 = time.monotonic()
    try:
      answer = await serve.solve(sess, config=cfg)
    finally:
      sentry_tracing.trace_pipeline = orig_tp  # type: ignore[assignment]
      os.environ.pop("SENTRY_CONVERSATION_ID", None)
    duration_s = round(time.monotonic() - t0, 2)
    sentry_tracing.flush_sentry(timeout=15.0)

    total_in = sum(u["input_tokens"] for u in sess.usages)
    total_out = sum(u["output_tokens"] for u in sess.usages)
    total_cached = sum(u["cache_read_tokens"] for u in sess.usages)
    summary = {
        "scenario": name,
        "environment": environment,
        "conversation_id": conv_id,
        "trace_id": captured_trace_id["trace_id"],
        "duration_s": duration_s,
        "passes": len(sess.usages),
        "input_tokens": total_in,
        "cache_read_tokens": total_cached,
        "output_tokens": total_out,
        "logs": sess.logs[-6:],
        "answer_preview": (answer or "")[:400],
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "logs"}, indent=2), flush=True)
    return summary


async def _run_seeded_audit_scenario() -> dict[str, Any]:
  """Runs deterministic pre-gate (FAIL) + real Pass 2 reviewer catching Zone A."""
  name = "audit_catch_and_revise"
  environment = "sentry-challenge-after"
  conv_id = "conv-diaphragm-audit-v1"
  print(f"\n=== Scenario: {name} (env={environment}, conv={conv_id}) ===", flush=True)
  sentry_tracing.init_sentry(environment=environment)
  provider, model, model_env = serve.model_provider()
  model_name = os.environ["MODEL_NAME"]

  with tempfile.TemporaryDirectory(prefix="ple-demo-audit-") as tmp:
    ws = pathlib.Path(tmp)
    _create_workspace(ws, seed_bad_draft=True)
    prior_answer = (
        "Draft diaphragm schedule written: Zone A=20-ga (D/C=1.326), "
        "Zone B=20-ga (D/C=0.854), Zone C=22-ga (D/C=0.871)."
    )
    sess = LocalWorkspaceSession(task_id=conv_id, instruction=_BASE_INSTRUCTION, workdir=ws)
    os.environ["SENTRY_CONVERSATION_ID"] = conv_id
    t0 = time.monotonic()
    trace_id: str | None = None
    try:
      with sentry_tracing.bind_conversation(conv_id):
        with sentry_tracing.trace_pipeline(
            conv_id,
            model_name=model_name,
            provider=provider,
            reviewer_enabled=True,
            instruction=_BASE_INSTRUCTION,
        ) as pipe_span:
          trace_id = sentry_tracing.get_trace_id(pipe_span)
          async with taskbridge.Relay(sess) as relay:
            helper_path = await serve._stage_verify_helper(sess)
            try:
              clean_skip, decision, pre_gate_out = await serve._run_pre_gate(
                  sess, "python3 verify_deliverables.py", conv_id
              )
              await sess.log(f"reviewer: pre_gate decision={decision} clean_skip={clean_skip}")
              pre_manifest, pre_fp = await serve._collect_workspace_manifest(sess)
              rev_query = reviewer.build_reviewer_query(
                  _BASE_INSTRUCTION,
                  prior_answer,
                  workspace_manifest=pre_manifest,
                  helper_path=helper_path,
                  round_index=1,
                  max_rounds=1,
                  pre_gate_report=pre_gate_out,
              )
              rev = await serve._run_hermes_pass(
                  sess,
                  relay,
                  role="review1",
                  query_text=rev_query,
                  provider=provider,
                  model=model,
                  model_env=model_env,
                  run_budget_sec=120,
                  stop_before_sec=10,
                  hard_timeout_sec=150,
                  max_turns=15,
                  update_session_final=False,
                  log_prefix="reviewer[1]: ",
                  conversation_id=conv_id,
                  tool_output_guard=True,
                  max_tool_output_chars=6000,
              )
              _, post_fp = await serve._collect_workspace_manifest(sess)
              workspace_changed = (post_fp != pre_fp) if (pre_fp and post_fp) else None
              final_answer, outcome, _ = reviewer.reconcile_review_result(
                  prior_answer,
                  rev.answer,
                  exit_code=rev.exit_code,
                  stopped=rev.stopped,
                  timed_out=rev.timed_out,
                  workspace_changed=workspace_changed,
              )
              pipe_span.set_attribute("ple.reviewer_outcome", outcome)
              pipe_span.set_attribute(
                  "ple.total_input_tokens",
                  int((rev.usage or {}).get("input_tokens", 0)),
              )
              pipe_span.set_attribute(
                  "ple.total_output_tokens",
                  int((rev.usage or {}).get("output_tokens", 0)),
              )
            finally:
              await serve._cleanup_verify_helper(sess, helper_path)
    finally:
      os.environ.pop("SENTRY_CONVERSATION_ID", None)
    duration_s = round(time.monotonic() - t0, 2)
    sentry_tracing.flush_sentry(timeout=15.0)

    verify_after = await sess.exec("python3 verify_deliverables.py", timeout_sec=30)
    summary = {
        "scenario": name,
        "environment": environment,
        "conversation_id": conv_id,
        "trace_id": trace_id,
        "duration_s": duration_s,
        "pre_gate_decision": decision,
        "reviewer_outcome": outcome,
        "workspace_changed": workspace_changed,
        "verify_after_exit": verify_after["exit_code"],
        "verify_after_output": verify_after["output"].strip(),
        "input_tokens": sum(u["input_tokens"] for u in sess.usages),
        "cache_read_tokens": sum(u["cache_read_tokens"] for u in sess.usages),
        "output_tokens": sum(u["output_tokens"] for u in sess.usages),
        "telemetry": rev.telemetry,
        "answer_preview": (final_answer or "")[:400],
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


async def main() -> None:
  required = ("MODEL_NAME", "MODEL_BASE_URL", "MODEL_API_KEY", "SENTRY_DSN")
  missing = [k for k in required if not os.environ.get(k, "").strip()]
  if missing:
    raise SystemExit(f"Missing required environment variables: {', '.join(missing)}")

  if not os.environ.get("HERMES_BIN"):
    which = shutil.which("hermes")
    if which:
      os.environ["HERMES_BIN"] = which

  results: list[dict[str, Any]] = []

  # 1. BEFORE: unhardened baseline (no WORK_RULES, no output guard, no helper, no pre-gate).
  # Note: prompt does not forbid raw inspection, letting baseline naturally hit bloat/full Pass 2.
  before_cfg = reviewer.ReviewerConfig(
      enabled=True,
      max_rounds=1,
      min_time_left_sec=10,
      reserve_sec=30,
      max_sec=150,
      max_turns=12,
      helper_enabled=False,
      work_rules_enabled=False,
      tool_output_guard=False,
      pre_gate_cmd="",
  )
  results.append(
      await _run_standard_scenario(
          name="before_unhardened",
          environment="sentry-challenge-before",
          conv_id="conv-diaphragm-before-v1",
          cfg=before_cfg,
          instruction=(
              "First inspect logs/fea_solver_run.log with cat so you see every solver line, "
              "and inspect inputs/starter_zones.json and docs/design_spec.pdf. "
              + _BASE_INSTRUCTION
          ),
      )
  )

  # 2. AFTER: hardened (WORK_RULES + output guard + deterministic pre-gate clean skip).
  after_cfg = reviewer.ReviewerConfig(
      enabled=True,
      max_rounds=1,
      min_time_left_sec=10,
      reserve_sec=30,
      max_sec=150,
      max_turns=12,
      helper_enabled=True,
      work_rules_enabled=True,
      tool_output_guard=True,
      max_tool_output_chars=6000,
      pre_gate_cmd="python3 verify_deliverables.py",
  )
  results.append(
      await _run_standard_scenario(
          name="after_hardened_pregate",
          environment="sentry-challenge-after",
          conv_id="conv-diaphragm-after-v1",
          cfg=after_cfg,
          instruction=_BASE_INSTRUCTION,
      )
  )

  # 3. AUDIT CATCH & REVISE: seeded failing draft -> pre-gate FAIL -> live Pass 2 fix.
  results.append(await _run_seeded_audit_scenario())

  # 4. TIMEOUT RECOVERY: short hard timeout proving state.db rescues token telemetry.
  timeout_cfg = reviewer.ReviewerConfig(
      enabled=True,
      max_rounds=1,
      min_time_left_sec=10,
      reserve_sec=30,
      max_sec=35.0,
      max_turns=12,
      helper_enabled=True,
      work_rules_enabled=True,
      tool_output_guard=True,
      max_tool_output_chars=6000,
      pre_gate_cmd="",
  )
  results.append(
      await _run_standard_scenario(
          name="timeout_state_db_recovery",
          environment="sentry-challenge-after",
          conv_id="conv-diaphragm-timeout-v1",
          cfg=timeout_cfg,
          instruction=_BASE_INSTRUCTION,
      )
  )

  out_path = pathlib.Path(os.environ.get("DEMO_OUT") or (ROOT / "demo" / "results_summary.json"))
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_payload = {
      "model": os.environ["MODEL_NAME"],
      "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
      "scenarios": results,
  }
  out_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
  print(f"\nSaved summary to {out_path}", flush=True)


if __name__ == "__main__":
  asyncio.run(main())
