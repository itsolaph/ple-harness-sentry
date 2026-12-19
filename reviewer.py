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

"""Clean-context independent reviewer pass and configuration for the harness.

Implements:
- Generic Pass-1 working rules (`WORK_RULES`) and Pass-2 independent audit &
  reconciliation prompt (`REVIEWER_PROMPT`).
- Environment + CLI configuration (`ReviewerConfig`) so the reviewer pass can
  be toggled or tuned for A/B experiments without code edits.
- Time-budget partitioning between the primary solver and reviewer rounds.
- Verdict parsing and fail-safe answer reconciliation (pass-through on clean
  verification, catch-and-correct on revisions, graceful fallback on errors).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
import re
import shlex
from typing import Mapping

import taskbridge

DEFAULT_REVIEWER_ENABLED = True
DEFAULT_REVIEWER_MAX_ROUNDS = 1
# Above kit check's smoke (600 s) and MCP (420 s) budgets so health checks stay
# fast and single-pass, while real 6-hour tasks always trigger independent review.
DEFAULT_REVIEWER_MIN_TIME_LEFT_SEC = 900.0
DEFAULT_REVIEWER_RESERVE_SEC = 2400.0
DEFAULT_REVIEWER_MAX_SEC = 3600.0
DEFAULT_REVIEWER_MAX_TURNS = 120
DEFAULT_COMPRESSION_THRESHOLD = 0.85
DEFAULT_MAX_TOOL_OUTPUT_CHARS = 8000

_PREGATE_ISSUE_RE = re.compile(r"\b(?:FAIL|WARN|ERROR|Traceback)\b", re.IGNORECASE)

MAX_PRIOR_ANSWER_CHARS = 30_000
MAX_MANIFEST_CHARS = 8_000
HELPER_CONTAINER_PATH = "/tmp/ple_verify_helper.py"

# Generic working rules prepended to every task statement (Pass 1).
WORK_RULES = """\
How to work on this task:
1. Extract all non-superseded source documents efficiently: NEVER call `read_file`
   one-by-one on binary files (`.pdf`, `.docx`, `.xlsx`, `.dxf`, `.zip`, `.ply`,
   `.png`). Instead, run 1-2 short Python extraction scripts (`pymupdf`/`pypdf`,
   `python-docx`, `openpyxl`, `ezdxf`, `csv`) to dump compact text/tables into
   `/tmp` and confirm every non-superseded file in the workspace was inspected
   (noting which documents supersede or amend others).
2. Before designing anything, extract every requirement, hard limit, code
   clause, unit, and deliverable path/format named in the task into a checklist
   file in `/tmp` (do not leave scratch files in the workspace deliverable
   directory), one line each, citing its source in the task or input files.
3. Before you deliver, write and run modular check scripts in `/tmp` that open
   the actual generated deliverable files and independently recompute every
   governing demand/load against capacity/resistance (`D/C <= 1.0`), safety
   factor, code/reduction factor, unit conversion, conservation balance, and
   packaging requirement against every checklist line. Every check script MUST
   exit with code `0` and zero unhandled tracebacks. Avoid knife-edge designs
   (`D/C > 0.95` or `< 5%` margin) on hard feasibility limits when a modest
   adjustment gives safer margin against discretization or rounding differences.
4. You have a generous time budget. If time remains after the checks pass,
   spend it checking governing load cases, boundary conditions, margins, and
   cross-file consistency rather than stopping early.
5. Keep context compact: split code into small modular files (< 300 lines each)
   so targeted patches never trigger large full-file read-backs, avoid echoing
   entire files to stdout, and print compact pass/fail summary tables (all
   failures/warnings plus counts, not hundreds of passing rows).

The task follows.
"""

# Generic clean-context independent engineering reviewer prompt (Pass 2+).
REVIEWER_PROMPT = """\
You are an independent senior engineering reviewer performing a clean-room
verification pass on a completed solution. You have a fresh session with no
prior history.

Rules for this independent audit:
1. Do NOT trust the previous engineer's summary, assumptions, or calculation
   scripts, and do NOT simply re-run their check script.
2. Inspect source documents efficiently and completely:
   - NEVER call `read_file` one-by-one on binary files (`.pdf`, `.docx`,
     `.xlsx`, `.dxf`, `.zip`, `.ply`, `.png`). Run 1-2 short Python extraction
     scripts to inspect ALL non-superseded documents in the workspace manifest.
   - Confirm full source-file coverage: account for every non-superseded file in
     the manifest (noting which revisions supersede or modify earlier ones), and
     extract every hard constraint, governing load/demand case, capacity limit,
     code/safety/reduction factor, unit conversion, tolerance, objective metric,
     and required deliverable path/format.
3. Keep the workspace directory strictly read-only during the initial audit.
   Write concise, modular verification scripts (< 300 lines per file) under
   `/tmp/independent_audit*.py` that:
   - Open and parse the ACTUAL delivered files (spreadsheets, CSV/JSON/YAML,
     CAD/DXF, reports/PDFs, archives/zips) rather than trusting intermediate
     scripts or prose summaries.
   - Independently recompute every capacity vs. demand (load) check
     (`demand / capacity <= 1.0`, `capacity / demand >= required SF`),
     governing load combination/direction, equilibrium/conservation balance,
     unit conversion, and geometric/dimensional limit using exact Python
     arithmetic (never mental math).
   - Perform an **adversarial assumption & sensitivity audit**: list the 5-10
     highest-risk engineering assumptions (units, sign conventions, load or
     combination factors, geometry/boundary conditions, discretization or mesh
     refinement sensitivity, catalog/code lookups, and superseded vs. current
     revisions). For any hard constraint with `D/C >= 0.95` or `< 5%` margin
     (`WARN`), test whether a conservative alternative interpretation pushes it
     over the limit (`> 1.0`); if a small sensitivity threatens feasibility and
     can be remedied with modest objective impact, treat it as a finding to fix.
   - Verify EVERY item, member, zone, component, and load case — remember that a
     single infeasible item or violated hard constraint can zero the overall
     feasibility/optimality score.
   - Verify cross-artifact consistency across ALL deliverables (tables, PDFs,
     drawings, reports, archives) and confirm no stray scratch files remain.
   - **Zero-crashed-check rule**: if any check script raises an exception, exits
     non-zero, or reports a cross-artifact/table mismatch, you MUST fix the
     script or underlying deliverable and re-run until 100% of planned checks
     complete cleanly with exit code `0`. Never ignore a crashed check.
   {helper_note}
4. Decide and act based ONLY on the measured audit results:
   - IF EVERY CHECK PASSES (zero hard-constraint violations, zero unresolved
     knife-edge sensitivity risks, zero calculation/unit/factor discrepancies,
     zero crashed checks, and full cross-artifact consistency):
     Do NOT modify any deliverable files in the workspace. Delete your
     temporary `/tmp/independent_audit*` files and reply with ONLY:
     REVIEW_VERDICT: PASS
   - IF ANY CHECK FAILS (any capacity < demand, violated hard constraint,
     unresolved sensitivity risk, wrong factor/unit/load case, missing
     requirement, or mismatch across deliverables):
     a. Diagnose the root cause from the primary source documents.
     b. Fix the underlying design, parameters, and calculations so every hard
        constraint passes with safe margin while preserving or improving the
        design objective.
     c. Regenerate ALL affected deliverables cleanly (tables, spreadsheets,
        drawings, reports, archives) and verify no stale files remain.
     d. Re-run `/tmp/independent_audit*.py` from scratch against the newly
        regenerated final deliverables until 100% of checks complete with exit
        code `0` and 0 failures.
     e. Delete your temporary `/tmp/independent_audit*` files (leave zero
        scratch files in the workspace).
     f. Reply with `REVIEW_VERDICT: REVISED` on the very first line, followed
        by a blank line and a complete, self-contained final summary of all
        deliverables, their exact paths, what issues were caught and corrected,
        and the verified key numbers.
   - IF A CONSTRAINT TRULY CANNOT BE MET within the remaining budget:
     Fix everything possible, keep the workspace in a clean consistent state,
     delete `/tmp/independent_audit*`, and reply with
     `REVIEW_VERDICT: ISSUES_REMAINING` on the first line followed by the
     complete updated summary stating exactly which constraint(s) remain and
     why.
5. Keep tool outputs concise: print only compact pass/fail/warn summary tables
   and failing/warning rows (never dump hundreds of passing rows or full files),
   and keep scripts modular so edits stay small.
"""

# Read-only Python walker to list regular files under workdir, /filesystem, and
# /app (up to depth 4, deduplicated by realpath, excluding common VCS/cache
# dirs, capped at 200 entries). Fails closed if the interpreter errors.
_MANIFEST_PY = """
import os, sys
skip = {'.git', '__pycache__', '.venv', 'node_modules'}
seen, roots, rows = set(), [], []
for r in ('.', '/filesystem', '/app'):
  if not os.path.isdir(r):
    continue
  rp = os.path.realpath(r)
  if rp in seen:
    continue
  seen.add(rp)
  roots.append((r, rp))
for label, root in roots:
  base_depth = root.rstrip('/').count('/')
  for cur, dirs, files in os.walk(root):
    depth = cur.rstrip('/').count('/') - base_depth
    dirs[:] = sorted(d for d in dirs if d not in skip) if depth < 4 else []
    for fn in sorted(files):
      p = os.path.join(cur, fn)
      try:
        st = os.lstat(p)
      except OSError:
        continue
      if not os.path.isfile(p) or os.path.islink(p):
        continue
      rel = os.path.relpath(p, root)
      disp = './' + rel if label == '.' else os.path.join(label, rel)
      rows.append(f'{st.st_size}\\t{st.st_mtime:.3f}\\t{disp}')
rows.sort()
sys.stdout.write('\\n'.join(rows[:200]))
""".strip()

MANIFEST_COMMAND = f"python3 -c {shlex.quote(_MANIFEST_PY)}"

_VERDICT_RE = re.compile(
    r"^\s*(?:[#>*_`\-\s]*)"
    r"REVIEW_VERDICT[*_`]*\s*:\s*[*_`]*\s*(PASS|REVISED|ISSUES_REMAINING|FAIL)\b[^\n]*$",
    re.IGNORECASE | re.MULTILINE,
)


def _parse_bool(raw: str | None, default: bool) -> bool:
  if raw is None or not raw.strip():
    return default
  val = raw.strip().lower()
  if val in ("1", "true", "yes", "on"):
    return True
  if val in ("0", "false", "no", "off"):
    return False
  return default


def _parse_int(raw: str | None, default: int, minimum: int = 0) -> int:
  if raw is None or not raw.strip():
    return default
  try:
    parsed = int(raw.strip())
  except ValueError:
    return default
  return max(minimum, parsed)


def _parse_float(
    raw: str | None,
    default: float,
    minimum: float = 0.0,
    maximum: float | None = None,
) -> float:
  if raw is None or not raw.strip():
    return default
  try:
    parsed = float(raw.strip())
  except ValueError:
    return default
  if parsed != parsed:  # NaN
    return default
  parsed = max(minimum, parsed)
  if maximum is not None:
    parsed = min(maximum, parsed)
  return parsed


@dataclasses.dataclass(frozen=True)
class ReviewerConfig:
  """Runtime configuration for Pass 1 work rules and Pass 2+ reviewer rounds."""

  enabled: bool = DEFAULT_REVIEWER_ENABLED
  max_rounds: int = DEFAULT_REVIEWER_MAX_ROUNDS
  min_time_left_sec: float = DEFAULT_REVIEWER_MIN_TIME_LEFT_SEC
  reserve_sec: float = DEFAULT_REVIEWER_RESERVE_SEC
  max_sec: float = DEFAULT_REVIEWER_MAX_SEC
  max_turns: int = DEFAULT_REVIEWER_MAX_TURNS
  workspace_snapshot: bool = True
  helper_enabled: bool = True
  work_rules_enabled: bool = True
  compression_threshold: float = DEFAULT_COMPRESSION_THRESHOLD
  tool_output_guard: bool = False
  max_tool_output_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS
  pre_gate_cmd: str = ""
  tool_loop_guardrails: bool = True

  @property
  def active(self) -> bool:
    """Whether at least one reviewer round is enabled."""
    return self.enabled and self.max_rounds > 0

  @classmethod
  def from_env(
      cls, environ: Mapping[str, str] | None = None
  ) -> ReviewerConfig:
    """Loads configuration from environment variables with safe defaults."""
    env = os.environ if environ is None else environ
    return cls(
        enabled=_parse_bool(env.get("REVIEWER_ENABLED"), DEFAULT_REVIEWER_ENABLED),
        max_rounds=_parse_int(
            env.get("REVIEWER_MAX_ROUNDS"), DEFAULT_REVIEWER_MAX_ROUNDS, minimum=0
        ),
        min_time_left_sec=_parse_float(
            env.get("REVIEWER_MIN_TIME_LEFT_SEC"),
            DEFAULT_REVIEWER_MIN_TIME_LEFT_SEC,
            minimum=0.0,
        ),
        reserve_sec=_parse_float(
            env.get("REVIEWER_RESERVE_SEC"),
            DEFAULT_REVIEWER_RESERVE_SEC,
            minimum=0.0,
        ),
        max_sec=_parse_float(
            env.get("REVIEWER_MAX_SEC"), DEFAULT_REVIEWER_MAX_SEC, minimum=0.0
        ),
        max_turns=_parse_int(
            env.get("REVIEWER_MAX_TURNS"), DEFAULT_REVIEWER_MAX_TURNS, minimum=1
        ),
        workspace_snapshot=_parse_bool(
            env.get("REVIEWER_WORKSPACE_SNAPSHOT"), True
        ),
        helper_enabled=_parse_bool(env.get("REVIEWER_HELPER_ENABLED"), True),
        work_rules_enabled=_parse_bool(env.get("WORK_RULES_ENABLED"), True),
        compression_threshold=_parse_float(
            env.get("COMPRESSION_THRESHOLD"),
            DEFAULT_COMPRESSION_THRESHOLD,
            minimum=0.3,
            maximum=0.98,
        ),
        tool_output_guard=_parse_bool(env.get("PLE_TOOL_OUTPUT_GUARD"), False),
        max_tool_output_chars=_parse_int(
            env.get("PLE_MAX_TOOL_OUTPUT_CHARS"),
            DEFAULT_MAX_TOOL_OUTPUT_CHARS,
            minimum=1000,
        ),
        pre_gate_cmd=(env.get("REVIEWER_PREGATE_CMD") or "").strip(),
        tool_loop_guardrails=_parse_bool(env.get("TOOL_LOOP_GUARDRAILS"), True),
    )


def parse_cli_args(
    argv: list[str] | None = None,
    base: ReviewerConfig | None = None,
) -> tuple[ReviewerConfig, int | None]:
  """Parses optional CLI flags for `serve.py`, overriding environment defaults.

  Args:
    argv: Command-line arguments (excluding program name).
    base: Base `ReviewerConfig` (defaults to `ReviewerConfig.from_env()`).

  Returns:
    A `(config, port)` tuple where `port` is `None` unless `--port` was given.
  """
  cfg = base if base is not None else ReviewerConfig.from_env()
  parser = argparse.ArgumentParser(
      prog="serve.py",
      description="Hermes PLE harness server with clean-context reviewer pass.",
  )
  parser.add_argument("--port", type=int, default=None, help="WebSocket port.")
  group = parser.add_mutually_exclusive_group()
  group.add_argument(
      "--reviewer",
      dest="reviewer",
      action="store_true",
      default=None,
      help="Enable the independent reviewer pass.",
  )
  group.add_argument(
      "--no-reviewer",
      dest="reviewer",
      action="store_false",
      help="Disable the independent reviewer pass (single-pass baseline).",
  )
  parser.add_argument(
      "--reviewer-rounds",
      type=int,
      default=None,
      help="Maximum independent reviewer rounds (0 disables).",
  )
  parser.add_argument(
      "--reviewer-min-time-left",
      type=float,
      default=None,
      help="Minimum seconds left required to start a reviewer round.",
  )
  parser.add_argument(
      "--reviewer-reserve-sec",
      type=float,
      default=None,
      help="Seconds held back from Pass 1 for reviewer execution.",
  )
  parser.add_argument(
      "--reviewer-max-sec",
      type=float,
      default=None,
      help="Hard wall-clock cap per reviewer round in seconds (0 = uncapped).",
  )
  parser.add_argument(
      "--reviewer-max-turns",
      type=int,
      default=None,
      help="Maximum Hermes turns per reviewer round.",
  )
  parser.add_argument(
      "--no-work-rules",
      action="store_true",
      default=False,
      help="Disable prepending WORK_RULES to Pass 1.",
  )
  parser.add_argument(
      "--no-reviewer-helper",
      action="store_true",
      default=False,
      help="Do not stage the deterministic verification helper in /tmp.",
  )
  parser.add_argument(
      "--tool-output-guard",
      action="store_true",
      default=None,
      help="Truncate oversized/binary tool outputs before returning to Hermes.",
  )
  parser.add_argument(
      "--max-tool-output-chars",
      type=int,
      default=None,
      help="Maximum inline tool output characters when output guard is enabled.",
  )
  parser.add_argument(
      "--pre-gate-cmd",
      type=str,
      default=None,
      help="Deterministic shell command run before Pass 2 review.",
  )
  ns = parser.parse_args([] if argv is None else argv)

  updates: dict[str, object] = {}
  if ns.reviewer is not None:
    updates["enabled"] = ns.reviewer
  if ns.reviewer_rounds is not None:
    updates["max_rounds"] = max(0, ns.reviewer_rounds)
  if ns.reviewer_min_time_left is not None:
    updates["min_time_left_sec"] = max(0.0, ns.reviewer_min_time_left)
  if ns.reviewer_reserve_sec is not None:
    updates["reserve_sec"] = max(0.0, ns.reviewer_reserve_sec)
  if ns.reviewer_max_sec is not None:
    updates["max_sec"] = max(0.0, ns.reviewer_max_sec)
  if ns.reviewer_max_turns is not None:
    updates["max_turns"] = max(1, ns.reviewer_max_turns)
  if ns.no_work_rules:
    updates["work_rules_enabled"] = False
  if ns.no_reviewer_helper:
    updates["helper_enabled"] = False
  if ns.tool_output_guard is not None:
    updates["tool_output_guard"] = True
  if ns.max_tool_output_chars is not None:
    updates["max_tool_output_chars"] = max(1000, ns.max_tool_output_chars)
  if ns.pre_gate_cmd is not None:
    updates["pre_gate_cmd"] = ns.pre_gate_cmd.strip()

  return dataclasses.replace(cfg, **updates), ns.port


def clip_text(text: str, max_chars: int) -> str:
  """Clips `text` in the middle if it exceeds `max_chars`."""
  if max_chars <= 0 or len(text) <= max_chars:
    return text
  if max_chars == 1:
    return text[:1]
  half = max_chars // 2
  omitted = len(text) - max_chars
  return f"{text[:half]}\n\n[... {omitted} characters omitted ...]\n\n{text[-half:]}"


def build_primary_query(instruction: str, cfg: ReviewerConfig) -> str:
  """Constructs the Pass 1 query text."""
  if not cfg.work_rules_enabled:
    return instruction
  return f"{WORK_RULES}\n\n{instruction}"


def evaluate_pre_gate_output(exit_code: int, output: str) -> tuple[bool, str]:
  """Evaluates deterministic pre-gate command output fail-closed.

  Returns `(True, "clean_skip")` only when the command exited `0`, produced
  non-empty output, and contains zero `FAIL`, `WARN`, `ERROR`, or `Traceback`
  markers.
  """
  text = (output or "").strip()
  if exit_code != 0 or not text:
    return False, "needs_review"
  if _PREGATE_ISSUE_RE.search(text):
    return False, "needs_review"
  return True, "clean_skip"


def build_reviewer_query(
    instruction: str,
    prior_answer: str,
    *,
    workspace_manifest: str = "",
    helper_path: str | None = None,
    round_index: int = 1,
    max_rounds: int = 1,
    pre_gate_report: str = "",
) -> str:
  """Constructs the clean-context reviewer query for Pass 2+.

  Args:
    instruction: Original verbatim task instruction.
    prior_answer: Final summary from the previous pass.
    workspace_manifest: Optional read-only listing of workspace files.
    helper_path: Path to staged `engineering_check.py` helper if available.
    round_index: 1-based review round index.
    max_rounds: Total configured review rounds.

  Returns:
    Formatted prompt string for the fresh reviewer session.
  """
  if helper_path:
    helper_note = (
        f"A zero-dependency helper is staged at `{helper_path}` — do NOT"
        " `read_file` it into context; import it directly via"
        " `sys.path.insert(0, '/tmp'); import ple_verify_helper as ec`. API:"
        " `s = ec.CheckSuite('Title')`;"
        " `s.check_capacity(name, demand, capacity, unit='', max_ratio=1.0, source='')`"
        " (WARNs at >=0.95*max_ratio);"
        " `s.check_safety_factor(name, demand, capacity, min_sf=1.0, unit='', source='')`;"
        " `s.check_limit(name, actual, limit, op='<=', unit='', source='')`;"
        " `s.check_range(name, actual, low, high, unit='', source='')`;"
        " `s.check_consistent(name, {artifact: val}, rel_tol=1e-3, unit='', source='')`;"
        " `s.check_bool(name, passed, detail='', source='')`;"
        " `ec.convert(val, from_u, to_u)`; `print(s.summary_table())`;"
        " `sys.exit(s.exit_code())`."
    )
  else:
    helper_note = (
        "Use exact Python arithmetic (`math`, `decimal`, or scientific packages"
        " installed in the container) and print a compact pass/fail table."
    )
  prompt = REVIEWER_PROMPT.format(helper_note=helper_note)
  sections = [
      prompt.strip(),
      f"## Review Round\nRound {round_index} of {max_rounds}.",
      f"## Original Task Statement\n{instruction.strip()}",
  ]
  if workspace_manifest.strip():
    sections.append(
        "## Current Workspace Files (size_bytes\\tmtime\\tpath)\n"
        "```text\n"
        f"{clip_text(workspace_manifest.strip(), MAX_MANIFEST_CHARS)}\n"
        "```"
    )
  if pre_gate_report.strip():
    sections.append(
        "## Deterministic Pre-Gate Findings (FIX ALL FAIL/WARN ITEMS)\n"
        "```text\n"
        f"{clip_text(pre_gate_report.strip(), MAX_MANIFEST_CHARS)}\n"
        "```"
    )
  clipped_prior = clip_text(
      prior_answer.strip() or "(No summary text was emitted by the prior pass.)",
      MAX_PRIOR_ANSWER_CHARS,
  )
  sections.append(
      "## Prior Engineer's Summary (UNVERIFIED — audit against source files and"
      f" actual deliverables)\n{clipped_prior}"
  )
  return "\n\n".join(sections) + "\n"


def should_run_reviewer(
    time_left: float | None,
    cfg: ReviewerConfig,
    *,
    cancelled: bool = False,
    pass1_has_signal: bool = True,
) -> tuple[bool, str]:
  """Decides whether a reviewer round should run.

  Args:
    time_left: Remaining task time in seconds, or `None` if untimed.
    cfg: Active `ReviewerConfig`.
    cancelled: Whether the task session has been cancelled.
    pass1_has_signal: Whether Pass 1 succeeded or produced model output/tokens
      (prevents masking a total startup crash).

  Returns:
    `(should_run, reason)` tuple.
  """
  if not cfg.active:
    return False, "disabled"
  if cancelled:
    return False, "session_cancelled"
  if not pass1_has_signal:
    return False, "pass1_no_output"
  if time_left is not None and time_left < cfg.min_time_left_sec:
    return (
        False,
        f"insufficient_time_left ({time_left:.0f}s < {cfg.min_time_left_sec:.0f}s)",
    )
  return True, "ok"


def allocate_pass1_budget(
    left: float | None,
    cfg: ReviewerConfig,
    *,
    stop_before_sec: float = 60.0,
    budget_margin_sec: float = 600.0,
) -> tuple[int | None, float]:
  """Computes Pass 1's `(hermes_run_budget_sec, stop_before_sec)`.

  When the reviewer pass is enabled and `left >= cfg.min_time_left_sec`, holds
  back up to `min(cfg.reserve_sec, left * 0.25)` seconds so Pass 2 is
  guaranteed room even if Pass 1 runs long. On short tasks (e.g., smoke/MCP)
  or when disabled, preserves exact single-pass baseline timing.
  """
  if left is None:
    return None, stop_before_sec
  reserve = min(cfg.reserve_sec, left * 0.25)
  if not cfg.active or left < cfg.min_time_left_sec or reserve < cfg.min_time_left_sec:
    wrap_up = taskbridge.time_share(left, budget_margin_sec, fraction=0.4)
    return max(1, int(wrap_up / 0.8)), stop_before_sec
  # taskbridge.run_process clamps stop_before_sec via time_share(..., fraction=0.25)
  pass1_window = max(1.0, left - reserve)
  wrap_up = taskbridge.time_share(pass1_window, budget_margin_sec, fraction=0.4)
  return max(1, int(wrap_up / 0.8)), max(stop_before_sec, reserve)


def allocate_reviewer_budget(
    left: float | None,
    cfg: ReviewerConfig,
    *,
    stop_before_sec: float = 60.0,
    budget_margin_sec: float = 600.0,
) -> tuple[int | None, float | None]:
  """Computes a reviewer round's `(hermes_run_budget_sec, hard_timeout_sec)`."""
  if left is None:
    if cfg.max_sec > 0:
      wrap_up = taskbridge.time_share(
          cfg.max_sec, budget_margin_sec, fraction=0.25
      )
      return max(1, int(wrap_up / 0.8)), cfg.max_sec
    return None, None
  available = max(1.0, left - stop_before_sec)
  if cfg.max_sec > 0:
    round_cap = min(available, cfg.max_sec)
    hard_timeout: float | None = round_cap
  else:
    round_cap = available
    hard_timeout = None
  wrap_up = taskbridge.time_share(round_cap, budget_margin_sec, fraction=0.25)
  return max(1, int(wrap_up / 0.8)), hard_timeout


def parse_manifest_fingerprint(manifest_output: str) -> str:
  """Returns a stable SHA-256 fingerprint of a sorted workspace manifest."""
  normalized = "\n".join(
      line.strip() for line in manifest_output.splitlines() if line.strip()
  )
  return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclasses.dataclass(frozen=True)
class ReviewVerdict:
  """Parsed reviewer verdict and accompanying summary body."""

  status: str  # "PASS" | "REVISED" | "ISSUES_REMAINING" | "FAIL" | "UNKNOWN"
  body: str
  raw: str


def parse_review_verdict(text: str) -> ReviewVerdict:
  """Parses a structured `REVIEW_VERDICT:` directive from reviewer output."""
  raw = (text or "").strip()
  if not raw:
    return ReviewVerdict(status="UNKNOWN", body="", raw="")
  match = _VERDICT_RE.search(raw)
  if match:
    status = match.group(1).upper()
    after = raw[match.end() :].strip()
    before = raw[: match.start()].strip()
    if status == "PASS":
      body = after
    else:
      body = after or before
    return ReviewVerdict(status=status, body=body, raw=raw)
  # Accept a bare PASS (matching plan-verify convention).
  if raw.strip("*_.` \r\n\t").upper() == "PASS":
    return ReviewVerdict(status="PASS", body="", raw=raw)
  return ReviewVerdict(status="UNKNOWN", body=raw, raw=raw)


def reconcile_review_result(
    prior_answer: str,
    review_text: str,
    *,
    exit_code: int,
    stopped: bool,
    timed_out: bool = False,
    workspace_changed: bool | None = None,
) -> tuple[str, str, bool]:
  """Reconciles a reviewer round's output with the prior answer safely.

  Args:
    prior_answer: Best answer from the previous pass.
    review_text: Final text emitted by the reviewer round.
    exit_code: Subprocess exit code of the reviewer round.
    stopped: Whether the reviewer process was stopped by the session budget.
    timed_out: Whether the reviewer hit its per-round hard timeout.
    workspace_changed: Whether workspace files changed during the review round
      (`None` if unknown).

  Returns:
    `(selected_answer, outcome_tag, continue_rounds)` where:
    - `selected_answer`: Answer to keep after this round.
    - `outcome_tag`: Concise status label for telemetry/logging.
    - `continue_rounds`: Whether another review round may run if configured.
  """
  prior = (prior_answer or "").strip()
  if timed_out:
    return prior, "FALLBACK_TIMEOUT", False
  if stopped or exit_code != 0:
    return prior or (review_text or "").strip(), "FALLBACK_ERROR", False

  verdict = parse_review_verdict(review_text)
  if verdict.status == "PASS":
    if workspace_changed is True and verdict.body:
      return verdict.body, "PASS_WITH_WORKSPACE_EDIT", False
    return prior or (review_text or "").strip(), "PASS", False
  if verdict.status == "REVISED":
    if verdict.body:
      return verdict.body, "REVISED", True
    return prior, "REVISED_EMPTY_FALLBACK", False
  if verdict.status in ("ISSUES_REMAINING", "FAIL"):
    if verdict.body:
      return verdict.body, verdict.status, True
    return prior, f"{verdict.status}_EMPTY_FALLBACK", False

  # UNKNOWN verdict on clean exit: adopt only if deliverables actually changed
  # and the reviewer produced a substantive summary; otherwise preserve prior.
  if workspace_changed is True and len(verdict.body) >= 80:
    return verdict.body, "UNKNOWN_ADOPTED", False
  return prior or verdict.body, "UNKNOWN_FALLBACK", False
