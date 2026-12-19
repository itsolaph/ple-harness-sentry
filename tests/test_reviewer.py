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

"""Offline unit tests for reviewer configuration, budgets, and verdict parsing."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import reviewer


def test_config_from_env_defaults_and_overrides():
  default_cfg = reviewer.ReviewerConfig.from_env({})
  assert default_cfg.enabled is True
  assert default_cfg.active is True
  assert default_cfg.max_rounds == 1
  assert default_cfg.min_time_left_sec == 900.0
  assert default_cfg.reserve_sec == 2400.0
  assert default_cfg.max_sec == 3600.0
  assert default_cfg.max_turns == 120

  off_cfg = reviewer.ReviewerConfig.from_env({"REVIEWER_ENABLED": "0"})
  assert off_cfg.enabled is False
  assert off_cfg.active is False

  zero_rounds = reviewer.ReviewerConfig.from_env({"REVIEWER_MAX_ROUNDS": "0"})
  assert zero_rounds.enabled is True
  assert zero_rounds.active is False

  bad_env = reviewer.ReviewerConfig.from_env({
      "REVIEWER_ENABLED": "maybe",
      "REVIEWER_MAX_ROUNDS": "not-an-int",
      "REVIEWER_MAX_SEC": "NaN",
      "COMPRESSION_THRESHOLD": "5.0",
  })
  assert bad_env.enabled is True
  assert bad_env.max_rounds == 1
  assert bad_env.max_sec == 3600.0
  assert bad_env.compression_threshold == 0.98


def test_parse_cli_args_overrides_env():
  base = reviewer.ReviewerConfig.from_env({"REVIEWER_ENABLED": "1"})
  cfg, port = reviewer.parse_cli_args(
      [
          "--no-reviewer",
          "--reviewer-rounds",
          "2",
          "--reviewer-max-sec",
          "1800",
          "--reviewer-max-turns",
          "60",
          "--no-work-rules",
          "--no-reviewer-helper",
          "--port",
          "9999",
      ],
      base=base,
  )
  assert cfg.enabled is False
  assert cfg.active is False
  assert cfg.max_rounds == 2
  assert cfg.max_sec == 1800.0
  assert cfg.max_turns == 60
  assert cfg.work_rules_enabled is False
  assert cfg.helper_enabled is False
  assert port == 9999


def test_should_run_reviewer_gates():
  cfg = reviewer.ReviewerConfig()
  assert reviewer.should_run_reviewer(18000.0, cfg) == (True, "ok")
  assert reviewer.should_run_reviewer(None, cfg) == (True, "ok")

  # Kit check smoke (600s) and MCP (420s) must auto-skip.
  ok_smoke, reason_smoke = reviewer.should_run_reviewer(600.0, cfg)
  assert not ok_smoke and "insufficient_time_left" in reason_smoke
  ok_mcp, reason_mcp = reviewer.should_run_reviewer(420.0, cfg)
  assert not ok_mcp and "insufficient_time_left" in reason_mcp

  assert reviewer.should_run_reviewer(
      18000.0, reviewer.ReviewerConfig(enabled=False)
  ) == (False, "disabled")
  assert reviewer.should_run_reviewer(18000.0, cfg, cancelled=True) == (
      False,
      "session_cancelled",
  )
  assert reviewer.should_run_reviewer(18000.0, cfg, pass1_has_signal=False) == (
      False,
      "pass1_no_output",
  )


def test_budget_allocation_pass1_and_reviewer():
  cfg = reviewer.ReviewerConfig()

  # 6-hour task reserves 2400s for reviewer.
  p1_budget, p1_stop = reviewer.allocate_pass1_budget(21600.0, cfg)
  assert p1_stop == 2400.0
  assert p1_budget is not None
  # Pass 1 window = 19200s -> wrap-up at 18600s -> budget = 23250s.
  assert p1_budget == int((19200.0 - 600.0) / 0.8)

  # Short smoke task (600s < 900s) keeps baseline timing with 60s stop.
  smoke_budget, smoke_stop = reviewer.allocate_pass1_budget(600.0, cfg)
  assert smoke_stop == 60.0
  assert smoke_budget == int((600.0 - 240.0) / 0.8)

  # Disabled reviewer keeps baseline 60s stop even on 6-hour task.
  off_budget, off_stop = reviewer.allocate_pass1_budget(
      21600.0, reviewer.ReviewerConfig(enabled=False)
  )
  assert off_stop == 60.0
  assert off_budget == int((21600.0 - 600.0) / 0.8)

  # Reviewer budget caps to max_sec (3600s) when 5h remains.
  rev_budget, rev_hard = reviewer.allocate_reviewer_budget(18000.0, cfg)
  assert rev_hard == 3600.0
  assert rev_budget == int((3600.0 - 600.0) / 0.8)

  # Reviewer budget shrinks to available - stop_before when less than max_sec remains.
  rev_budget_tight, rev_hard_tight = reviewer.allocate_reviewer_budget(1800.0, cfg)
  assert rev_hard_tight == 1740.0
  assert rev_budget_tight is not None and rev_budget_tight < rev_budget


def test_parse_review_verdict_variants():
  v1 = reviewer.parse_review_verdict("REVIEW_VERDICT: PASS")
  assert v1.status == "PASS"

  v2 = reviewer.parse_review_verdict("**REVIEW_VERDICT: PASS**\nAll checks ok.")
  assert v2.status == "PASS"

  v3 = reviewer.parse_review_verdict(
      "REVIEW_VERDICT: REVISED\n\nUpdated `/app/out.xlsx` with D/C = 0.88."
  )
  assert v3.status == "REVISED"
  assert v3.body == "Updated `/app/out.xlsx` with D/C = 0.88."

  v4 = reviewer.parse_review_verdict("  **PASS.** ")
  assert v4.status == "PASS"

  v5 = reviewer.parse_review_verdict(
      "REVIEW_VERDICT: ISSUES_REMAINING\n\nConstraint 4 remains tight."
  )
  assert v5.status == "ISSUES_REMAINING"
  assert "Constraint 4" in v5.body

  v6 = reviewer.parse_review_verdict("Freeform text without any marker.")
  assert v6.status == "UNKNOWN"
  assert v6.body == "Freeform text without any marker."


def test_reconcile_review_result_matrix():
  prior = "Delivered /app/design.xlsx with summary."

  # Clean pass-through preserves prior answer verbatim.
  ans, tag, cont = reviewer.reconcile_review_result(
      prior, "REVIEW_VERDICT: PASS", exit_code=0, stopped=False
  )
  assert ans == prior and tag == "PASS" and cont is False

  # Catch-and-correct adopts revised summary cleanly.
  ans, tag, cont = reviewer.reconcile_review_result(
      prior,
      "REVIEW_VERDICT: REVISED\n\nFixed demand/capacity ratio from 1.15 to 0.91.",
      exit_code=0,
      stopped=False,
  )
  assert ans == "Fixed demand/capacity ratio from 1.15 to 0.91."
  assert tag == "REVISED" and cont is True

  # Empty body on REVISED safely falls back to prior.
  ans, tag, cont = reviewer.reconcile_review_result(
      prior, "REVIEW_VERDICT: REVISED", exit_code=0, stopped=False
  )
  assert ans == prior and tag == "REVISED_EMPTY_FALLBACK" and cont is False

  # Timeout or error always falls back to prior.
  ans, tag, cont = reviewer.reconcile_review_result(
      prior, "partial chatter", exit_code=-1, stopped=True, timed_out=True
  )
  assert ans == prior and tag == "FALLBACK_TIMEOUT" and cont is False

  ans, tag, cont = reviewer.reconcile_review_result(
      prior, "crash traceback", exit_code=1, stopped=False
  )
  assert ans == prior and tag == "FALLBACK_ERROR" and cont is False

  # Unknown verdict without workspace changes preserves prior.
  ans, tag, cont = reviewer.reconcile_review_result(
      prior, "Looks fine to me.", exit_code=0, stopped=False, workspace_changed=False
  )
  assert ans == prior and tag == "UNKNOWN_FALLBACK" and cont is False

  # Unknown verdict with workspace changes and substantive summary adopts body.
  long_body = "Recomputed all load combinations, upgraded section sizes, and regenerated /app/design.xlsx and /app/report.pdf with max D/C = 0.87."
  ans, tag, cont = reviewer.reconcile_review_result(
      prior, long_body, exit_code=0, stopped=False, workspace_changed=True
  )
  assert ans == long_body and tag == "UNKNOWN_ADOPTED" and cont is False


def test_reviewer_prompt_contains_sections_and_is_generic():
  q = reviewer.build_reviewer_query(
      "Design a thermal manifold per spec.pdf.",
      "Initial summary.",
      workspace_manifest="1234\t1700000000\t./spec.pdf",
      helper_path="/tmp/ple_verify_helper.py",
      round_index=1,
      max_rounds=2,
  )
  assert "Round 1 of 2" in q
  assert "Design a thermal manifold per spec.pdf." in q
  assert "Initial summary." in q
  assert "./spec.pdf" in q
  assert "/tmp/ple_verify_helper.py" in q
  # Verify prompt remains strictly generic (no dev task names).
  lower = q.lower()
  assert "wind-diaphragm" not in lower
  assert "data-center-site" not in lower
  # Verify reviewer-v2 generic upgrades are present.
  assert "do not `read_file` it into context" in lower
  assert "zero-crashed-check rule" in lower
  assert "adversarial assumption" in lower
  assert "never call `read_file` one-by-one on binary files" in lower


def test_audit_regressions_verdict_budget_clip_and_manifest(tmp_path):
  # Markdown bold around label alone must still parse.
  v = reviewer.parse_review_verdict("**REVIEW_VERDICT**: REVISED\n\nUpdated sizing.")
  assert v.status == "REVISED"
  assert v.body == "Updated sizing."

  # PASS with workspace edits adopts the updated body so final_message matches files.
  ans, tag, cont = reviewer.reconcile_review_result(
      "Old summary.",
      "REVIEW_VERDICT: PASS\n\nCleaned formatting and re-verified deliverables.",
      exit_code=0,
      stopped=False,
      workspace_changed=True,
  )
  assert ans == "Cleaned formatting and re-verified deliverables."
  assert tag == "PASS_WITH_WORKSPACE_EDIT" and cont is False

  # Medium task where 25% reserve < min_time_left_sec must not truncate Pass 1.
  cfg = reviewer.ReviewerConfig(enabled=True, min_time_left_sec=900, reserve_sec=2400)
  _, stop_before = reviewer.allocate_pass1_budget(1800.0, cfg, stop_before_sec=60.0)
  assert stop_before == 60.0

  # clip_text with max_chars=1 must not return the full string via text[-0:].
  assert reviewer.clip_text("abcdef", 1) == "a"

  # MANIFEST_COMMAND executes cleanly via python3 and emits expected rows.
  (tmp_path / "deliverable.txt").write_text("ok", encoding="utf-8")
  import subprocess
  proc = subprocess.run(
      reviewer.MANIFEST_COMMAND,
      shell=True,
      cwd=str(tmp_path),
      capture_output=True,
      text=True,
      check=False,
  )
  assert proc.returncode == 0
  assert "./deliverable.txt" in proc.stdout
