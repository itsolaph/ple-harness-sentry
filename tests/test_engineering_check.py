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

"""Offline unit tests for deterministic engineering verification helpers."""

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import engineering_check as ec


def test_unit_conversions_accuracy():
  assert math.isclose(ec.convert(10.0, "ft", "m"), 3.048, rel_tol=1e-9)
  assert math.isclose(ec.convert(1.0, "kip", "kN"), 4.4482216152605, rel_tol=1e-9)
  assert math.isclose(ec.convert(1000.0, "plf", "klf"), 1.0, rel_tol=1e-9)
  assert math.isclose(ec.convert(1.0, "ksi", "MPa"), 6.894757293168, rel_tol=1e-6)
  assert math.isclose(ec.convert(1.0, "psf", "Pa"), 47.88025898, rel_tol=1e-6)
  assert math.isclose(ec.convert(100.0, "C", "F"), 212.0, abs_tol=1e-9)
  assert math.isclose(ec.convert(32.0, "F", "K"), 273.15, abs_tol=1e-9)
  assert math.isclose(ec.convert(180.0, "deg", "rad"), math.pi, rel_tol=1e-9)
  assert math.isclose(ec.convert(1.0, "MW", "kW"), 1000.0, rel_tol=1e-9)


def test_unit_conversions_fail_closed():
  with pytest.raises(ec.UnitError):
    ec.convert(1.0, "ft", "kN")
  with pytest.raises(ec.UnitError):
    ec.convert(1.0, "C", "m")
  with pytest.raises(ec.UnitError):
    ec.convert(1.0, "furlong", "m")
  with pytest.raises(ec.UnitError):
    ec.convert(float("nan"), "m", "ft")
  with pytest.raises(ec.UnitError):
    ec.convert(float("inf"), "m", "ft")


def test_capacity_check_pass_warn_fail():
  suite = ec.CheckSuite("Structural Audit")
  r_pass = suite.check_capacity("beam_A", demand=80.0, capacity=100.0, unit="kN")
  r_warn = suite.check_capacity("beam_B", demand=99.0, capacity=100.0, unit="kN")
  r_fail = suite.check_capacity("beam_C", demand=105.0, capacity=100.0, unit="kN")

  assert r_pass.status == "PASS"
  assert math.isclose(r_pass.ratio, 0.80)
  assert math.isclose(r_pass.margin, 20.0)

  assert r_warn.status == "WARN"
  assert r_fail.status == "FAIL"
  assert r_fail.margin < 0
  assert not suite.passed
  assert suite.exit_code() == 1
  assert len(suite.failures) == 1
  assert len(suite.warnings) == 1


def test_capacity_check_fails_closed_on_invalid_numbers():
  suite = ec.CheckSuite()
  assert suite.check_capacity("nan_demand", float("nan"), 100.0).status == "FAIL"
  assert suite.check_capacity("inf_cap", 10.0, float("inf")).status == "FAIL"
  assert suite.check_capacity("zero_cap", 10.0, 0.0).status == "FAIL"
  assert suite.check_capacity("neg_cap", 10.0, -50.0).status == "FAIL"
  assert suite.check_capacity("neg_demand", -1.0, 50.0).status == "FAIL"
  assert len(suite.failures) == 5
  assert not suite.passed


def test_safety_factor_limit_range_and_consistency():
  suite = ec.CheckSuite("Multi-Check")
  assert suite.check_safety_factor("zero_load", 0.0, 50.0, min_sf=2.0).status == "PASS"
  assert suite.check_safety_factor("ok_sf", 40.0, 100.0, min_sf=2.0).status == "PASS"
  assert suite.check_safety_factor("low_sf", 60.0, 100.0, min_sf=2.0).status == "FAIL"

  assert suite.check_limit("drift", 12.0, 15.0, op="<=", unit="mm").status == "PASS"
  assert suite.check_limit("eq_close", 10.0, 10.0 + 1e-8, op="==").status == "PASS"
  assert suite.check_limit("bad_op", 1.0, 2.0, op="!=").status == "FAIL"

  assert suite.check_range("temp", 22.0, 18.0, 27.0, unit="C").status == "PASS"
  assert suite.check_range("temp_hi", 30.0, 18.0, 27.0, unit="C").status == "FAIL"

  assert suite.check_consistent(
      "shear_sync", {"calc.xlsx": 420.0, "report.md": 420.2, "plan.dxf": 419.9}
  ).status == "PASS"
  assert suite.check_consistent(
      "cost_mismatch", {"calc.xlsx": 100_000.0, "report.md": 115_000.0}
  ).status == "FAIL"

  assert len(suite.failures) == 4
  table = suite.summary_table(max_rows=5)
  # Failures must be prioritized ahead of passing checks.
  assert "| FAIL | low_sf |" in table
  assert "| FAIL | cost_mismatch |" in table
  assert "omitted for brevity" in table


def test_empty_suite_fails_closed():
  suite = ec.CheckSuite()
  assert not suite.passed
  assert suite.exit_code() == 1


def test_cli_self_test_and_json_mode():
  self_test = subprocess.run(
      [sys.executable, str(ROOT / "engineering_check.py"), "--self-test"],
      capture_output=True,
      text=True,
      check=False,
  )
  assert self_test.returncode == 0
  assert "PASS" in self_test.stdout

  payload = {
      "title": "CLI Batch",
      "checks": [
          {"kind": "capacity", "name": "zone_1", "demand": 120, "capacity": 100, "unit": "plf"},
          {"kind": "capacity", "name": "zone_2", "demand": 80, "capacity": 100, "unit": "plf"},
      ],
  }
  batch = subprocess.run(
      [sys.executable, str(ROOT / "engineering_check.py"), "--json"],
      input=json.dumps(payload),
      capture_output=True,
      text=True,
      check=False,
  )
  assert batch.returncode == 1
  assert "FAIL" in batch.stdout
  assert "zone_1" in batch.stdout

  # Unknown check kind must fail closed rather than silently defaulting to bool.
  bad_payload = {
      "title": "Unknown Kind",
      "checks": [{"kind": "mystery_kind", "name": "bad_check", "passed": True}],
  }
  bad_res = subprocess.run(
      [sys.executable, str(ROOT / "engineering_check.py"), "--json"],
      input=json.dumps(bad_payload),
      capture_output=True,
      text=True,
      check=False,
  )
  assert bad_res.returncode == 1
  assert "unsupported check kind" in bad_res.stdout


def test_capacity_warn_ratio_scales_with_tight_max_ratio():
  suite = ec.CheckSuite()
  # max_ratio=0.80 -> default warn_ratio should be 0.95 * 0.80 = 0.76
  res = suite.check_capacity("tight", demand=77.0, capacity=100.0, max_ratio=0.80)
  assert res.status == "WARN"
  ok = suite.check_capacity("ok", demand=70.0, capacity=100.0, max_ratio=0.80)
  assert ok.status == "PASS"


def test_summary_table_caps_pass_rows_and_shows_all_failures_and_warnings():
  suite = ec.CheckSuite("Large Audit")
  for i in range(60):
    suite.check_capacity(f"ok_{i}", demand=50.0, capacity=100.0)
  suite.check_capacity("knife_edge", demand=96.0, capacity=100.0)
  suite.check_capacity("over_limit", demand=105.0, capacity=100.0)
  table = suite.summary_table()
  assert "| FAIL | over_limit |" in table
  assert "| WARN | knife_edge |" in table
  pass_lines = [ln for ln in table.splitlines() if ln.startswith("| PASS |")]
  assert len(pass_lines) == 5
  assert "55 additional checks omitted for brevity" in table
