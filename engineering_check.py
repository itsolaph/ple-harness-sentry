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

"""Deterministic, zero-dependency engineering verification helpers.

Provides fail-closed capacity-vs-demand (`D/C`), safety-factor, limit, range,
unit-conversion, and cross-artifact consistency checks with compact summary
reporting. Intended for standalone verification scripts run during independent
review passes.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from typing import Any


class UnitError(ValueError):
  """Raised when unit conversion fails due to unknown or incompatible units."""


# Linear unit factors to a canonical base unit per dimension.
_LINEAR_UNITS: dict[str, tuple[str, float]] = {
    # Length -> meter (m)
    "m": ("length", 1.0),
    "mm": ("length", 1e-3),
    "cm": ("length", 1e-2),
    "km": ("length", 1e3),
    "in": ("length", 0.0254),
    "ft": ("length", 0.3048),
    "yd": ("length", 0.9144),
    "mi": ("length", 1609.344),
    # Area -> m^2
    "m2": ("area", 1.0),
    "mm2": ("area", 1e-6),
    "cm2": ("area", 1e-4),
    "in2": ("area", 0.0254**2),
    "ft2": ("area", 0.3048**2),
    # Volume -> m^3
    "m3": ("volume", 1.0),
    "l": ("volume", 1e-3),
    "ml": ("volume", 1e-6),
    "ft3": ("volume", 0.3048**3),
    "in3": ("volume", 0.0254**3),
    "gal": ("volume", 0.003785411784),
    # Force -> newton (N)
    "n": ("force", 1.0),
    "kn": ("force", 1e3),
    "mn": ("force", 1e6),
    "lbf": ("force", 4.4482216152605),
    "lb": ("force", 4.4482216152605),
    "kip": ("force", 4448.2216152605),
    "kips": ("force", 4448.2216152605),
    # Distributed load (force / length) -> N/m
    "n/m": ("line_load", 1.0),
    "kn/m": ("line_load", 1e3),
    "n/mm": ("line_load", 1e3),
    "plf": ("line_load", 4.4482216152605 / 0.3048),
    "lbf/ft": ("line_load", 4.4482216152605 / 0.3048),
    "klf": ("line_load", 4448.2216152605 / 0.3048),
    "kip/ft": ("line_load", 4448.2216152605 / 0.3048),
    "lbf/in": ("line_load", 4.4482216152605 / 0.0254),
    "kip/in": ("line_load", 4448.2216152605 / 0.0254),
    # Pressure / stress -> pascal (Pa = N/m^2)
    "pa": ("pressure", 1.0),
    "kpa": ("pressure", 1e3),
    "mpa": ("pressure", 1e6),
    "gpa": ("pressure", 1e9),
    "bar": ("pressure", 1e5),
    "atm": ("pressure", 101325.0),
    "psf": ("pressure", 4.4482216152605 / (0.3048**2)),
    "ksf": ("pressure", 4448.2216152605 / (0.3048**2)),
    "psi": ("pressure", 4.4482216152605 / (0.0254**2)),
    "ksi": ("pressure", 4448.2216152605 / (0.0254**2)),
    # Moment / torque / energy -> N*m (J)
    "n*m": ("moment", 1.0),
    "nm": ("moment", 1.0),
    "kn*m": ("moment", 1e3),
    "knm": ("moment", 1e3),
    "j": ("moment", 1.0),
    "kj": ("moment", 1e3),
    "mj": ("moment", 1e6),
    "lbf*ft": ("moment", 4.4482216152605 * 0.3048),
    "lb*ft": ("moment", 4.4482216152605 * 0.3048),
    "ft*lb": ("moment", 4.4482216152605 * 0.3048),
    "kip*ft": ("moment", 4448.2216152605 * 0.3048),
    "ft*kip": ("moment", 4448.2216152605 * 0.3048),
    "lbf*in": ("moment", 4.4482216152605 * 0.0254),
    "kip*in": ("moment", 4448.2216152605 * 0.0254),
    "btu": ("moment", 1055.05585262),
    "kwh": ("moment", 3.6e6),
    # Power -> watt (W)
    "w": ("power", 1.0),
    "kw": ("power", 1e3),
    "mw": ("power", 1e6),
    "gw": ("power", 1e9),
    "hp": ("power", 745.6998715822702),
    "btu/h": ("power", 1055.05585262 / 3600.0),
    "btuh": ("power", 1055.05585262 / 3600.0),
    "ton_ref": ("power", 3516.8528420667),
    "rt": ("power", 3516.8528420667),
    # Mass -> kg
    "kg": ("mass", 1.0),
    "g": ("mass", 1e-3),
    "tonne": ("mass", 1e3),
    "mt": ("mass", 1e3),
    "lbm": ("mass", 0.45359237),
    "ton_us": ("mass", 907.18474),
    # Flow rate -> m^3/s
    "m3/s": ("flow", 1.0),
    "m3/h": ("flow", 1.0 / 3600.0),
    "l/s": ("flow", 1e-3),
    "l/min": ("flow", 1e-3 / 60.0),
    "cfm": ("flow", (0.3048**3) / 60.0),
    "gpm": ("flow", 0.003785411784 / 60.0),
    # Velocity -> m/s
    "m/s": ("velocity", 1.0),
    "km/h": ("velocity", 1000.0 / 3600.0),
    "ft/s": ("velocity", 0.3048),
    "mph": ("velocity", 1609.344 / 3600.0),
    # Angle -> radian
    "rad": ("angle", 1.0),
    "deg": ("angle", math.pi / 180.0),
}

_TEMP_UNITS = frozenset({"c", "k", "f", "r"})


def _normalize_unit(unit: str) -> str:
  cleaned = unit.strip().lower().replace(" ", "").replace("·", "*").replace("-", "*")
  return cleaned


def _is_finite_number(value: Any) -> bool:
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(value)
  )


def convert(value: float, from_unit: str, to_unit: str) -> float:
  """Converts `value` from `from_unit` to `to_unit`, failing closed on errors.

  Args:
    value: Finite numeric value to convert.
    from_unit: Source unit string (case-insensitive).
    to_unit: Target unit string (case-insensitive).

  Returns:
    Converted float value.

  Raises:
    UnitError: If `value` is not finite, either unit is unknown, or the units
      have incompatible physical dimensions.
  """
  if not _is_finite_number(value):
    raise UnitError(f"non-finite value: {value!r}")
  src = _normalize_unit(from_unit)
  dst = _normalize_unit(to_unit)
  if src == dst:
    if src in _LINEAR_UNITS or src in _TEMP_UNITS:
      return float(value)
    raise UnitError(f"unknown unit: {from_unit!r}")

  if src in _TEMP_UNITS or dst in _TEMP_UNITS:
    if src not in _TEMP_UNITS or dst not in _TEMP_UNITS:
      raise UnitError(f"incompatible units: {from_unit!r} -> {to_unit!r}")
    val = float(value)
    if src == "c":
      kelvin = val + 273.15
    elif src == "k":
      kelvin = val
    elif src == "f":
      kelvin = (val - 32.0) * 5.0 / 9.0 + 273.15
    else:  # rankine
      kelvin = val * 5.0 / 9.0
    if dst == "k":
      return kelvin
    if dst == "c":
      return kelvin - 273.15
    if dst == "f":
      return (kelvin - 273.15) * 9.0 / 5.0 + 32.0
    return kelvin * 9.0 / 5.0

  if src not in _LINEAR_UNITS:
    raise UnitError(f"unknown unit: {from_unit!r}")
  if dst not in _LINEAR_UNITS:
    raise UnitError(f"unknown unit: {to_unit!r}")
  src_dim, src_factor = _LINEAR_UNITS[src]
  dst_dim, dst_factor = _LINEAR_UNITS[dst]
  if src_dim != dst_dim:
    raise UnitError(
        f"incompatible dimensions ({src_dim} vs {dst_dim}):"
        f" {from_unit!r} -> {to_unit!r}"
    )
  return float(value) * src_factor / dst_factor


@dataclasses.dataclass(frozen=True)
class CheckResult:
  """One recorded engineering verification check."""

  name: str
  status: str  # "PASS" | "WARN" | "FAIL"
  kind: str
  detail: str
  source: str = ""
  ratio: float | None = None
  margin: float | None = None


class CheckSuite:
  """Fail-closed collector for independent engineering verification checks."""

  def __init__(self, title: str = "Independent Engineering Audit"):
    self.title = title
    self.results: list[CheckResult] = []

  def _add(self, result: CheckResult) -> CheckResult:
    self.results.append(result)
    return result

  def check_capacity(
      self,
      name: str,
      demand: float,
      capacity: float,
      *,
      unit: str = "",
      max_ratio: float = 1.0,
      warn_ratio: float | None = None,
      source: str = "",
  ) -> CheckResult:
    """Checks that demand does not exceed capacity (`demand / capacity <= max_ratio`).

    Fails closed on non-finite values, negative demand, non-positive capacity,
    or non-positive `max_ratio`.
    """
    u = f" {unit}" if unit else ""
    if (
        not _is_finite_number(demand)
        or not _is_finite_number(capacity)
        or not _is_finite_number(max_ratio)
    ):
      return self._add(
          CheckResult(
              name=name,
              status="FAIL",
              kind="capacity",
              detail=f"non-finite input (demand={demand!r}, capacity={capacity!r}, max_ratio={max_ratio!r})",
              source=source,
          )
      )
    if demand < 0 or capacity <= 0 or max_ratio <= 0:
      return self._add(
          CheckResult(
              name=name,
              status="FAIL",
              kind="capacity",
              detail=(
                  f"invalid sign/zero (demand={demand:.6g}{u},"
                  f" capacity={capacity:.6g}{u}, max_ratio={max_ratio:.6g})"
              ),
              source=source,
          )
      )
    ratio = demand / capacity
    margin = capacity * max_ratio - demand
    effective_warn = (
        0.95 * max_ratio if warn_ratio is None else warn_ratio
    )
    if ratio > max_ratio + 1e-12:
      status = "FAIL"
    elif effective_warn is not None and ratio >= effective_warn:
      status = "WARN"
    else:
      status = "PASS"
    return self._add(
        CheckResult(
            name=name,
            status=status,
            kind="capacity",
            detail=(
                f"demand={demand:.6g}{u}, cap={capacity:.6g}{u},"
                f" D/C={ratio:.4f} (limit {max_ratio:.4f},"
                f" margin={margin:+.6g}{u})"
            ),
            source=source,
            ratio=ratio,
            margin=margin,
        )
    )

  def check_safety_factor(
      self,
      name: str,
      demand: float,
      capacity: float,
      *,
      min_sf: float = 1.0,
      unit: str = "",
      source: str = "",
  ) -> CheckResult:
    """Checks `capacity / demand >= min_sf` (fails closed on invalid numbers)."""
    u = f" {unit}" if unit else ""
    if (
        not _is_finite_number(demand)
        or not _is_finite_number(capacity)
        or not _is_finite_number(min_sf)
    ):
      return self._add(
          CheckResult(
              name=name,
              status="FAIL",
              kind="safety_factor",
              detail=f"non-finite input (demand={demand!r}, capacity={capacity!r}, min_sf={min_sf!r})",
              source=source,
          )
      )
    if demand < 0 or capacity <= 0 or min_sf <= 0:
      return self._add(
          CheckResult(
              name=name,
              status="FAIL",
              kind="safety_factor",
              detail=(
                  f"invalid sign/zero (demand={demand:.6g}{u},"
                  f" capacity={capacity:.6g}{u}, min_sf={min_sf:.6g})"
              ),
              source=source,
          )
      )
    if demand == 0:
      return self._add(
          CheckResult(
              name=name,
              status="PASS",
              kind="safety_factor",
              detail=f"demand=0{u}, cap={capacity:.6g}{u}, SF=inf (min {min_sf:.4f})",
              source=source,
              ratio=0.0,
              margin=capacity,
          )
      )
    sf = capacity / demand
    ratio = demand / capacity
    margin = capacity - demand * min_sf
    status = "PASS" if sf + 1e-12 >= min_sf else "FAIL"
    return self._add(
        CheckResult(
            name=name,
            status=status,
            kind="safety_factor",
            detail=(
                f"demand={demand:.6g}{u}, cap={capacity:.6g}{u},"
                f" SF={sf:.4f} (min {min_sf:.4f}, margin={margin:+.6g}{u})"
            ),
            source=source,
            ratio=ratio,
            margin=margin,
        )
    )

  def check_limit(
      self,
      name: str,
      actual: float,
      limit: float,
      *,
      op: str = "<=",
      unit: str = "",
      abs_tol: float = 1e-9,
      rel_tol: float = 1e-6,
      source: str = "",
  ) -> CheckResult:
    """Checks `actual <op> limit` where `op` is one of `<=`, `<`, `>=`, `>`, `==`."""
    u = f" {unit}" if unit else ""
    if not _is_finite_number(actual) or not _is_finite_number(limit):
      return self._add(
          CheckResult(
              name=name,
              status="FAIL",
              kind="limit",
              detail=f"non-finite input (actual={actual!r}, limit={limit!r})",
              source=source,
          )
      )
    if op == "<=":
      ok = actual <= limit + abs_tol
      margin = limit - actual
    elif op == "<":
      ok = actual < limit
      margin = limit - actual
    elif op == ">=":
      ok = actual + abs_tol >= limit
      margin = actual - limit
    elif op == ">":
      ok = actual > limit
      margin = actual - limit
    elif op == "==":
      ok = math.isclose(actual, limit, rel_tol=rel_tol, abs_tol=abs_tol)
      margin = -abs(actual - limit)
    else:
      return self._add(
          CheckResult(
              name=name,
              status="FAIL",
              kind="limit",
              detail=f"unsupported operator {op!r}",
              source=source,
          )
      )
    return self._add(
        CheckResult(
            name=name,
            status="PASS" if ok else "FAIL",
            kind="limit",
            detail=f"actual={actual:.6g}{u} {op} limit={limit:.6g}{u} (margin={margin:+.6g}{u})",
            source=source,
            margin=margin,
        )
    )

  def check_range(
      self,
      name: str,
      actual: float,
      low: float,
      high: float,
      *,
      unit: str = "",
      abs_tol: float = 1e-9,
      source: str = "",
  ) -> CheckResult:
    """Checks `low <= actual <= high`."""
    u = f" {unit}" if unit else ""
    if (
        not _is_finite_number(actual)
        or not _is_finite_number(low)
        or not _is_finite_number(high)
        or low > high
    ):
      return self._add(
          CheckResult(
              name=name,
              status="FAIL",
              kind="range",
              detail=f"invalid range inputs (actual={actual!r}, low={low!r}, high={high!r})",
              source=source,
          )
      )
    ok = (low - abs_tol) <= actual <= (high + abs_tol)
    margin = min(actual - low, high - actual)
    return self._add(
        CheckResult(
            name=name,
            status="PASS" if ok else "FAIL",
            kind="range",
            detail=f"actual={actual:.6g}{u} in [{low:.6g}, {high:.6g}]{u}",
            source=source,
            margin=margin,
        )
    )

  def check_consistent(
      self,
      name: str,
      values_by_artifact: dict[str, float],
      *,
      rel_tol: float = 1e-3,
      abs_tol: float = 1e-6,
      unit: str = "",
      source: str = "",
  ) -> CheckResult:
    """Checks that a reported quantity agrees across multiple deliverables."""
    u = f" {unit}" if unit else ""
    if not isinstance(values_by_artifact, dict) or len(values_by_artifact) < 2:
      return self._add(
          CheckResult(
              name=name,
              status="FAIL",
              kind="consistency",
              detail="need at least 2 artifact values to compare",
              source=source,
          )
      )
    for art, val in values_by_artifact.items():
      if not _is_finite_number(val):
        return self._add(
            CheckResult(
                name=name,
                status="FAIL",
                kind="consistency",
                detail=f"non-finite value in {art}: {val!r}",
                source=source,
            )
        )
    vals = list(values_by_artifact.values())
    lo, hi = min(vals), max(vals)
    ref = max(abs(lo), abs(hi))
    spread = hi - lo
    ok = spread <= max(abs_tol, rel_tol * ref)
    summary = ", ".join(f"{k}={v:.6g}" for k, v in values_by_artifact.items())
    return self._add(
        CheckResult(
            name=name,
            status="PASS" if ok else "FAIL",
            kind="consistency",
            detail=f"{summary}{u} (spread={spread:.6g}{u})",
            source=source,
            margin=-spread if not ok else max(abs_tol, rel_tol * ref) - spread,
        )
    )

  def check_bool(
      self,
      name: str,
      passed: bool,
      *,
      detail: str = "",
      source: str = "",
  ) -> CheckResult:
    """Records a boolean requirement or deliverable check."""
    return self._add(
        CheckResult(
            name=name,
            status="PASS" if bool(passed) else "FAIL",
            kind="bool",
            detail=detail or ("ok" if passed else "failed"),
            source=source,
        )
    )

  @property
  def failures(self) -> list[CheckResult]:
    return [r for r in self.results if r.status == "FAIL"]

  @property
  def warnings(self) -> list[CheckResult]:
    return [r for r in self.results if r.status == "WARN"]

  @property
  def passed(self) -> bool:
    """Returns True only if at least one check ran and none failed."""
    return bool(self.results) and not self.failures

  def exit_code(self) -> int:
    return 0 if self.passed else 1

  def to_dict(self) -> dict[str, Any]:
    return {
        "title": self.title,
        "passed": self.passed,
        "total": len(self.results),
        "fail_count": len(self.failures),
        "warn_count": len(self.warnings),
        "pass_count": sum(1 for r in self.results if r.status == "PASS"),
        "results": [dataclasses.asdict(r) for r in self.results],
    }

  def summary_table(self, max_rows: int = 50, max_pass_rows: int = 5) -> str:
    """Formats a compact Markdown summary prioritizing failures and warnings.

    Shows all FAIL and WARN rows (up to `max_rows`), plus at most
    `max_pass_rows` PASS rows so large verification suites do not bloat agent
    context with hundreds of passing lines.
    """
    passes = [r for r in self.results if r.status == "PASS"]
    n_pass = len(passes)
    n_warn = len(self.warnings)
    n_fail = len(self.failures)
    verdict = "PASS" if self.passed else "FAIL"
    header = (
        f"## {self.title}: {verdict} "
        f"({n_pass} pass, {n_warn} warn, {n_fail} fail / {len(self.results)} total)"
    )
    if not self.results:
      return f"{header}\n(no checks recorded)"
    priority = self.failures + self.warnings
    cap = max(1, max_rows)
    shown = priority[:cap]
    remaining_slots = max(0, cap - len(shown))
    pass_cap = min(remaining_slots, max(0, max_pass_rows))
    shown = shown + passes[:pass_cap]
    lines = [
        header,
        "| Status | Check | Details | Source |",
        "|---|---|---|---|",
    ]
    for r in shown:
      name = r.name.replace("|", "/")
      detail = r.detail.replace("|", "/")
      src = r.source.replace("|", "/")
      lines.append(f"| {r.status} | {name} | {detail} | {src} |")
    omitted = len(self.results) - len(shown)
    if omitted > 0:
      lines.append(f"... ({omitted} additional checks omitted for brevity)")
    return "\n".join(lines)


def _self_test() -> int:
  suite = CheckSuite("Self-Test")
  suite.check_capacity("ok_member", demand=85.0, capacity=100.0, unit="kN")
  suite.check_safety_factor("ok_sf", demand=50.0, capacity=125.0, min_sf=2.0)
  suite.check_limit("ok_lim", actual=12.4, limit=15.0, op="<=", unit="mm")
  suite.check_consistent("ok_sync", {"report": 100.0, "sheet": 100.02})
  assert math.isclose(convert(10.0, "ft", "m"), 3.048, rel_tol=1e-9)
  assert math.isclose(convert(212.0, "F", "C"), 100.0, abs_tol=1e-9)
  print(suite.summary_table())
  return suite.exit_code()


def main(argv: list[str] | None = None) -> int:
  args = sys.argv[1:] if argv is None else argv
  if "--self-test" in args:
    return _self_test()
  if "--json" in args:
    payload = json.load(sys.stdin)
    suite = CheckSuite(payload.get("title", "JSON Batch Audit"))
    for item in payload.get("checks", []):
      kind = item.get("kind", "capacity")
      name = str(item.get("name", "unnamed"))
      source = str(item.get("source", ""))
      unit = str(item.get("unit", ""))
      if kind == "capacity":
        suite.check_capacity(
            name,
            item["demand"],
            item["capacity"],
            unit=unit,
            max_ratio=item.get("max_ratio", 1.0),
            warn_ratio=item.get("warn_ratio", 0.98),
            source=source,
        )
      elif kind == "safety_factor":
        suite.check_safety_factor(
            name,
            item["demand"],
            item["capacity"],
            min_sf=item.get("min_sf", 1.0),
            unit=unit,
            source=source,
        )
      elif kind == "limit":
        suite.check_limit(
            name,
            item["actual"],
            item["limit"],
            op=item.get("op", "<="),
            unit=unit,
            source=source,
        )
      elif kind == "range":
        suite.check_range(
            name, item["actual"], item["low"], item["high"], unit=unit, source=source
        )
      elif kind == "consistency":
        suite.check_consistent(
            name,
            item["values"],
            rel_tol=item.get("rel_tol", 1e-3),
            abs_tol=item.get("abs_tol", 1e-6),
            unit=unit,
            source=source,
        )
      elif kind == "bool":
        suite.check_bool(
            name, bool(item.get("passed", False)), detail=str(item.get("detail", "")), source=source
        )
      else:
        suite.check_bool(
            name, False, detail=f"unsupported check kind: {kind!r}", source=source
        )
    print(suite.summary_table())
    return suite.exit_code()
  print("usage: engineering_check.py [--self-test | --json]")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
