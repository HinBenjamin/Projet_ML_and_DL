from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from amr.config import GateConfig

# (metric key, direction, GateConfig attribute). Bounds are inclusive.
_RULES: tuple[tuple[str, str, str], ...] = (
    ("pr_auc", "min", "min_pr_auc_cv"),
    ("brier", "max", "max_brier_calibrated_cv"),
    ("recall", "min", "min_recall_cv"),
)


@dataclass(frozen=True)
class GateCheck:
    name: str
    value: float
    bound: float
    direction: str
    passed: bool
    reason: str


@dataclass(frozen=True)
class GateResult:
    passed: bool
    checks: tuple[GateCheck, ...]

    @property
    def failures(self) -> tuple[GateCheck, ...]:
        return tuple(check for check in self.checks if not check.passed)

    def summary(self) -> str:
        return "\n".join(check.reason for check in self.checks)


def evaluate_gate(cv_metrics: Mapping[str, float], gate: GateConfig) -> GateResult:
    """Decide whether cross-validated metrics clear the promotion gate.

    cv_metrics must come from cross-validation on the train split. Feeding test
    metrics here would turn the gate into test-set selection.
    """
    checks: list[GateCheck] = []
    for name, direction, attribute in _RULES:
        if name not in cv_metrics:
            raise KeyError(f"cv_metrics is missing required metric {name!r}")
        value = float(cv_metrics[name])
        bound = float(getattr(gate, attribute))
        operator = ">=" if direction == "min" else "<="
        # NaN compares false either way, so a missing measurement never passes.
        passed = value >= bound if direction == "min" else value <= bound
        verdict = "PASS" if passed else "FAIL"
        checks.append(
            GateCheck(
                name=name,
                value=value,
                bound=bound,
                direction=direction,
                passed=passed,
                reason=f"{verdict} {name}: {value:.4f} {operator} {bound:.4f}"
                if passed
                else f"{verdict} {name}: {value:.4f} is not {operator} {bound:.4f}",
            )
        )
    return GateResult(passed=all(check.passed for check in checks), checks=tuple(checks))
