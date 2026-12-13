"""Compute-budget and safety gates for HPC agent actions."""
from __future__ import annotations

from dataclasses import dataclass, field

from hpc_agent.config import GuardrailConfig


class GuardrailError(RuntimeError):
    """Raised when an action would violate policy."""


@dataclass
class BudgetLedger:
    jobs_submitted: int = 0
    jobs_running: int = 0
    node_hours_used: float = 0.0
    consecutive_failures: int = 0
    events: list[str] = field(default_factory=list)

    def record(self, message: str) -> None:
        self.events.append(message)


class Guardrails:
    def __init__(self, config: GuardrailConfig):
        self.config = config
        self.ledger = BudgetLedger()

    def check_template(self, template: str) -> None:
        if template not in self.config.allowed_templates:
            raise GuardrailError(
                f"template '{template}' not in allowlist {self.config.allowed_templates}"
            )

    def check_submit(self, *, nodes: int, walltime_minutes: int) -> float:
        if self.ledger.jobs_submitted >= self.config.max_jobs:
            raise GuardrailError(
                f"max_jobs={self.config.max_jobs} reached "
                f"(submitted={self.ledger.jobs_submitted})"
            )
        if self.ledger.jobs_running >= self.config.max_concurrent_jobs:
            raise GuardrailError(
                f"max_concurrent_jobs={self.config.max_concurrent_jobs} reached"
            )
        if walltime_minutes > self.config.max_walltime_minutes:
            raise GuardrailError(
                f"walltime {walltime_minutes}m exceeds "
                f"max_walltime_minutes={self.config.max_walltime_minutes}"
            )
        cost = max(nodes, 1) * (walltime_minutes / 60.0)
        if self.ledger.node_hours_used + cost > self.config.max_node_hours:
            raise GuardrailError(
                f"node-hour budget exceeded: used={self.ledger.node_hours_used:.3f} "
                f"+ request={cost:.3f} > max={self.config.max_node_hours}"
            )
        return cost

    def on_submit(self, cost: float) -> None:
        self.ledger.jobs_submitted += 1
        self.ledger.jobs_running += 1
        self.ledger.node_hours_used += cost
        self.ledger.record(f"submit cost_h={cost:.3f}")

    def on_finish(self, *, success: bool) -> None:
        self.ledger.jobs_running = max(0, self.ledger.jobs_running - 1)
        if success:
            self.ledger.consecutive_failures = 0
            self.ledger.record("finish ok")
        else:
            self.ledger.consecutive_failures += 1
            self.ledger.record("finish fail")
            if self.ledger.consecutive_failures >= self.config.max_consecutive_failures:
                raise GuardrailError(
                    f"stopped after {self.ledger.consecutive_failures} consecutive failures"
                )

    def snapshot(self) -> dict:
        return {
            "jobs_submitted": self.ledger.jobs_submitted,
            "jobs_running": self.ledger.jobs_running,
            "node_hours_used": self.ledger.node_hours_used,
            "consecutive_failures": self.ledger.consecutive_failures,
            "dry_run": self.config.dry_run,
            "limits": {
                "max_jobs": self.config.max_jobs,
                "max_concurrent_jobs": self.config.max_concurrent_jobs,
                "max_node_hours": self.config.max_node_hours,
                "max_walltime_minutes": self.config.max_walltime_minutes,
            },
        }
