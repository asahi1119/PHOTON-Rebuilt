"""Researcher agent: hypothesize → plan → submit via backend → interpret → next."""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hpc_agent.backends import JobSpec, JobState, build_backend
from hpc_agent.config import HPCConfig
from hpc_agent.guardrails import GuardrailError, Guardrails
from hpc_agent.history import TrialHistory, TrialRecord


@dataclass
class AgentStepResult:
    step: int
    hypothesis: str
    parameters: dict[str, Any]
    metrics: dict[str, float]
    job_id: str
    ok: bool
    stopped: bool = False
    reason: str = ""


class ResearcherAgent:
    """Autonomous experimentation loop over an HPC backend.

    Decision policy (compute-poor default):
    - Start near mid-range of [param_low, param_high]
    - After each residual observation, take a 1D golden-section / ternary step
    - Keep full trial history for long-context (PHOTON) consumers
    """

    def __init__(self, config: HPCConfig):
        self.config = config
        self.guardrails = Guardrails(config.guardrails)
        self.backend = build_backend(config.backend, config)
        self.history = TrialHistory(Path(config.history_path))
        self.rng = random.Random(config.seed)

    def hypothesize(self, step: int) -> tuple[str, dict[str, Any]]:
        low, high = self.config.param_low, self.config.param_high
        best = self.history.best("residual", minimize=True)
        if best is None:
            k = 0.5 * (low + high)
            return (
                f"Initial probe at midpoint of [{low}, {high}] for goal: {self.config.goal}",
                {"k": k, "target": (1 + math.sqrt(5)) / 2},
            )
        # Ternary-search style: shrink bracket toward better residual.
        k_best = float(best.parameters.get("k", 0.5 * (low + high)))
        span = max(1e-3, (high - low) / (2 + step))
        # Alternate left/right probes with light jitter.
        direction = -1.0 if step % 2 == 0 else 1.0
        k = min(high, max(low, k_best + direction * span * (0.5 + 0.2 * self.rng.random())))
        hyp = (
            f"Given best residual={best.metrics.get('residual'):.6g} at k={k_best:.6g}, "
            f"probe k={k:.6g} (span={span:.4g}) toward lower residual."
        )
        return hyp, {"k": k, "target": float(best.parameters.get("target", (1 + math.sqrt(5)) / 2))}

    def plan_job(self, step: int, hypothesis: str, parameters: dict[str, Any]) -> JobSpec:
        template = "toy_ode" if self.config.backend == "mock" else "generic_sbatch"
        self.guardrails.check_template(template)
        wall = min(10, self.config.guardrails.max_walltime_minutes)
        return JobSpec(
            name=f"hpc-agent-{step}",
            template=template,
            parameters=parameters,
            nodes=1,
            walltime_minutes=wall,
            output_dir=f"run-{step}",
            command="",
            script_body=(
                "# Site-specific: call your FEM/CFD/weather binary here.\n"
                "# Example: ./solve_ode --params params.json --out metrics.json\n"
                if template == "generic_sbatch"
                else ""
            ),
        )

    def interpret(self, metrics: dict[str, float], parameters: dict[str, Any]) -> str:
        residual = metrics.get("residual")
        if residual is None:
            return "No residual metric; check solver output contract (metrics.json)."
        best = self.history.best("residual", minimize=True)
        if best is None:
            return f"First residual={residual:.6g} at k={parameters.get('k')}"
        prev = best.metrics.get("residual", residual)
        delta = prev - residual
        if delta > 0:
            return f"Improved residual {prev:.6g} → {residual:.6g} (Δ={delta:.6g})"
        return f"No improvement ({residual:.6g} vs best {prev:.6g}); continue search."

    def run(self, steps: int | None = None) -> dict:
        n = steps if steps is not None else self.config.max_agent_steps
        results: list[AgentStepResult] = []
        stopped_reason = ""
        for step in range(1, n + 1):
            try:
                hypothesis, parameters = self.hypothesize(step)
                spec = self.plan_job(step, hypothesis, parameters)
                if self.config.guardrails.dry_run and self.config.backend == "slurm_ssh":
                    cost = self.guardrails.check_submit(
                        nodes=spec.nodes, walltime_minutes=spec.walltime_minutes,
                    )
                    handle = self.backend.submit(spec)
                    self.guardrails.on_submit(cost)
                    self.guardrails.on_finish(success=True)
                    note = "dry-run: sbatch rendered, not executed"
                    self.history.append(TrialRecord(
                        step=step, hypothesis=hypothesis, parameters=parameters,
                        metrics={}, job_id=handle.job_id, ok=True, notes=note,
                    ))
                    results.append(AgentStepResult(
                        step=step, hypothesis=hypothesis, parameters=parameters,
                        metrics={}, job_id=handle.job_id, ok=True, reason=note,
                    ))
                    continue

                cost = self.guardrails.check_submit(
                    nodes=spec.nodes, walltime_minutes=spec.walltime_minutes,
                )
                handle = self.backend.submit(spec)
                self.guardrails.on_submit(cost)
                result = self.backend.wait(handle)
                ok = result.ok or result.state == JobState.DRY_RUN
                self.guardrails.on_finish(success=ok)
                notes = self.interpret(result.metrics, parameters) if ok else result.stderr
                self.history.append(TrialRecord(
                    step=step,
                    hypothesis=hypothesis,
                    parameters=parameters,
                    metrics=result.metrics,
                    job_id=result.handle.job_id,
                    ok=ok,
                    notes=notes,
                    extras={"state": result.state.value},
                ))
                results.append(AgentStepResult(
                    step=step,
                    hypothesis=hypothesis,
                    parameters=parameters,
                    metrics=result.metrics,
                    job_id=result.handle.job_id,
                    ok=ok,
                    reason=notes,
                ))
                if not ok:
                    stopped_reason = notes or "job failed"
                    break
            except GuardrailError as error:
                stopped_reason = str(error)
                results.append(AgentStepResult(
                    step=step, hypothesis="", parameters={}, metrics={},
                    job_id="", ok=False, stopped=True, reason=stopped_reason,
                ))
                break

        best = self.history.best("residual", minimize=True)
        report = {
            "goal": self.config.goal,
            "backend": self.config.backend,
            "steps_run": len(results),
            "stopped_reason": stopped_reason,
            "budget": self.guardrails.snapshot(),
            "best": None if best is None else {
                "step": best.step,
                "parameters": best.parameters,
                "metrics": best.metrics,
                "hypothesis": best.hypothesis,
            },
            "history_summary": self.history.summary(),
            "history_path": str(self.history.path),
            "results": [
                {
                    "step": r.step,
                    "hypothesis": r.hypothesis,
                    "parameters": r.parameters,
                    "metrics": r.metrics,
                    "job_id": r.job_id,
                    "ok": r.ok,
                    "reason": r.reason,
                    "stopped": r.stopped,
                }
                for r in results
            ],
        }
        return report


def run_agent(config: HPCConfig) -> dict:
    return ResearcherAgent(config).run()
