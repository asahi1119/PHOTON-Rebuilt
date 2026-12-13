"""CLI: python -m hpc_agent run ..."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hpc_agent.config import load_config
from hpc_agent.researcher import run_agent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hpc_agent",
        description="Researcher agent that directs numerical simulations on HPC",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run autonomous experiment loop")
    run.add_argument("--config", type=Path, default=None)
    run.add_argument("--backend", choices=("mock", "slurm_ssh"), default=None)
    run.add_argument("--goal", type=str, default=None)
    run.add_argument("--steps", type=int, default=None)
    run.add_argument("--history", type=Path, default=None)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--output", type=Path, default=None)

    plan = sub.add_parser("plan", help="Print config + guardrails without submitting")
    plan.add_argument("--config", type=Path, default=None)
    plan.add_argument("--backend", choices=("mock", "slurm_ssh"), default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    overrides = {}
    if getattr(args, "backend", None):
        overrides["backend"] = args.backend
    if getattr(args, "goal", None):
        overrides["goal"] = args.goal
    if getattr(args, "steps", None) is not None:
        overrides["max_agent_steps"] = args.steps
    if getattr(args, "history", None) is not None:
        overrides["history_path"] = str(args.history)
    if getattr(args, "dry_run", False):
        overrides["dry_run"] = True

    config = load_config(getattr(args, "config", None), **overrides)

    if args.command == "plan":
        print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if config.backend == "slurm_ssh" and not config.guardrails.dry_run:
        parser.error("live Slurm submission is disabled in this experimental release; use --dry-run")

    report = run_agent(config)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0 if not report.get("stopped_reason") or report.get("best") else 1


if __name__ == "__main__":
    raise SystemExit(main())
