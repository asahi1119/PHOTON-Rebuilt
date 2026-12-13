"""Offline tests for HPC researcher agent, guardrails, and mock backend."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hpc_agent.backends.base import JobSpec
from hpc_agent.backends.mock import MockBackend
from hpc_agent.backends.slurm_ssh import SlurmSSHBackend
from hpc_agent.config import HPCConfig, GuardrailConfig, SSHConfig, load_config
from hpc_agent.guardrails import GuardrailError, Guardrails
from hpc_agent.researcher import ResearcherAgent
from hpc_agent.sims.toy_ode import run_toy_ode
from hpc_agent.__main__ import main as cli_main


def test_toy_ode_minimum_near_phi():
    mid = run_toy_ode({"k": 1.618})
    far = run_toy_ode({"k": 4.0})
    assert mid["residual"] < far["residual"]


def test_guardrails_block_over_budget():
    g = Guardrails(GuardrailConfig(max_jobs=1, max_node_hours=1.0, max_walltime_minutes=60))
    cost = g.check_submit(nodes=1, walltime_minutes=30)
    g.on_submit(cost)
    try:
        g.check_submit(nodes=1, walltime_minutes=30)
        assert False, "expected GuardrailError"
    except GuardrailError:
        pass
    # Node-hour ceiling
    g2 = Guardrails(GuardrailConfig(max_jobs=10, max_node_hours=0.01, max_walltime_minutes=60))
    try:
        g2.check_submit(nodes=1, walltime_minutes=5)
        assert False, "expected node-hour GuardrailError"
    except GuardrailError:
        pass


def test_mock_agent_improves_or_finds_best(tmp_path: Path | None = None):
    folder = Path(tempfile.mkdtemp()) if tmp_path is None else tmp_path
    history = folder / "hist.jsonl"
    cfg = HPCConfig(
        backend="mock",
        goal="minimize residual",
        max_agent_steps=6,
        history_path=str(history),
        param_low=0.5,
        param_high=3.0,
        seed=1,
        guardrails=GuardrailConfig(max_jobs=10, max_concurrent_jobs=2, max_node_hours=1.0),
    )
    report = ResearcherAgent(cfg).run()
    assert report["best"] is not None
    assert report["best"]["metrics"]["residual"] < 1.0
    assert history.is_file()
    assert "trials=" in report["history_summary"]


def test_slurm_dry_run_renders_script(tmp_path: Path | None = None):
    folder = Path(tempfile.mkdtemp()) if tmp_path is None else tmp_path
    backend = SlurmSSHBackend(
        SSHConfig(host="example", user="u", remote_workdir="~/jobs"),
        dry_run=True,
        local_staging=str(folder / "stage"),
    )
    handle = backend.submit(JobSpec(
        name="demo",
        template="generic_sbatch",
        parameters={"k": 1.2},
        script_body="./solve --params params.json",
    ))
    assert handle.state.value == "DRY_RUN"
    result = backend.collect(handle)
    assert "#SBATCH" in result.stdout
    assert "params.json" in result.stdout


def test_cli_mock_and_example_config():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        out = root / "report.json"
        hist = root / "h.jsonl"
        code = cli_main([
            "run", "--backend", "mock", "--steps", "3",
            "--history", str(hist), "--output", str(out),
        ])
        assert code == 0
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["backend"] == "mock"
        assert report["best"] is not None

    example = ROOT / "configs" / "hpc.example.json"
    cfg = load_config(example)
    assert cfg.backend == "slurm_ssh"
    assert cfg.guardrails.dry_run is True
