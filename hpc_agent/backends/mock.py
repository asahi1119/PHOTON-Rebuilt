"""In-process backend that runs allowed local simulators (no SSH)."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

from hpc_agent.backends.base import Backend, JobHandle, JobResult, JobSpec, JobState
from hpc_agent.sims.toy_ode import run_toy_ode


class MockBackend(Backend):
    def __init__(self, seed: int = 0, workdir: str | Path = ".photon/hpc_mock_jobs"):
        self.seed = seed
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._ids = itertools.count(1)
        self._store: dict[str, JobResult] = {}

    def submit(self, spec: JobSpec) -> JobHandle:
        job_id = f"mock-{next(self._ids)}"
        out = self.workdir / job_id
        out.mkdir(parents=True, exist_ok=True)
        handle = JobHandle(job_id=job_id, spec=spec, state=JobState.RUNNING, remote_path=str(out))
        if spec.template == "toy_ode":
            metrics = run_toy_ode(spec.parameters, seed=self.seed)
            state = JobState.COMPLETED
            stdout = json.dumps(metrics)
            stderr = ""
        else:
            metrics = {}
            state = JobState.FAILED
            stdout = ""
            stderr = f"mock backend cannot run template={spec.template}"
        result = JobResult(
            handle=handle,
            state=state,
            metrics={k: float(v) for k, v in metrics.items()},
            stdout=stdout,
            stderr=stderr,
            artifacts={"metrics.json": str(out / "metrics.json")},
        )
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        (out / "spec.json").write_text(
            json.dumps({"name": spec.name, "template": spec.template, "parameters": spec.parameters}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        handle.state = state
        result.handle = handle
        self._store[job_id] = result
        return handle

    def poll(self, handle: JobHandle) -> JobHandle:
        stored = self._store.get(handle.job_id)
        if stored:
            handle.state = stored.state
        return handle

    def collect(self, handle: JobHandle) -> JobResult:
        if handle.job_id not in self._store:
            return JobResult(handle=handle, state=JobState.FAILED, stderr="unknown job")
        return self._store[handle.job_id]

    def cancel(self, handle: JobHandle) -> JobHandle:
        handle.state = JobState.CANCELLED
        if handle.job_id in self._store:
            self._store[handle.job_id].state = JobState.CANCELLED
            self._store[handle.job_id].handle.state = JobState.CANCELLED
        return handle
