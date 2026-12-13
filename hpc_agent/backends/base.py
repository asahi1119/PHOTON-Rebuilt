"""Backend interface for submitting and monitoring HPC jobs."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class JobState(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    DRY_RUN = "DRY_RUN"
    UNVERIFIED = "UNVERIFIED"


@dataclass
class JobSpec:
    name: str
    template: str
    parameters: dict[str, Any]
    nodes: int = 1
    walltime_minutes: int = 10
    output_dir: str = ""
    command: str = ""
    script_body: str = ""


@dataclass
class JobHandle:
    job_id: str
    spec: JobSpec
    state: JobState = JobState.PENDING
    remote_path: str = ""


@dataclass
class JobResult:
    handle: JobHandle
    state: JobState
    metrics: dict[str, float] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""
    artifacts: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.state == JobState.COMPLETED


class Backend(ABC):
    @abstractmethod
    def submit(self, spec: JobSpec) -> JobHandle:
        ...

    @abstractmethod
    def poll(self, handle: JobHandle) -> JobHandle:
        ...

    @abstractmethod
    def collect(self, handle: JobHandle) -> JobResult:
        ...

    @abstractmethod
    def cancel(self, handle: JobHandle) -> JobHandle:
        ...

    def wait(self, handle: JobHandle, poll_seconds: float = 0.05) -> JobResult:
        import time

        current = handle
        while current.state in {JobState.PENDING, JobState.RUNNING}:
            time.sleep(poll_seconds)
            current = self.poll(current)
        return self.collect(current)
