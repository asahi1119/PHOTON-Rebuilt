"""Researcher-style agent that orchestrates numerical simulations on HPC."""

from hpc_agent.config import HPCConfig, load_config
from hpc_agent.researcher import ResearcherAgent

__all__ = ["HPCConfig", "ResearcherAgent", "load_config"]
