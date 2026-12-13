"""Staged distillation curriculum (ICAE + OpenPHOTON-inspired).

S1 Hidden matching   — soft tokens align to frozen teacher hidden states
S2 Reconstruction    — ICAE autoencoding over prompt spans
S3 LM / KL distill   — response NTP (+ optional teacher KL) with soft prompts

Recommended compression ratio ≈ 4× (ICAE sweet spot). Extreme ratios (>8×)
need stronger pretraining; 500xCompressor-style KV injection is Phase-3+.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class StageSpec:
    name: str
    steps: int
    lr: float
    hidden_weight: float = 0.0
    icae_weight: float = 0.0
    recon_mse_weight: float = 0.0
    ntp_weight: float = 0.0
    kl_weight: float = 0.0
    consistency_weight: float = 0.0
    icae_span: int = 128


@dataclass(frozen=True)
class Curriculum:
    stages: tuple[StageSpec, ...]
    target_compression_ratio: float = 4.0
    injector: str = "soft_prompt"
    notes: str = (
        "Encoder-only on a frozen GGUF backbone. Soft Prompt is the default "
        "injector (ICAE memory slots). Cross-Attention and decoder LoRA are optional."
    )

    def to_dict(self) -> dict:
        return {
            "target_compression_ratio": self.target_compression_ratio,
            "injector": self.injector,
            "notes": self.notes,
            "stages": [asdict(stage) for stage in self.stages],
        }


def default_curriculum(
    s1_steps: int = 200,
    s2_steps: int = 400,
    s3_steps: int = 400,
    lr: float = 2e-4,
    icae_span: int = 128,
) -> Curriculum:
    """OpenPHOTON-like staging with ICAE reconstruction emphasis in S2."""
    return Curriculum(
        stages=(
            StageSpec(
                name="S1_hidden_match",
                steps=s1_steps,
                lr=lr,
                hidden_weight=1.0,
                consistency_weight=0.05,
                icae_span=icae_span,
            ),
            StageSpec(
                name="S2_reconstruction",
                steps=s2_steps,
                lr=lr,
                hidden_weight=0.25,
                icae_weight=1.0,
                recon_mse_weight=0.1,
                consistency_weight=0.05,
                icae_span=icae_span,
            ),
            StageSpec(
                name="S3_lm_kl",
                steps=s3_steps,
                lr=lr * 0.5,
                icae_weight=0.35,
                recon_mse_weight=0.05,
                ntp_weight=1.0,
                kl_weight=0.25,
                consistency_weight=0.02,
                icae_span=icae_span,
            ),
        ),
        target_compression_ratio=4.0,
        injector="soft_prompt",
    )


def recommend_soft_tokens(prompt_tokens: int, ratio: float = 4.0,
                          minimum: int = 16, maximum: int = 256) -> dict:
    """Map prompt length to memory-slot count near the ICAE ~4× sweet spot."""
    if prompt_tokens < 1:
        raise ValueError("prompt_tokens must be positive")
    if ratio < 1:
        raise ValueError("compression ratio must be >= 1")
    ideal = max(minimum, min(maximum, int((prompt_tokens + ratio - 1) // ratio)))
    actual_ratio = prompt_tokens / ideal
    return {
        "prompt_tokens": prompt_tokens,
        "target_ratio": ratio,
        "soft_tokens": ideal,
        "actual_ratio": actual_ratio,
        "warning": (
            None if actual_ratio <= 8
            else "compression >8×; expect detail loss without strong AE pretraining"
        ),
    }


def icae_p0_curriculum(
    ae_steps: int = 400,
    qa_steps: int = 400,
    lr: float = 2e-4,
) -> Curriculum:
    """Paper-faithful P0: full AE pretrain → isolated QA (no raw document at decode)."""
    return Curriculum(
        stages=(
            StageSpec(
                name="P0_full_ae",
                steps=ae_steps,
                lr=lr,
                icae_weight=1.0,  # reused as AE CE weight in train_icae
            ),
            StageSpec(
                name="P0_isolated_qa",
                steps=qa_steps,
                lr=lr * 0.5,
                ntp_weight=1.0,
                kl_weight=0.25,
                icae_weight=0.15,  # keep a little AE so slots stay informative
            ),
        ),
        target_compression_ratio=4.0,
        injector="icae_memory_slots",
        notes=(
            "ICAE P0: LoRA encoder + memory tokens; full AE with [AE]; "
            "Gisting-style isolated QA (document blocked from decoder)."
        ),
    )


def paper_refs() -> list[dict]:
    return [
        {
            "name": "ICAE",
            "venue": "ICLR 2024",
            "takeaway": "Freeze LLM; train encoder (+LoRA) memory slots with AE + LM",
        },
        {
            "name": "500xCompressor",
            "venue": "ACL 2025",
            "takeaway": "KV-conditioned injection keeps more signal at extreme ratios",
        },
        {
            "name": "Gisting",
            "venue": "NeurIPS 2023",
            "takeaway": "Mask so later tokens cannot attend to the raw prompt—only to gist/memory",
        },
        {
            "name": "OpenPHOTON staged distillation",
            "venue": "community (nj-1015)",
            "takeaway": "S1 hidden match → S2 recon → S3 logit/KL without joint PHOTON training",
        },
    ]
