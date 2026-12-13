"""Hierarchical encoder that compresses long prompts into few soft tokens."""
from __future__ import annotations

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as error:  # pragma: no cover - optional until training
    torch = None
    nn = None
    F = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None


def _require_torch():
    if _IMPORT_ERROR is not None:
        raise ImportError(
            "photon_adapter encoder training requires torch; "
            f"import failed: {_IMPORT_ERROR}"
        ) from _IMPORT_ERROR


if nn is not None:

    class HierarchicalEncoder(nn.Module):
        """Multi-stage chunk compressor (ICAE-style) with recursive consistency.

        Default schedule compresses groups of ``group`` vectors per stage until
        at most ``soft_tokens`` states remain, then projects to soft prompts.
        """

        def __init__(
            self,
            width: int,
            soft_tokens: int = 16,
            rank: int = 64,
            group: int = 4,
            stages: int = 3,
            chunk: int = 64,
        ):
            _require_torch()
            super().__init__()
            if width < 1 or soft_tokens < 1 or rank < 1 or group < 2 or stages < 1:
                raise ValueError("invalid HierarchicalEncoder dimensions")
            self.width = width
            self.soft_tokens = soft_tokens
            self.rank = rank
            self.group = group
            self.stages = stages
            self.chunk = chunk
            self.stage_down = nn.ModuleList(
                [nn.Linear(group * width, rank, bias=False) for _ in range(stages)]
            )
            self.stage_up = nn.ModuleList(
                [nn.Linear(rank, width, bias=False) for _ in range(stages)]
            )
            self.salience = nn.ParameterList(
                [nn.Parameter(torch.zeros(width)) for _ in range(stages)]
            )
            self.pool_logits = nn.ParameterList(
                [nn.Parameter(torch.zeros(group)) for _ in range(stages)]
            )
            self.to_soft = nn.Linear(width, soft_tokens * width, bias=False)
            self.soft_bias = nn.Parameter(torch.zeros(soft_tokens, width))
            for up in self.stage_up:
                nn.init.zeros_(up.weight)
            nn.init.zeros_(self.to_soft.weight)

        @staticmethod
        def unit(x: "torch.Tensor") -> "torch.Tensor":
            x = x.float()
            return x * x.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()

        def _pad_groups(self, states: "torch.Tensor") -> "torch.Tensor":
            count = states.shape[-2]
            remainder = (-count) % self.group
            if remainder:
                states = F.pad(states, (0, 0, 0, remainder))
            return states

        def compress_stage(self, states: "torch.Tensor", stage: int) -> "torch.Tensor":
            """Compress consecutive groups of states into coarser parents."""
            states = self.unit(states)
            states = self._pad_groups(states)
            grouped = states.reshape(*states.shape[:-2], -1, self.group, self.width)
            logits = self.pool_logits[stage] + grouped @ self.salience[stage] / (self.width ** 0.5)
            pooled = (logits.softmax(-1).unsqueeze(-1) * grouped).sum(-2)
            flat = grouped.reshape(*grouped.shape[:-2], self.group * self.width)
            residual = self.stage_up[stage](F.silu(self.stage_down[stage](flat)))
            return self.unit(pooled + residual)

        def encode_chunks(self, token_embeds: "torch.Tensor") -> "torch.Tensor":
            """token_embeds: (batch, seq, width) → soft prompts (batch, soft_tokens, width)."""
            if token_embeds.ndim != 3:
                raise ValueError("token_embeds must be ranked (batch, seq, width)")
            batch, seq, width = token_embeds.shape
            if width != self.width:
                raise ValueError(f"expected width {self.width}, got {width}")
            pad = (-seq) % self.chunk
            if pad:
                token_embeds = F.pad(token_embeds, (0, 0, 0, pad))
            chunks = token_embeds.reshape(batch, -1, self.chunk, self.width).mean(-2)
            states = self.unit(chunks)
            for stage in range(self.stages):
                if states.shape[-2] <= self.soft_tokens:
                    break
                states = self.compress_stage(states, stage)
            # Mean-pool remaining coarse states, then expand to soft token slots.
            parent = states.mean(-2)
            soft = self.to_soft(parent).reshape(batch, self.soft_tokens, self.width)
            return self.unit(soft + self.soft_bias)

        def recursive_consistency(
            self, token_embeds: "torch.Tensor"
        ) -> "torch.Tensor":
            """Encourage stage-k(stage-k+1(x)) ≈ stage-k(x) on overlapping views."""
            if token_embeds.shape[1] < self.chunk * self.group:
                return token_embeds.new_zeros(())
            fine = self.encode_chunks(token_embeds)
            # Drop the last chunk-equivalent span and re-encode for a coarser view.
            trimmed = token_embeds[:, : max(self.chunk, token_embeds.shape[1] // 2), :]
            coarse = self.encode_chunks(trimmed)
            return F.mse_loss(fine, coarse)

else:  # pragma: no cover

    class HierarchicalEncoder:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()
