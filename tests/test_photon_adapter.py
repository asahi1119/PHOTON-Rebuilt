"""Offline checks for the PHOTON-Adapter scaffold (no GGUF required)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from photon_adapter.data import load_jsonl, split_prompt_sets
from photon_adapter.lora import LoRAConfig, describe_phase3, save_plan
from photon_adapter.train_encoder import main as train_main


def test_jsonl_and_lora_plan():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        train = root / "train.jsonl"
        val = root / "val.jsonl"
        train.write_text(
            json.dumps({"prompt": "p1 long context", "response": "a1"}) + "\n"
            + json.dumps({"prompt": "p2 long context", "response": "a2"}) + "\n",
            encoding="utf-8",
        )
        val.write_text(
            json.dumps({"prompt": "p3 holdout", "response": "a3"}) + "\n",
            encoding="utf-8",
        )
        rows_t, rows_v = load_jsonl(train), load_jsonl(val)
        split_prompt_sets(rows_t, rows_v)
        plan = describe_phase3(LoRAConfig(rank=8))
        assert plan["phase"] == 3 and plan["rank"] == 8
        out = save_plan(root / "lora-plan.json")
        assert json.loads(out.read_text(encoding="utf-8"))["status"] == "stub"

        plan_path = root / "adapter-plan.json"
        code = train_main([
            "--train", str(train), "--validation", str(val),
            "--gguf", str(root / "missing.gguf"),
            "--output", str(plan_path), "--dry-run", "--steps", "10",
        ])
        assert code == 0
        payload = json.loads(plan_path.read_text(encoding="utf-8"))
        assert payload["mode"] == "encoder_only"
        assert payload["train_examples"] == 2
        assert payload["backbone"] == "frozen"


def test_encoder_shapes_if_torch():
    try:
        import torch
    except ImportError:
        print("torch not installed; skipping encoder shape test")
        return
    from photon_adapter.encoder import HierarchicalEncoder
    from photon_adapter.injector import ConditionInjector

    width, soft = 32, 8
    encoder = HierarchicalEncoder(width, soft_tokens=soft, rank=8, group=4, stages=3, chunk=16)
    soft_prompt = encoder.encode_chunks(torch.randn(2, 128, width))
    assert soft_prompt.shape == (2, soft, width)
    for kind in ("soft_prompt", "cross_attention"):
        injector = ConditionInjector(width, soft_tokens=soft, kind=kind)
        live = torch.randn(2, 24, width)
        out = injector(soft_prompt, live)
        if kind == "soft_prompt":
            assert out.shape == (2, soft + 24, width)
        else:
            assert out.shape == live.shape
    loss = encoder.recursive_consistency(torch.randn(1, 256, width))
    assert torch.isfinite(loss)


def main():
    test_jsonl_and_lora_plan()
    test_encoder_shapes_if_torch()
    print("test_photon_adapter: ok")


if __name__ == "__main__":
    main()
