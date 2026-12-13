"""Offline tests for curriculum, metrics, and staged dry-run."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from photon_adapter.curriculum import (
    default_curriculum,
    icae_p0_curriculum,
    paper_refs,
    recommend_soft_tokens,
)
from photon_adapter.kv_cache import keep_last_kv
from photon_adapter.metrics import (
    digit_em,
    exact_match,
    fact_recall_scores,
    field_em,
    rank_recipes,
    token_f1,
)
from photon_adapter.train_icae import main as icae_main
from photon_adapter.train_staged import main as staged_main


def test_curriculum_and_metrics():
    cur = default_curriculum()
    assert [s.name for s in cur.stages] == [
        "S1_hidden_match", "S2_reconstruction", "S3_lm_kl",
    ]
    p0 = icae_p0_curriculum()
    assert [s.name for s in p0.stages] == ["P0_full_ae", "P0_isolated_qa"]
    assert any(ref["name"] == "Gisting" for ref in paper_refs())
    rec = recommend_soft_tokens(1024, ratio=4.0)
    assert rec["soft_tokens"] == 256  # capped
    rec2 = recommend_soft_tokens(256, ratio=4.0, maximum=256)
    assert rec2["soft_tokens"] == 64
    assert exact_match("ABC", "abc") == 1.0
    assert token_f1("code 101 agent rin", "code 101 agent rin") == 1.0
    fields = field_em(
        "CODE=101; AGENT=Rin; CITY=Kyoto; DAY=5",
        "CODE=101; AGENT=Rin; CITY=Kyoto; DAY=5",
    )
    assert fields["full_em"] == 1.0 and fields["field_em_mean"] == 1.0
    assert digit_em("the code is 203", "203") == 1.0
    bundle = fact_recall_scores("CODE=101; AGENT=Rin", "CODE=101; AGENT=Rin; CITY=Kyoto; DAY=5")
    assert bundle["primary_score"] > 0
    ranked = rank_recipes([
        {"tag": "a", "primary_score": 0.1},
        {"tag": "b", "primary_score": 0.5},
    ])
    assert ranked[0]["tag"] == "b"
    # keep_last_kv shape smoke (CPU fake tensors)
    import torch
    fake = ((torch.zeros(1, 2, 10, 4), torch.zeros(1, 2, 10, 4)),)
    trimmed = keep_last_kv(fake, 3)
    if hasattr(trimmed, "get_seq_length"):
        assert trimmed.get_seq_length() == 3
    elif hasattr(trimmed, "to_legacy_cache"):
        legacy = trimmed.to_legacy_cache()
        assert legacy[0][0].shape[-2] == 3
    else:
        assert trimmed[0][0].shape[-2] == 3


def test_staged_dry_run():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        train = root / "train.jsonl"
        val = root / "val.jsonl"
        train.write_text(
            json.dumps({"prompt": "p1 " * 40, "response": "a1"}) + "\n"
            + json.dumps({"prompt": "p2 " * 40, "response": "a2"}) + "\n",
            encoding="utf-8",
        )
        val.write_text(json.dumps({"prompt": "p3 " * 40, "response": "a3"}) + "\n", encoding="utf-8")
        out = root / "adapter-staged.pt"
        code = staged_main([
            "--train", str(train), "--validation", str(val),
            "--gguf", str(root / "missing.gguf"),
            "--output", str(out), "--dry-run",
        ])
        assert code == 0
        plan = json.loads(out.with_suffix(".plan.json").read_text(encoding="utf-8"))
        assert plan["mode"] == "staged_encoder"
        assert len(plan["curriculum"]["stages"]) == 3


def test_icae_dry_run():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        train = root / "train.jsonl"
        val = root / "val.jsonl"
        train.write_text(
            json.dumps({"document": "doc1 " * 40, "question": "q1?", "response": "a1"}) + "\n"
            + json.dumps({"document": "doc2 " * 40, "question": "q2?", "response": "a2"}) + "\n",
            encoding="utf-8",
        )
        val.write_text(
            json.dumps({"document": "doc3 " * 40, "question": "q3?", "response": "a3"}) + "\n",
            encoding="utf-8",
        )
        out = root / "adapter-icae.pt"
        code = icae_main([
            "--train", str(train), "--validation", str(val),
            "--gguf", str(root / "missing.gguf"),
            "--output", str(out), "--dry-run",
        ])
        assert code == 0
        plan = json.loads(out.with_suffix(".plan.json").read_text(encoding="utf-8"))
        assert plan["mode"] == "icae_p0"


def main():
    test_curriculum_and_metrics()
    test_staged_dry_run()
    test_icae_dry_run()
    print("test_curriculum: ok")


if __name__ == "__main__":
    main()
