# photon_adapter

Encoder-only PHOTON-Adapter training with an ICAE / OpenPHOTON-inspired curriculum.
The GGUF backbone stays frozen and byte-identical.

See [PHOTON-ADAPTER.md](../PHOTON-ADAPTER.md).

## ICAE P0 (recommended)

Paper-faithful path: LoRA encoder + memory tokens, full AE with `[AE]`, then Gisting-style isolated QA (document blocked).

```sh
python data/make_corpus.py
python -m photon_adapter.train_icae \
  --train data/train.jsonl --validation data/val.jsonl \
  --gguf models/qwen2.5-0.5b-instruct-fp16.gguf \
  --output .photon/adapter-icae-soft128-fact.pt \
  --device cuda --dtype float16 --soft-tokens 128 \
  --ae-steps 250 --qa-steps 350 --lora-rank 8 \
  --ae-fact-bias 0.75 --fact-ae-weight 0.6 --select-by greedy_fact
```

`--ae-fact-bias` / `--fact-ae-weight` は `fact_lines` を優先再構成し、greedy digit/field 想起を押し上げるためのローカル向け設定です。

```sh
# 低 LR で fact チェックポイントから継続
python -m photon_adapter.train_icae ... --init-adapter .photon/adapter-icae-soft128-fact.pt --lr 5e-5

# KV 注入試作（500xCompressor 風: 文書 KV を落とし memory のみ残す）
python -m photon_adapter.train_icae ... --inject kv --init-adapter .photon/adapter-icae-soft128-fact.pt
```

| Stage | Protocol |
| --- | --- |
| P0_full_ae | `memory+[AE]` → reconstruct document |
| P0_isolated_qa | `memory+[QA]+question` → answer (no raw document) |

## Legacy staged trainer

```sh
python -m photon_adapter.train_staged ...
```

| Stage | Loss focus |
| --- | --- |
| S1 | Hidden-state matching |
| S2 | Span reconstruction |
| S3 | Response NTP + teacher KL |

## Recipe sweep (greedy fact first)

Rank soft-token counts by **isolated greedy fact recall**, not NTP loss:

```sh
python -m photon_adapter.recipe_sweep \
  --train data/train.jsonl --validation data/val.jsonl \
  --gguf models/qwen2.5-0.5b-instruct-fp16.gguf \
  --outdir .photon/sweep-greedy \
  --soft-tokens 64 128 256 \
  --ae-steps 80 --qa-steps 80 --device cuda
```

Writes `.photon/sweep-greedy/recipe.json` (ranked) and copies the winner to `adapter-best.pt`.
`train_icae` defaults to `--select-by greedy_fact` during isolated QA.

## Diagnostics

```sh
python tests/adapter_bench.py \
  --gguf models/qwen2.5-0.5b-instruct-fp16.gguf \
  --adapter .photon/adapter-icae-p0.pt \
  --validation data/val.jsonl --device cuda --limit 8
```

Compares trained memory vs **zero-summary** on greedy fact `primary_score` / EM / digit EM / field EM.

## Single-loop trainer (legacy)

```sh
python -m photon_adapter.train_encoder ... --icae-weight 1.0 --steps 1000
```

## Phase 3

`lora.py` holds a declarative LoRA plan only. KV-injection (500xCompressor-style) is not implemented yet.
