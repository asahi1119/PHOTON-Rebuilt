# PHOTON-Adapter（v2 再設計）

> **α1.2.2:** This optional research tool is separate from normal `.photon` conversion and inference. The release does not change existing calibration defaults. Long-context gains and Inkling GGUF support in the adapter are unverified.

現状の最大の問題は、「凍結したベースモデルに、ほとんど学習していない要約ベクトルを渡しても内容が届かない」点です。
関連論文・コミュニティ事例を踏まえ、**既存モデルをできるだけ壊さず、要約側（Encoder）をモデルごとに本格学習させる**方向で再設計します。

これは「論文の構造を無理やり乗せた不完全実装」ではなく、**論文のアイデアを別の学習戦略（Encoder-only / 段階蒸留）で実用に近づける**試みです。チャンク跨ぎの情報損失は、Encoder を ICAE 系で学習することで緩和を目指します。

## 参照した知見

| 手法 | 特徴 | Rebuilt への適用 |
| --- | --- | --- |
| **ICAE (ICLR 2024)** | 凍結 LLM + Encoder（memory slots）を AE + LM で学習。約4倍圧縮がスイートスポット | **本命**。`train_staged.py` の S2/S3 |
| **500xCompressor (ACL 2025)** | 超高圧縮でも KV 注入が強い | 中期。現状は Soft Prompt。KV 注入は将来 |
| **OpenPHOTON 段階蒸留** | S1 隠れ状態 → S2 再構成 → S3 Logit/KL | **採用**。`photon_adapter/curriculum.py` |
| Soft Prompt / Memory Slots | 凍結 LLM が読める埋め込みを学習 | **既定の注入** |
| Cross-Attention | クエリが圧縮文脈に直接注目 | オプション（Torch 実験済、C++ 未配線） |
| 軽量 Decoder LoRA | 生成側を最小限調整 | Phase 3 スタブ |

### 共通教訓

1. **事前学習（再構成）が重要** — 極小校正だけでは不十分
2. **圧縮比と品質のトレードオフ** — 目安は約 **4×**（極端な圧縮は詳細を失う）
3. **診断を標準化** — 要約ゼロ比較・再構成 EM/F1・長文 QA
4. **段階的アプローチが現実的** — Encoder AE+LM → Soft Prompt → 必要なら LoRA

## アーキテクチャ

```
テキスト[長文プロンプト]
      ↓
┌─────────────────────────────┐
│  Hierarchical Encoder       │  ← モデルごとに本格学習（本命）
│  Chunk → Coarse → Memory    │
│  目標圧縮比 ≈ 4×            │
└─────────────────────────────┘
      ↓ soft tokens / memory slots
┌─────────────────────────────┐
│  Soft Prompt Injector       │  ← 既定（単純連結から脱却）
│  (optional Cross-Attention) │
└─────────────────────────────┘
      ↓
┌─────────────────────────────┐
│  Frozen Base LLM (GGUF)     │  ← バイト単位で不変
└─────────────────────────────┘
```

## 段階学習カリキュラム

| Stage | 目的 | 主な損失 |
| --- | --- | --- |
| **S1** | 隠れ状態マッチング（OpenPHOTON S1） | pooled teacher hidden ↔ soft tokens MSE |
| **S2** | ICAE 再構成 | span CE + 軽い chunk MSE |
| **S3** | LM / 蒸留 | response NTP + teacher KL |

```sh
# 計画のみ
python -m photon_adapter.train_staged \
  --train data/train.jsonl --validation data/val.jsonl \
  --gguf models/model.gguf --output .photon/adapter-staged.pt --dry-run

# 本学習（Encoder-only, Soft Prompt）
python -m photon_adapter.train_staged \
  --train data/train.jsonl --validation data/val.jsonl \
  --gguf models/qwen2.5-0.5b-instruct-fp16.gguf \
  --output .photon/adapter-staged.pt \
  --device cuda --dtype float16 \
  --compression-ratio 4 --s1-steps 200 --s2-steps 400 --s3-steps 400

# 診断（要約ゼロ vs 学習済み、再構成 EM/F1）
python tests/adapter_bench.py \
  --gguf models/qwen2.5-0.5b-instruct-fp16.gguf \
  --adapter .photon/adapter-staged.pt \
  --validation data/val.jsonl --device cuda --limit 8
```

単段ループ（旧）は `python -m photon_adapter.train_encoder` に残しています。

## Phase 整理

| Phase | 内容 | 状態 |
| --- | --- | --- |
| 1 | 正直な README、要約ゼロ NLL、校正ロールバック | 実装済 |
| 2a | Encoder-only + ICAE span recon | 実装済（`train_encoder`） |
| 2b | 段階蒸留 S1→S2→S3 + Soft Prompt 既定 + 圧縮比ガイド | 実装済 |
| 2c | 診断ベンチ（EM/F1・ゼロ比較） | 実装済 |
| **2d P0** | **ICAE型 LoRA Encoder + 全文AE(`[AE]`) + 原文遮断QA（Gisting）** | **実装済（`train_icae`）** |
| **2e** | **greedy 事実想起を主指標に、圧縮比スイープでレシピ選択** | **実装済（`recipe_sweep` / `select-by greedy_fact`）** |
| **2f** | **HPC 指揮制御エージェント（試行履歴 × 外部シミュレーション）** | **実装済（`hpc_agent/` / [HPC-AGENT.md](HPC-AGENT.md)）** |
| **2g** | **Vast.ai 段階検証（ローカル→単機→多GPU / HPC分離）** | **プレイブック済（[VAST-PLAYBOOK.md](VAST-PLAYBOOK.md)）** |
| 3 | Decoder LoRA / KV 注入 / C++ Cross-Attention | スタブ・未配線 |

```sh
python -m photon_adapter.train_icae \
  --train data/train.jsonl --validation data/val.jsonl \
  --gguf models/qwen2.5-0.5b-instruct-fp16.gguf \
  --output .photon/adapter-icae-p0.pt \
  --device cuda --dtype float16 --soft-tokens 128 \
  --select-by greedy_fact

# 圧縮比を greedy 事実想起で比較し、勝者を recipe.json に記録
python -m photon_adapter.recipe_sweep \
  --train data/train.jsonl --validation data/val.jsonl \
  --gguf models/qwen2.5-0.5b-instruct-fp16.gguf \
  --outdir .photon/sweep-greedy \
  --soft-tokens 64 128 256 --ae-steps 80 --qa-steps 80
```

主指標は NTP ではなく **isolated greedy fact recall**（`primary_score` / EM / digit EM）。
失敗の安い小さなスイープで注入長・圧縮比を選び、大型学習はその後に回す。

## 期待される位置づけ

Encoder をモデルごとにきちんと学習させる（ICAE 系）ところまで進めば、

- 単なる不完全再実装ではなく、**別学習戦略で実用に近づける試み**になる
- チャンク跨ぎの情報損失という最大の欠陥が **緩和される方向**に進む
- コミュニティがデータ・ステップ・圧縮比を回して継続改善できる

完全な論文同時学習の再現ではない点、および高圧縮時の詳細欠落はトレードオフとして残ります。
