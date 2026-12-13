# Vast.ai 段階検証プレイブック

> **α1.2.2:** HPC CLI supports mock and dry-run only. Live Slurm submission is disabled; external compute steps are planning notes, not verified setup instructions.

指摘どおり、ボトルネックは実装より **計算資源と失敗コスト** です。
本リポジトリでは次の三段で進めます（いきなり H200×8 でフルスクラッチしない）。

```
① ローカル（RTX 級）          ② Vast GPU 測定             ③ Vast を HPC として利用
   レシピ・診断・ガードレール     PHOTON/Adapter スケール     FEM/流体/気象の易しい題材
```

## なぜこの順か

| 段階 | 目的 | やらないこと |
| --- | --- | --- |
| ローカル | 「形式が乗る／greedy 部分一致が増える」など **失敗の安い信号** を取る | 1342億トークンの再現 |
| Vast GPU | ローカルで勝ったレシピだけを **H200×8 / B200×8 で測る** | 未診断のフル事前学習 |
| Vast HPC | `hpc_agent` で **既存ソルバを指揮** | 物理ソルバの自前再実装 |

富士通との差はアーキテクチャ公開より **変換ノウハウ×試行回数** にある、という読みはそのまま採用する。
Vast は「試行回数を買う」手段であり、論文規模の事前学習を個人が丸ごと買う場所ではない。

---

## Gate A — ローカル完了条件（今ここ付近）

PHOTON-Adapter 路線で、次を満たしたら Vast GPU へ上げる。

1. `recipe_sweep` で圧縮比の勝者が決まっている（現状 soft=128）
2. `adapter_bench` で **trained primary > zero**（達成済み）
3. 数字 QA で **digit_em または contains_gold > 0**、または recon で **field_em_mean ≥ 0.25** が安定
4. 学習・ベンチ手順がスクリプト化され、同一コマンドで再現できる

未達のまま H200×8 に載せるのは、高い課金で同じ「EM=0」を再確認するだけになりやすい。

推奨ローカル延長（安価）:

```sh
python -m photon_adapter.recipe_sweep ...   # 済
python -m photon_adapter.train_icae \
  --soft-tokens 128 --select-by greedy_fact \
  --ae-steps 300 --qa-steps 400              # 延長済
python tests/adapter_bench.py --limit 16
```

---

## Gate B — Vast GPU（PHOTON / Adapter 測定）

### 借り方の目安

| 用途 | 推奨 | 備考 |
| --- | --- | --- |
| Adapter / ICAE スケール（0.5B〜3B） | **H100/H200 ×1〜2** から | まず単機でトークン/秒・VRAM・greedy EM |
| 多機並列・大きな変換実験 | **H200×8 / B200×8** | Gate A 通過後。料金上限を先に決める |
| フルスクラッチ 1342億 tok | **非推奨（個人）** | 論文規模は再現対象外 |

### 測るもの（必須メトリクス）

**精度（主）**

- isolated greedy: `exact_match` / `digit_em` / `field_em_mean` / `primary_score`
- 要約ゼロとの Δ（`delta_primary`）
- （任意）検証 PPL。ただし **PPL 改善だけで成功としない**（OpenPHOTON 教訓）

**効率（副）**

- tokens/sec（学習）
- 推論スループット（長文並列、同一ハードウェア比較）
- 実効圧縮比と VRAM（KV / soft 長）

### 載せる実験（優先順）

1. **勝者レシピ soft=128 のステップ増・データ増**（今の Adapter）
2. 同レシピでモデル拡大（例: 1.5B / 3B GGUF）— 「小さいモデルでダメでも大きいと効くか」
3. 注入比較（soft vs 将来の KV）— 計算資源を **ノウハウ探索** に使う
4. OpenPHOTON 型変換は「参考ベンチ」に留め、本命は Encoder-only のまま

### 運用ガードレール（課金）

- インスタンス作成前に **最大 $/h と最大稼働時間** を書く
- 起動スクリプトで `adapter_bench` まで一気通貫（人が張り付かない）
- 成果物は checkpoint + `recipe.json` + bench JSON を即ダウンロード
- 失敗定義を先に決める（例: 6h で `primary` がローカル最良を超えない → 停止）

例（概念コマンド）:

```sh
# Vast 上（イメージに CUDA / torch / transformers 済みを想定）
git clone <this-repo> && cd NewLLM
python data/make_corpus.py
python -m photon_adapter.train_icae --device cuda --soft-tokens 128 \
  --select-by greedy_fact --ae-steps 2000 --qa-steps 2000 \
  --output /workspace/adapter-vast.pt
python tests/adapter_bench.py --adapter /workspace/adapter-vast.pt \
  --output /workspace/bench.json --limit 32
```

設定テンプレ: `configs/vast.photon.example.json`

---

## Gate C — Vast を HPC として（科学計算）

PHOTON 測定用インスタンスとは **別枠・別予算** にする（目的が違うため）。

### テーマの梯子（実施しやすい順）

| 順 | テーマ | なぜ先か | エージェントが触る変数例 |
| --- | --- | --- | --- |
| 1 | トイ ODE / 1D 拡散 | 依存が少ない、結果がスカラー | `k`, `dt`, 格子数 |
| 2 | 2D Poisson / 線形弾性（簡易 FEM） | 有限要素の入り口、衝突より簡単 | メッシュ粗さ、ヤング率 |
| 3 | 低 Re の 2D 腔流れ（簡易流体） | CFD の最小形 | Re, 格子 |
| 4 | 衝突・大変形（非線形 FEM） | コスト・安定性が重い | 初速、接触パラメータ |
| 5 | 気象・領域モデル | データ・境界条件が最難 | 初期場、解像度 |

最初から「衝突 FEM + 気象」は、エージェントのバグとソルバの発散が区別しづらい。

### 指揮の仕方

```sh
# ローカルでプロトコル確認
python -m hpc_agent run --backend mock --steps 5

# Vast 上の単機を SSH 先にする（Slurm が無い場合も SSH + スクリプト実行で可）
python -m hpc_agent run --config configs/vast.hpc.example.json --dry-run
```

設計の本体は [HPC-AGENT.md](HPC-AGENT.md)。Vast は「富岳の代替」ではなく、**申請なしで借りられる外部計算ノード**として `slurm_ssh` / SSH バックエンドに載せる。

### HPC 側ガードレール

- `max_node_hours` / `max_jobs` を Vast の残高に合わせて小さく
- 許可テンプレートのみ（任意 `docker run` 禁止）
- まず dry-run → 短 walltime → 成功したら延長

---

## 命題との対応

> いかに計算資源を使わずに、PHOTON風を速度だけでなく性能まで上げるか

| やり方 | 本プレイブック |
| --- | --- |
| フルスクラッチ H200×8×1342億 | **やらない**（学習用の参考値として読むだけ） |
| 既存 LLM の薄い Adapter | **本命**。ローカル→Vast でスケール |
| 計算資源の使い方 | 「再現」ではなく **レシピ検証の試行回数** に使う |
| Vast HPC | PHOTON とは分離し、易しい物理から `hpc_agent` で指揮 |

---

## 次の一手（推奨）

1. ローカル: soft=128 で **digit_em > 0** を狙う（データ多様化 or AE 強化）まで Gate A を締める
2. Vast: **単機 H200 1枚** で同一レシピの steps/データ増を 1 回測る
3. 数字が動いたらだけ **H200×8** を検討
4. 並行して別インスタンスで `hpc_agent` + 2D Poisson 級の最小 FEM

---

## Vast 後の GitHub への出し方

リポジトリ: [kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver)

| 種類 | 置き場所 | 備考 |
| --- | --- | --- |
| **再現可能なコード** | `photon_adapter/` / `hpc_agent/` / `tests/` | **Pull Request** で `main` へ |
| **設計・手順ドキュメント** | ルートの `PHOTON-ADAPTER.md` / `VAST-PLAYBOOK.md` / `HPC-AGENT.md` / `CHANGELOG.md` | 同上（PR）。日本語＋必要なら英/中は既存 README に1行リンク |
| **測定サマリ（数字）** | GitHub **Issues のコメント**（推奨）または PR 本文 | 表: soft数、steps、primary/EM/digit_em、GPU、時間、$ |
| **大きな checkpoint `.pt`** | Git に入れない（`.photon/` は ignore） | **Release の Assets**、または外部ストレージ URL を Issue に貼る |
| **長い bench JSON** | Issue に要約＋必要なら gist / Release | 全文を Issue に貼らない |

### Issues コメントの型

1. 追跡用 Issue を1つ作る（例: `PHOTON-Adapter local→Vast tracking`）
2. Vast 各ランごとに **同じ Issue へコメント**（時系列が残る）
3. コード変更があるランは **PR を別途**出し、Issue コメントから PR 番号をリンク

コメント例:

```text
## Vast run 2026-XX-XX
- GPU: 1x H200
- recipe: soft=128, ae/qa steps=...
- metrics: primary=... digit_em=... (vs local best ...)
- artifacts: Release vX / adapter URL
- PR: #N (code+docs)
- verdict: gate B pass/fail
```

**原則:** 議論・数値は Issues、成果として残すコードと文書は PR。重たい重みは Release / 外部、リポジトリ本体には載せない。

### 既存 PR との関係

例: [PR #21](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/21)（PromptRecall の窓重複・除外フラグ）は **C++ 検索／復元パス** の修正で、PHOTON-Adapter / Vast / HPC エージェントとはファイルがほぼ重ならない。

- Adapter・Vast・HPC の成果は **別 PR** にする（#21 に相乗りしない）
- `main` 取り込み時は #21 とコンフリクトしにくいが、CHANGELOG / README だけ触る場合は順番に注意
- 長文読解の議論は [#24](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/issues/24) など Issues 側に数値コメントを足すのが自然
