# HPC-Agent（AI for Science 指揮制御）

> **α1.2.2:** HPC CLI supports mock and dry-run only. Live Slurm submission is disabled; external compute steps are planning notes, not verified setup instructions.

## 構図

```
研究者（高レベル指示）
        ↓
┌──────────────────────────────────────┐
│  Researcher Agent（仮説・計画・解釈） │
│  ・長い試行履歴を保持（PHOTON 親和） │
│  ・次の実験条件を提案                │
└──────────────────┬───────────────────┘
                   │ submit / poll / cancel
┌──────────────────▼───────────────────┐
│  Guardrails（予算・並列・コード許可） │
└──────────────────┬───────────────────┘
                   │
┌──────────────────▼───────────────────┐
│  HPC Backend（Slurm/SSH または Mock） │
│  数値シミュレーション本体を実行      │
│  （FEM / CFD / 気象 / トイ ODE 等）  │
└──────────────────────────────────────┘
```

スパコン側は従来どおり微分方程式を高速に解く。エージェントはジョブスクリプト作成・投入・結果解釈・条件更新を指揮する。

## PHOTON との関係

- 試行履歴・ログ・中間メトリクスは長文になりやすい。
- PHOTON-Adapter の memory slots は、**履歴を圧縮しつつ次の判断を続ける**用途に適合する（別系統でも可）。
- 本パッケージはまず履歴を JSONL + 要約で保持し、後から Adapter に載せるフックを残す。

## 実装範囲（本リポジトリ）

| 部品 | 役割 |
| --- | --- |
| `hpc_agent.backends.mock` | ローカル検証用。トイ最適化でループを閉じる |
| `hpc_agent.backends.slurm_ssh` | 外部 HPC へ SSH + `sbatch` / `squeue` / `scancel` |
| `hpc_agent.guardrails` | ノード時間・並列数・許可アプリ・dry-run |
| `hpc_agent.researcher` | 仮説→計画→投入→解釈→次条件 |
| `python -m hpc_agent` | CLI |

富士通 富岳など実機へは **設定ファイルで接続先を指定**する。認証情報はリポジトリに含めない。

## ガードレール（必須）

1. **予算**: `max_node_hours` / `max_jobs` / `max_walltime_minutes`
2. **並列**: `max_concurrent_jobs`
3. **許可リスト**: 実行可能バイナリ／テンプレート名のみ
4. **dry-run**: 実投入なしでスクリプトと計画のみ出力
5. **失敗停止**: 連続失敗 N 回でループ停止

## 典型的な使い方

```sh
# ローカルで自律探索（実 HPC 不要）
python -m hpc_agent run --backend mock --goal "minimize residual of toy ODE" --steps 5

# 外部 Slurm（設定例: configs/hpc.example.json）
python -m hpc_agent run --backend slurm_ssh --config configs/hpc.example.json --dry-run
```

## Vast.ai との分担

PHOTON の GPU 測定と、科学計算 HPC は **別インスタンス・別予算**。手順とゲート条件は [VAST-PLAYBOOK.md](VAST-PLAYBOOK.md)。

- Gate B: Adapter レシピのスケール測定（H200 等）
- Gate C: 本エージェントで易しい FEM/流体から指揮（衝突・気象は後段）

## 非目標

- 富岳への無制限自動申請・課金回避
- 任意リモートコード実行（許可テンプレート外は拒否）
- シミュレーション物理ソルバ本体の再実装（既存コードを呼ぶ）
- 論文規模フルスクラッチ事前学習の個人再現
