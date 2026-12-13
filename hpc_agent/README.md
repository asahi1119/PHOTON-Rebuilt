# hpc_agent

> **α1.2.2:** HPC CLI supports mock and dry-run only. Live Slurm submission is disabled; external compute steps are planning notes, not verified setup instructions.

リサーチャー型エージェントが、外部 HPC（Slurm/SSH）上の数値シミュレーションを指揮制御します。
設計の全体像は [HPC-AGENT.md](../HPC-AGENT.md) を参照。

## Quick start（ローカル）

```sh
python -m hpc_agent run --backend mock --steps 5 --goal "minimize toy residual" \
  --history .photon/hpc_history.jsonl --output .photon/hpc_report.json
```

## 外部 HPC（dry-run 推奨）

```sh
cp configs/hpc.example.json configs/hpc.local.json
# host/user/identity を編集（秘密情報はリポジトリにコミットしない）
python -m hpc_agent run --config configs/hpc.local.json --dry-run
```

`slurm_ssh` は OpenSSH の `ssh`/`scp` とクラスタ側 `sbatch`/`squeue`/`scancel` を使います。

## ガードレール

- `max_jobs` / `max_concurrent_jobs` / `max_node_hours` / `max_walltime_minutes`
- テンプレート許可リスト
- 連続失敗で停止
- `--dry-run` で実投入なし

## PHOTON

`TrialHistory.summary()` が長い試行ログの圧縮テキストを返します。PHOTON-Adapter の memory に載せる前段として使えます。
