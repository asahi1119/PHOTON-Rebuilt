"""Sweep soft-token counts (compression) and rank recipes by greedy fact recall.

Mission: pick injector/compression by isolated greedy EM/F1 — not by NTP loss alone.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photon_adapter.metrics import rank_recipes
from photon_adapter.runtime_utils import save_json
from photon_adapter.train_icae import main as train_icae_main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--soft-tokens", type=int, nargs="+", default=[64, 128, 256],
                        help="Compression axis (more soft tokens = lower ratio)")
    parser.add_argument("--ae-steps", type=int, default=80)
    parser.add_argument("--qa-steps", type=int, default=80)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--ae-max-tokens", type=int, default=256)
    parser.add_argument("--log-every", type=int, default=40)
    parser.add_argument("--bench-limit", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def run_bench(gguf: Path, adapter: Path, validation: Path, device: str,
              dtype: str, limit: int, output: Path) -> dict:
    from tests.adapter_bench import main as bench_main

    code = bench_main([
        "--gguf", str(gguf),
        "--adapter", str(adapter),
        "--validation", str(validation),
        "--device", device,
        "--dtype", dtype,
        "--limit", str(limit),
        "--output", str(output),
    ])
    if code != 0:
        raise RuntimeError(f"adapter_bench failed for {adapter}")
    return json.loads(output.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.outdir.mkdir(parents=True, exist_ok=True)
    plan = {
        "mission": "rank_by_greedy_fact_recall",
        "soft_tokens": args.soft_tokens,
        "ae_steps": args.ae_steps,
        "qa_steps": args.qa_steps,
        "injector": "icae_memory_slots",
        "select_by": "greedy_fact",
    }
    save_json(args.outdir / "sweep.plan.json", plan)
    print(json.dumps({"event": "sweep_plan", **plan}, ensure_ascii=False), flush=True)
    if args.dry_run:
        return 0

    results = []
    for soft in args.soft_tokens:
        tag = f"icae-soft{soft}"
        adapter = args.outdir / f"adapter-{tag}.pt"
        bench_path = args.outdir / f"bench-{tag}.json"
        if adapter.is_file() and bench_path.is_file():
            print(json.dumps({
                "event": "sweep_resume_skip",
                "soft_tokens": soft,
                "adapter": str(adapter),
                "bench": str(bench_path),
            }, ensure_ascii=False), flush=True)
            report = json.loads(bench_path.read_text(encoding="utf-8"))
        else:
            print(json.dumps({"event": "sweep_train_start", "soft_tokens": soft, "adapter": str(adapter)},
                             ensure_ascii=False), flush=True)
            if not adapter.is_file():
                code = train_icae_main([
                    "--train", str(args.train),
                    "--validation", str(args.validation),
                    "--gguf", str(args.gguf),
                    "--output", str(adapter),
                    "--device", args.device,
                    "--dtype", args.dtype,
                    "--soft-tokens", str(soft),
                    "--ae-steps", str(args.ae_steps),
                    "--qa-steps", str(args.qa_steps),
                    "--lora-rank", str(args.lora_rank),
                    "--lr", str(args.lr),
                    "--max-tokens", str(args.max_tokens),
                    "--ae-max-tokens", str(args.ae_max_tokens),
                    "--log-every", str(args.log_every),
                    "--select-by", "greedy_fact",
                    "--greedy-limit", str(args.bench_limit),
                ])
                if code != 0:
                    raise RuntimeError(f"train_icae failed for soft_tokens={soft}")
            report = run_bench(
                args.gguf, adapter, args.validation, args.device, args.dtype,
                args.bench_limit, bench_path,
            )
        trained = report.get("trained", {})
        row = {
            "tag": tag,
            "soft_tokens": soft,
            "injector": "icae_memory_slots",
            "adapter": str(adapter.resolve()),
            "compression": report.get("compression"),
            "exact_match": trained.get("exact_match", 0.0),
            "digit_em": trained.get("digit_em", 0.0),
            "contains_gold": trained.get("contains_gold", 0.0),
            "token_f1": trained.get("token_f1", 0.0),
            "field_em_mean": trained.get("field_em_mean", 0.0),
            "primary_score": trained.get("primary_score", 0.0),
            "delta_em": report.get("delta_em", 0.0),
            "delta_primary": (
                trained.get("primary_score", 0.0)
                - report.get("zero_summary", {}).get("primary_score", 0.0)
            ),
        }
        results.append(row)
        print(json.dumps({"event": "sweep_point", **row}, ensure_ascii=False), flush=True)

    ranked = rank_recipes(results, key="primary_score")
    winner = ranked[0] if ranked else None
    out = {
        "diagnostic": "recipe_sweep_greedy_fact",
        "plan": plan,
        "ranked": ranked,
        "winner": winner,
        "interpretation": (
            f"Best recipe: soft_tokens={winner['soft_tokens']} "
            f"primary={winner['primary_score']:.4f} EM={winner['exact_match']:.4f}"
            if winner else "no results"
        ),
    }
    recipe_path = args.outdir / "recipe.json"
    save_json(recipe_path, out)
    # Convenience copy of winner checkpoint
    if winner:
        best_link = args.outdir / "adapter-best.pt"
        import shutil
        shutil.copy2(winner["adapter"], best_link)
        out["best_adapter"] = str(best_link.resolve())
        save_json(recipe_path, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
