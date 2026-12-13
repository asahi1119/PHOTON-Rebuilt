"""Compare validation NLL with the current hierarchy vs a zero-summary ablation.

Phase 1 diagnostic for PHOTON-Adapter: if a calibrated sidecar is no better than
feeding zero latents, long-document content is not reaching the frozen LLM.

Requires a built native worker. Prints one JSON object per line and exits 0 even
when the calibrated sidecar loses (that is a finding, not a script failure).
Exit 2 only on infrastructure errors.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calibration_data import examples, tokenize, write_sidecar  # noqa: E402
from converter import DEFAULT_WORKER, digest  # noqa: E402


def load_sidecar_tensors(path: Path) -> dict[str, np.ndarray]:
    reader = GGUFReader(path)
    return {tensor.name.removeprefix("photon."): np.array(tensor.data, copy=True)
            for tensor in reader.tensors}


def load_sidecar_config(path: Path) -> dict:
    reader = GGUFReader(path)
    def u32(name: str) -> int:
        field = reader.get_field(f"photon.{name}")
        if field is None:
            raise ValueError(f"missing photon.{name}")
        return int(field.contents())
    config = {
        "chunk_size": u32("chunk_size"),
        "prefix_tokens": u32("prefix_tokens"),
        "rank": u32("rank"),
        "prompt_tail_tokens": u32("prompt_tail_tokens"),
        "training_steps": u32("training_steps"),
    }
    source = reader.get_field("photon.source_sha256")
    if source is None:
        raise ValueError("missing photon.source_sha256")
    return config, str(source.contents())


def zero_summary_tensors(tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    ablated = {name: np.array(value, copy=True) for name, value in tensors.items()}
    ablated["converter_gate"] = np.zeros_like(ablated["converter_gate"])
    ablated["converter_bias"] = np.zeros_like(ablated["converter_bias"])
    if "converter_up" in ablated:
        ablated["converter_up"] = np.zeros_like(ablated["converter_up"])
    return ablated


def score_nll(worker: Path, source: Path, source_sha: str, config: dict,
              tensors: dict[str, np.ndarray], rows: list, device: str) -> float:
    env = os.environ.copy()
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    threads = min(4, os.cpu_count() or 1)
    command = [str(worker.resolve()), "calibrate-portable", str(source),
               str(threads), device]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "candidate.gguf"
        write_sidecar(path, source_sha, config, {"ablation": True}, tensors)
        request = {
            "hierarchy": {**config, "source_sha256": source_sha, "weights": str(path)},
            "examples": rows,
        }
        import subprocess
        call = subprocess.run(
            command, input=json.dumps(request) + "\n", encoding="utf-8",
            capture_output=True, timeout=600, env=env,
        )
        if call.returncode:
            detail = (call.stderr or call.stdout or "native worker failed").strip().splitlines()
            raise ValueError(detail[-1] if detail else "native worker failed")
        line = call.stdout.strip().splitlines()[-1]
        result = json.loads(line)
        if "error" in result:
            raise ValueError(result["error"])
        return float(result["nll"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path, help="Frozen source GGUF")
    parser.add_argument("sidecar", type=Path, help="Calibrated hierarchy.gguf")
    parser.add_argument("--validation", type=Path, required=True,
                        help="JSONL with prompt/response rows")
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()

    if not args.worker.exists():
        print(json.dumps({"error": f"worker not found: {args.worker}"}), flush=True)
        return 2

    config, source_sha = load_sidecar_config(args.sidecar)
    actual_sha = digest(args.gguf)
    if actual_sha != source_sha:
        print(json.dumps({
            "error": "GGUF SHA-256 does not match sidecar photon.source_sha256",
            "gguf_sha256": actual_sha,
            "sidecar_sha256": source_sha,
        }), flush=True)
        return 2

    rows_raw = examples(args.validation)
    rows = tokenize(args.worker, args.gguf, rows_raw, args.max_tokens, config["chunk_size"])
    tensors = load_sidecar_tensors(args.sidecar)
    calibrated = score_nll(args.worker, args.gguf, source_sha, config, tensors, rows, args.device)
    zeroed = score_nll(
        args.worker, args.gguf, source_sha, config, zero_summary_tensors(tensors), rows, args.device,
    )

    delta = calibrated - zeroed
    finding = (
        "calibrated_better" if math.isfinite(calibrated) and math.isfinite(zeroed) and calibrated < zeroed
        else "zero_summary_better_or_tied" if math.isfinite(zeroed)
        else "non_finite"
    )
    report = {
        "diagnostic": "summary_ablation",
        "validation_examples": len(rows),
        "nll_calibrated": calibrated,
        "nll_zero_summary": zeroed,
        "delta_calibrated_minus_zero": delta,
        "finding": finding,
        "interpretation": (
            "Calibrated summary beats zero latents on held-out NLL."
            if finding == "calibrated_better"
            else "Calibrated summary is no better than zero latents; long-document "
                 "content is likely not reaching the frozen base model."
        ),
        "source_sha256": source_sha,
        "sidecar": str(args.sidecar.resolve()),
    }
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
