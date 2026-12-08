"""Calibrate HierGen pooling and prefix gains through the native quantized model."""
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

from gguf import GGUFReader, dequantize
import numpy as np

from calibration_data import examples, tokenize, write_sidecar
from converter import digest


def train(args, source, source_sha, output):
    chunk, prefix, rank = args.chunk, args.prefix, args.rank
    if not (4 <= chunk <= 2048 and chunk % 4 == 0 and 0 <= args.tail < chunk
            and 2 <= prefix <= 32 and 1 <= rank <= 256 and args.steps > 0):
        raise ValueError("invalid native calibration dimensions")
    train_rows, eval_rows = examples(args.train), examples(args.validation)
    if {row["prompt"] for row in train_rows} & {row["prompt"] for row in eval_rows}:
        raise ValueError("the calibration and validation prompts must be distinct")
    training = tokenize(args.worker, source, train_rows, args.calibration_max_tokens, chunk)
    validation = tokenize(args.worker, source, eval_rows, args.calibration_max_tokens, chunk)
    table = next(tensor for tensor in GGUFReader(source).tensors if tensor.name == "token_embd.weight")
    width = int(table.shape[0])
    sample = dequantize(table.data[:512], table.tensor_type)
    scale = math.sqrt(float(np.mean(np.square(sample, dtype=np.float64))))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid input embedding scale")
    del table, sample
    config = {"chunk_size": chunk, "prefix_tokens": prefix, "rank": rank,
              "prompt_tail_tokens": args.tail, "training_steps": args.steps}
    positions = np.linspace(-1, 1, chunk, dtype=np.float32)
    tensors = {
        "chunk_down": np.zeros((rank, 4 * width), dtype=np.float32),
        "chunk_up": np.zeros((width, rank), dtype=np.float32),
        "converter_down": np.zeros((rank, width), dtype=np.float32),
        "converter_up": np.zeros((prefix * width, rank), dtype=np.float32),
        "converter_bias": np.zeros((prefix, width), dtype=np.float32),
        "embedding_rms": np.array([scale], dtype=np.float32),
    }

    def parameters(slope, gain):
        weights = np.exp(positions * slope)
        return {
            **tensors,
            "chunk_weights": weights / weights.sum(dtype=np.float64),
            "converter_gate": np.full((prefix, width), gain, dtype=np.float32),
        }

    if args.calibration_device not in {"cpu", "cuda", "gpu"}:
        raise ValueError("native calibration device must be cpu, cuda or gpu")
    env = os.environ.copy()
    if args.calibration_device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    threads = min(4, os.cpu_count() or 1)
    command = [str(args.worker.resolve()), "calibrate-portable", str(source),
               str(threads), args.calibration_device]
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile() as errors:
        path = Path(folder) / "candidate.gguf"
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=errors, encoding="utf-8", env=env) as engine:
            def score(point, rows):
                path.unlink(missing_ok=True)
                write_sidecar(path, source_sha, config, {}, parameters(*point))
                request = {"hierarchy": {**config, "source_sha256": source_sha, "weights": str(path)},
                           "examples": rows}
                engine.stdin.write(json.dumps(request) + "\n")
                engine.stdin.flush()
                line = engine.stdout.readline()
                if not line:
                    errors.seek(0)
                    details = errors.read().decode(errors="replace").splitlines()
                    raise ValueError(details[-1] if details else "native calibration worker exited")
                result = json.loads(line)
                if "error" in result:
                    raise ValueError(result["error"])
                return result["nll"]

            point = (0.0, 1.0)
            try:
                before = score(point, validation)
                for step, row in zip(range(args.steps), itertools.cycle(training)):
                    slope, gain = point
                    if step % 2 == 0:
                        candidates = (point, (slope - 0.35, gain), (slope + 0.35, gain))
                    else:
                        candidates = (point, (slope, max(0.1, gain - 0.15)), (slope, gain + 0.15))
                    point = min(candidates, key=lambda candidate: score(candidate, [row]))
                after = score(point, validation)
            finally:
                engine.stdin.close()
                try:
                    engine.wait(10)
                except subprocess.TimeoutExpired:
                    engine.kill()
                    engine.wait()
    audit = {"backend": "native", "device": args.calibration_device, "train_examples": len(training),
             "validation_examples": len(validation), "train_examples_used": min(args.steps, len(training)),
             "validation_nll_initial": before, "validation_nll_final": after,
             "pooling_slope": point[0], "prefix_gain": point[1],
             "train_sha256": digest(args.train), "validation_sha256": digest(args.validation)}
    write_sidecar(output, source_sha, config, audit, parameters(*point))
    return audit
