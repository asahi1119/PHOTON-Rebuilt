"""Compare the actual calibration loss against projection-before-masking.
Requires torch only; run from the repository root or pass --source.
Synthetic CPU tensors validate loss/gradient equivalence, not real-model VRAM.
"""
import argparse
import ast
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


def load_methods(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"Hierarchy", "project_output_logits", "mtp_batch_loss"}
    tree.body = [x for x in tree.body if isinstance(x, (ast.ClassDef, ast.FunctionDef)) and x.name in names]
    assert {x.name for x in tree.body} == names
    ns = {"torch": torch, "F": F, "nn": nn}
    exec(compile(tree, str(path), "exec"), ns)
    return ns


def reference(project, model, hierarchy, h, e, target_h, target_ids, mask):
    draft = project(model, hierarchy.predict_mtp(h, e))
    with torch.no_grad():
        teacher = project(model, target_h)
    valid = mask.reshape(-1)
    d = draft.reshape(-1, draft.shape[-1])[valid]
    t = teacher.reshape(-1, teacher.shape[-1])[valid]
    y = target_ids.reshape(-1)[valid]
    kl = F.kl_div(F.log_softmax(d, dim=-1), F.log_softmax(t, dim=-1),
                  log_target=True, reduction="batchmean")
    return kl + 0.1 * F.cross_entropy(d, y), (d.argmax(-1) == t.argmax(-1)).float().mean().item()


class Model(nn.Module):
    def __init__(self, width, vocab, head_kind, cap):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width) if head_kind == "tied" else None
        self.head = None if head_kind == "tied" else nn.Linear(width, vocab, bias=head_kind == "bias")
        self.config = SimpleNamespace(final_logit_softcap=cap)
        self.requires_grad_(False)

    def get_output_embeddings(self):
        return self.head

    def get_input_embeddings(self):
        return self.embedding


def benchmark(ns, layout):
    """CPU-only synthetic forward/backward benchmark, in a fresh Linux process."""
    import json
    import resource
    import time
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    batch, steps, width, vocab = 64, 4, 896, 151936
    model = Model(width, vocab, "plain", None)
    hierarchy = ns["Hierarchy"](width, 64, 4, 16, 1.0, mtp_steps=steps)
    h, e = torch.randn(batch, width), torch.randn(batch, width)
    target = torch.randn(batch, steps, width)
    ids = torch.randint(vocab, (batch, steps))
    mask = torch.ones(batch, steps, dtype=torch.bool)
    if layout == "ragged":
        for i, count in enumerate((3, 2, 1), batch - 3):
            mask[i, count:] = False
    ids = ids.masked_fill(~mask, -100)
    project = ns["project_output_logits"]
    rows = []
    def tracked(model, states):
        rows.append(states.numel() // states.shape[-1])
        return project(model, states)
    ns["project_output_logits"] = tracked
    timings = []
    for i in range(3):
        hierarchy.zero_grad(set_to_none=True)
        rows.clear()
        start = time.perf_counter()
        loss, acc = ns["mtp_batch_loss"](model, hierarchy, h, e, target, ids, mask)
        loss.backward()
        if i:
            timings.append(time.perf_counter() - start)
        value = loss.item()
        del loss
    print(json.dumps({"torch": torch.__version__, "shape": [batch, steps, width, vocab],
                      "mask": layout, "valid_rows": int(mask.sum()), "projected_rows": rows,
                      "seconds": timings, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                      "loss": value, "accuracy": acc}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1] / "calibrate.py")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--benchmark", choices=("ragged", "full"), help="Optional Linux CPU memory benchmark")
    args = p.parse_args()
    torch.manual_seed(42)
    ns = load_methods(args.source)
    if args.benchmark:
        if args.device != "cpu" or __import__("sys").platform != "linux":
            p.error("--benchmark requires Linux CPU (ru_maxrss in KiB)")
        benchmark(ns, args.benchmark)
        return
    torch.set_num_threads(1)
    project = ns["project_output_logits"]
    actual = ns["mtp_batch_loss"]
    cases = 0
    max_loss = max_grad = 0.0
    for head in ("tied", "plain", "bias"):
        for cap in (None, 2.0):
            for steps in (1, 2, 4):
                for layout in ("all", "ragged", "single", "strided"):
                    batch, width, vocab = 8, 32, 259
                    model = Model(width, vocab, head, cap).to(args.device)
                    hierarchy = ns["Hierarchy"](width, 64, 4, 7, 1.0, mtp_steps=steps).to(args.device)
                    h = torch.randn(batch, width, device=args.device, requires_grad=True)
                    e = torch.randn_like(h, requires_grad=True)
                    target = torch.randn(batch, steps, width, device=args.device)
                    ids = torch.randint(vocab, (batch, steps), device=args.device)
                    mask = torch.ones(batch, steps, dtype=torch.bool, device=args.device)
                    if layout == "ragged":
                        mask = torch.arange(steps, device=args.device)[None, :] < (1 + torch.arange(batch, device=args.device) % steps)[:, None]
                    elif layout == "single":
                        mask.fill_(False)
                        mask[0, 0] = True
                    elif layout == "strided":
                        mask = torch.zeros(batch, steps * 2, dtype=torch.bool, device=args.device)[:, ::2]
                        mask[::2] = True
                    ids = ids.masked_fill(~mask, -100)
                    params = (h, e, *hierarchy.mtp_down.parameters(), *hierarchy.mtp_up.parameters())
                    ref_loss, ref_acc = reference(project, model, hierarchy, h, e, target, ids, mask)
                    ref_grad = torch.autograd.grad(ref_loss, params)
                    rows = []
                    def tracked(model, states):
                        rows.append(states.numel() // states.shape[-1])
                        return project(model, states)
                    ns["project_output_logits"] = tracked
                    got_loss, got_acc = actual(model, hierarchy, h, e, target, ids, mask)
                    got_grad = torch.autograd.grad(got_loss, params)
                    ns["project_output_logits"] = project
                    valid = int(mask.sum().item())
                    assert rows == [valid, valid], (layout, rows, valid)
                    torch.testing.assert_close(got_loss, ref_loss, rtol=2e-5, atol=2e-6)
                    assert got_acc == ref_acc
                    max_loss = max(max_loss, abs((got_loss - ref_loss).item()))
                    for x, y in zip(got_grad, ref_grad, strict=True):
                        torch.testing.assert_close(x, y, rtol=2e-4, atol=2e-6)
                        max_grad = max(max_grad, (x - y).abs().max().item())
                    cases += 1
    print(f"PASS: {cases} {args.device} cases; max loss difference {max_loss:.8g}, max gradient difference {max_grad:.8g}")


if __name__ == "__main__":
    main()
