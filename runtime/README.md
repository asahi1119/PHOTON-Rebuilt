# Shino Engine CUDA Runtime (specialized JSON Lines worker)

**To run the Inkling sample on CUDA using public sources only, use the [public Linux CUDA CLI setup](../CUDA.md).** This page documents the separate JSON Lines benchmark worker and its original dependencies.

Dr. Yuma Ichikawa of Fujitsu's Artificial Intelligence Research Institute granted permission to publish this independent implementation for **noncommercial, no-fee use only**.

This runtime is part of PHOTON Rebuilt, an independent implementation based on the published PHOTON paper.

Use this Linux x86-64 worker to run the Inkling step-112 `.photon` bundle from an application over JSON Lines. It supports PHOTON HierGen and full-context inference using the same Inkling weights. For interactive chat and other compatible models, use the [Shino Engine CLI](../README.md).

For Windows x64 CPU inference, use the CLI and source build described in the [Windows setup guide](../README.md#windows-x64-setup-cpu).

## Install and run

This repository is a source-only release. To build and run the Linux x86-64 worker, install the Python dependencies listed in the [main README](../README.md#linux-setup-cpu) and obtain:

- An NVIDIA driver compatible with CUDA 13.
- The directory passed to `--engine` must have the benchmark-compatible llama.cpp shared libraries (including `inkling2_loop` support) under `bin-unlock-parallel/` and the CUDA 13 runtime libraries under `cuda/lib/`.
- The matching step-112 [Inkling `.photon` bundle](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON) is downloadable without signing in. The original backend for this benchmark worker is not bundled. The public CLI path above does not need it.

Run the following from the PHOTON Rebuilt repository root.

~~~sh
cd runtime
python3 build.py --engine /path/to/ShinoEngine
python3 run.py /path/to/Inkling2-mini-unlock-PHOTON.photon --engine /path/to/ShinoEngine
~~~

The [benchmark provenance](provenance.json) records the original executable, model profile, and linked library hashes. It describes the historical benchmark; see [SHA256SUMS](SHA256SUMS) for the current worker sources.

When multiple CUDA GPUs are visible, the worker uses all of them and splits the model by layer, weighted by free memory. Loop-expanded models are split over their physical blocks so every GPU receives weights. Set `CUDA_VISIBLE_DEVICES` before launch to restrict the visible GPUs.

## Application interface

The worker writes a readiness message and reads one JSON object per line from stdin. Render the Inkling chat template before sending a request. Pass the rendered text as `prompt`, set `budget` to the maximum output token count, and set `reference` to `false` for PHOTON HierGen or `true` for full-context inference. Replies include generated text, token counts, and inference timings. Pass `count_only: true` with a rendered prompt to count its tokens.

The [PHOTON Rebuilt license](../LICENSE) applies to the original implementation.

[Fujitsu's introduction to PHOTON](https://global.fujitsu/ja-jp/technology/research/article/topics/202606-photon-architecture) · [Original paper at ACL 2026](https://aclanthology.org/2026.acl-long.1778/)
