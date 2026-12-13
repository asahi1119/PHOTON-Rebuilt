# Linux CUDA setup / Linux CUDA セットアップ

**日本語:** 公開済みの Inkling サンプルを NVIDIA GPUで動かす手順です。Linux x86-64（RTX 5090）を基準とし、Linux ARM64（NVIDIA GB10）で確認された設定も記載しています。バックエンドは公開ソースからビルドできます。

**English:** This builds the CUDA backend for the public Inkling sample on Linux with NVIDIA GPUs. The reference setup is x86-64 (RTX 5090); the verified Linux ARM64 (NVIDIA GB10) settings are noted separately. The backend is built from public source.

## Requirements / 必要なもの

- Git, CMake 4.x, Ninja, a C/C++ host toolchain supported by your CUDA Toolkit, and Python 3.11+ with `venv`.
- An NVIDIA driver and the [CUDA Toolkit](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/) **including development headers** (`nvml.h`) and the cuBLAS development libraries. This recipe was tested with CUDA 13.0.2. Use an NVIDIA-supported toolkit/host combination. On a newer host, if an older toolkit reports `rsqrt`/`rsqrtf` declaration errors, use a toolkit or distribution that supports that combination.
- The `Inkling2-mini-unlock-PHOTON.photon` file from the [Hugging Face model page](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON). The first run needs space for an additional unpacked copy of the roughly 17.6 GB bundle.
- `120a` below is the architecture used in the RTX 5090 test. Other GPUs may require a different architecture value; see Validation for tested configurations. For Windows (x64 or ARM64), see the Windows ARM64, Vulkan, and CUDA setup in [README.md](README.md).
- On Linux aarch64 with an NVIDIA GB10 (DGX Spark class), this recipe worked with `-DCMAKE_CUDA_ARCHITECTURES=121a-real` in place of `120a`; see Validation. Other values (`121`, `native`) were not tested.

For Linux hosts with different CUDA GPU architectures, build kernels for every GPU selected at runtime (for example, `-DCMAKE_CUDA_ARCHITECTURES="86;120a"` for an RTX 3060 plus RTX 5090), or use `CUDA_VISIBLE_DEVICES` to hide unsupported GPUs.

## Build and run / ビルドと起動

Set `CUDA_HOME` to your toolkit installation and `CUDA_LIB` to the directory containing `libcudart.so`, `libcublas.so`, and `libcublasLt.so`. Keep the CPU and CUDA build directories separate.

```sh
git clone https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver.git PHOTON-Rebuilt
cd PHOTON-Rebuilt
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy jinja2

git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp
git -C ../llama.cpp checkout --detach 527b67126edabbaec810786ef4ffa98046f6e7b0
python -m pip install ../llama.cpp/gguf-py

CUDA_HOME=/usr/local/cuda
CUDA_LIB="$CUDA_HOME/lib64"  # Use "$CUDA_HOME/lib" if that is your toolkit layout
export CUDACXX="$CUDA_HOME/bin/nvcc"
cmake -G Ninja -S ../llama.cpp -B ../llama.cpp/build-photon-cuda \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_CUDA_NCCL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
  -DCUDAToolkit_ROOT="$CUDA_HOME" -DCMAKE_CUDA_ARCHITECTURES=120a
cmake --build ../llama.cpp/build-photon-cuda --target llama --parallel 6
python build.py --llama-source ../llama.cpp \
  --llama-lib ../llama.cpp/build-photon-cuda/bin --cuda-lib "$CUDA_LIB"

./shino-engine chat /path/to/Inkling2-mini-unlock-PHOTON.photon --device cuda --context 4096
```

## Validation / 実機確認

- Ubuntu 26.04.1 x86-64 / RTX 5090 32 GB / NVIDIA driver 595.99.02 / CUDA Toolkit 13.0.2. The test host required a local CUDA header compatibility adjustment for glibc 2.43; no toolkit files are distributed here.
- The public `shino-engine chat --device cuda` CLI loaded the public Inkling step-112 `.photon`, offloaded **49/49 layers**, generated a short Japanese response at a 4,096-token context setting, and exited successfully.
- This is a startup and generation check, not a speed or model-quality benchmark. It is separate from the [specialized JSON Lines benchmark worker](runtime/README.md).
- Community report, Linux aarch64: Ubuntu 24.04 aarch64 / NVIDIA GB10 (Lenovo ThinkStation PGX, a DGX Spark-class system with 128 GB unified memory) / NVIDIA driver 580.178.04 / CUDA Toolkit 13.0 (nvcc 13.0.88) / CMake 3.28.3 / PHOTON Rebuilt `364cdba`. Built with `-DCMAKE_CUDA_ARCHITECTURES=121a-real`; no glibc header adjustment was needed (glibc 2.39). The public Inkling step-112 `.photon` offloaded **49/49 layers**, generated a short Japanese response at a 4,096-token context setting, and exited successfully. This is a startup and generation check only; long-context behavior, speed, and quality were not evaluated.
