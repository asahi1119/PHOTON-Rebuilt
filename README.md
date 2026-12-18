# PHOTON Rebuilt

Dr. Yuma Ichikawa of Fujitsu's Artificial Intelligence Research Institute granted permission to publish this independent implementation for **noncommercial, no-fee use only**.

PHOTON Rebuilt was independently implemented using the published PHOTON paper as a reference.  
This is an unofficial implementation, not an official Fujitsu project.

[日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Changelog](CHANGELOG.md) · [Credits](CREDITS.md) · [PHOTON-Adapter](PHOTON-ADAPTER.md)

PHOTON Rebuilt converts compatible GGUF text models into `.photon` bundles for local inference with PHOTON HierGen. **Shino Engine** is the runtime that runs these bundles. A bundle contains the original model weights, hierarchy weights, and runtime configuration. The original weights are stored byte for byte.

## α1.4 (experimental prerelease)

[α1.4 release notes](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/releases/tag/v1.4-alpha) · [Changelog](CHANGELOG.md)

Opt in to placing the archived user role header before the learned HierGen prefix with:

```bash
python photon.py chat model.photon --header-first
```

The flag requires an updated worker and a bundle with a learned converter. The built-in reader and default behavior are unchanged. The tested Inkling path adds two template role markers. Short uncompressed prompts and turns with a retained tool declaration or active turn prefix use the existing path.

On 60 previously evaluated LongBench v2 development questions, the public CLI went from 15 correct answers with α1.3 to 19 with α1.4 and `--header-first` (+6.67 percentage points, paired 95% CI −1.67 to +16.67). A general accuracy gain remains unverified. The optional [frozen research replay](research/header-first-replay/) uses a separate worker with a full task header and explicit original-text ranges.

For previous releases, see the [changelog](CHANGELOG.md).

This is an experimental version. You may encounter bugs.

Known issues:

- The model converter may not convert some models correctly, which can reduce the quality of the model's responses.
- Inference engine issues can reduce accuracy on long-document reading and comprehension tasks (improved by the settings in [Read long documents](#read-long-documents---exact-tokens)).

Pull requests that fix these issues are welcome.

## Linux setup (CPU)

Install Git, CMake 3.20 or later, a C/C++17 toolchain with `gcc` and `g++`, and Python 3.11 or later with `venv`. Then clone this repository and build the converter and Shino Engine's native worker with the same llama.cpp revision.

~~~sh
git clone https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver.git PHOTON-Rebuilt
cd PHOTON-Rebuilt
python3 -m venv ../photon-venv
. ../photon-venv/bin/activate
python -m pip install numpy jinja2

git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp
git -C ../llama.cpp checkout 527b67126edabbaec810786ef4ffa98046f6e7b0
python -m pip install ../llama.cpp/gguf-py
cmake -S ../llama.cpp -B ../llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF
cmake --build ../llama.cpp/build --target llama --parallel
python build.py --llama-source ../llama.cpp --llama-lib ../llama.cpp/build/bin

./shino-engine --help
./shino-engine chat --help
~~~

The same CLI provides conversion and chat. Both use the native worker at `.build/photon-core`. For another supported backend, point `--llama-source` and `--llama-lib` to matching sources and shared libraries.

The Linux CPU recipe uses publicly available llama.cpp sources. The [specialized JSON Lines benchmark worker](runtime/) is a separate entry point.

## Linux setup (CUDA)

For the public Inkling sample, build the backend from public sources with the [Linux CUDA setup guide](CUDA.md).

## Multiple GPUs

With `--device cuda`, Shino Engine uses every CUDA GPU that the native backend can see and splits the model across them by layer. The default split is weighted by free memory, so mixed-capacity systems work without extra flags. Models whose loop layers expand the logical layer count are split over their physical blocks, so the weights still reach every GPU. Set `CUDA_VISIBLE_DEVICES` before launch to restrict the visible GPUs.

~~~sh
./shino-engine devices
./shino-engine chat model.photon --device cuda
./shino-engine chat model.photon --device cuda --split-mode none --main-gpu 1
~~~

- `devices` lists the inference backends and GPUs detected by the native worker.
- `--gpu-layers N` offloads only N layers to the GPUs. The default is all layers.
- `--split-mode layer|none` selects the multi-GPU strategy. `layer` is the safe default; `none` keeps the whole model on one GPU.
- `--main-gpu N` selects the GPU used by `--split-mode none`.
- `--tensor-split W0,W1` overrides the automatic weighting (advanced). Values follow llama.cpp's logical layer count, which loop models expand, so the automatic split is usually better.

## macOS setup (Apple Silicon CPU)

Install the Xcode Command Line Tools, CMake 3.20 or later, and Python 3.11 or later.
Follow the Linux setup through the installation of `../llama.cpp/gguf-py` to
prepare the virtual environment and the pinned llama.cpp source. Then build
the CPU worker from that source with:

~~~sh
python build.py --llama-source ../llama.cpp
~~~

This produces `.build/photon-core` for conversion and chat.

To opt in to llama.cpp Metal offload on Apple Silicon, build a separate worker
and select it when running an existing bundle:

~~~sh
python build.py --llama-source ../llama.cpp --metal --output .build/photon-core-metal
./shino-engine chat model.photon --worker .build/photon-core-metal --device gpu
~~~

The default build and device remain CPU. Metal availability does not guarantee
that a particular GGUF and hierarchy sidecar will work.

## Windows x64 setup (CPU)

Install Python 3.12 with the `py` launcher, Git, CMake 3.20 or later, and Visual Studio Build Tools with the Desktop development with C++ workload. In PowerShell, clone the repository and build the same native worker for Windows.

~~~powershell
git clone https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver.git PHOTON-Rebuilt
Set-Location PHOTON-Rebuilt
py -3.12 -m pip install numpy jinja2
git clone https://github.com/ggml-org/llama.cpp.git ..\llama.cpp
git -C ..\llama.cpp checkout 527b67126edabbaec810786ef4ffa98046f6e7b0
py -3.12 -m pip install ..\llama.cpp\gguf-py
py -3.12 .\build.py --llama-source ..\llama.cpp
~~~

Start the converter and enter the source path at `GGUF>`. If the input is `model.gguf` and you use the default output path, the second command opens it.

~~~powershell
py -3.12 .\shino-engine
py -3.12 .\shino-engine chat .\.photon\model.photon --device cpu
~~~

For the Linux examples below, replace `./shino-engine` with `py -3.12 .\shino-engine` on Windows.

Install PyTorch and Transformers only for the Torch calibration backend. The native backend and prebuilt bundles use the base dependencies above.

## Windows ARM64, Vulkan, and CUDA setup

On Windows on ARM, install the ARM64 builds of Python 3.12 and CMake, and Visual Studio Build Tools with the C++ ARM64 build tools; `build.py` builds the worker for the architecture of the Python that runs it. To run on a GPU through Vulkan, also install the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) and add `--vulkan`. Keep the checkout at a short path such as `C:\src\PHOTON-Rebuilt`: the Vulkan build's nested paths approach Windows' 260-character limit.

~~~powershell
py -3.12 .\build.py --llama-source ..\llama.cpp --vulkan
py -3.12 .\shino-engine chat .\.photon\model.photon --device gpu
~~~

`--device gpu` takes a CUDA GPU first and otherwise the first other GPU that llama.cpp finds, integrated ones included; `--device cuda` takes a CUDA GPU only. On a laptop with Modern Standby, Windows moves the GPU's memory to system memory when the screen turns off, so keep the screen on while the model runs on the GPU.

The public Inkling sample ran this way on an NVIDIA RTX Spark N1X (Windows 11 ARM64, Vulkan SDK 1.4.363.0) with 49/49 layers on the GPU. This is a startup and generation check, not a speed or model-quality benchmark.

MSYS2 UCRT64 GCC (above) can build the Vulkan worker too. Instead of the Vulkan SDK, install `mingw-w64-ucrt-x86_64-vulkan-headers`, `mingw-w64-ucrt-x86_64-vulkan-loader` and `mingw-w64-ucrt-x86_64-shaderc`. When `VULKAN_SDK` is not set and `glslc` is on PATH, the build uses that UCRT64 prefix. This way also builds in a path with Japanese characters. On an RTX 4070 (12 GB) with a Ryzen 7 5700X (Windows 11 x64), Qwen3.8 27B IQ2_S generated about 36 tokens per second instead of about 3 on the CPU. With a 2,266-token input, the first token took about 2.4 seconds instead of 142 with full-context inference, and about 0.6 seconds instead of 6.9 with PHOTON inference. The first start can spend about a minute preparing GPU shaders.

To run on an NVIDIA GPU through CUDA instead, install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) after Visual Studio Build Tools, so that its Visual Studio integration is installed, and add `--cuda`. Windows on ARM needs CUDA Toolkit 13.4 or later; use the `arm64` installer. Open a new terminal after the install so that the `CUDA_PATH` variables are set. On ARM64, the build compiles the CUDA kernels for the GPU it finds; this takes several minutes.

~~~powershell
py -3.12 .\build.py --llama-source ..\llama.cpp --cuda
py -3.12 .\shino-engine chat .\.photon\model.photon --device cuda
~~~

The worker loads the CUDA runtime and cuBLAS DLLs from `PATH`, where the CUDA Toolkit installer puts them. On the same RTX Spark N1X with CUDA Toolkit 13.5.1, the public Inkling sample ran with 49/49 layers on the GPU and generated about 49 tokens per second, against about 34 with Vulkan.

## Read long documents (`--exact-tokens`)

PHOTON reads a long input quickly by pooling every 64 tokens, but the pooled latents keep little of a document's content. An input of at most `--exact-tokens` tokens is therefore not compressed: it is read in full, as the original model would. A longer input keeps up to this many of its own tokens exact: the lines closest in meaning to the question, the lines that share its words, lines with unusual content, and lines spread evenly over the document, in their original order. The answer also stays exact while it fits. The default is 8192 on a GPU and 1024 on the CPU; `--exact-tokens 0` restores the earlier behavior.

On the GPU, 30 questions about inspection logs and texts of about 3,000, 8,000 and 16,000 tokens asked for the number of faults, every faulty record number, the unusual events, the first record, and the topic.

| Mode | Score | First token (about 16,000 tokens) |
| --- | --- | --- |
| Original model (full context) | 0.87 | about 17.5 s |
| Earlier PHOTON | 0.35 | about 1.2 s |
| `--exact-tokens 8192` (default) | 0.87 | about 9.8 s |
| `--exact-tokens 4096` | 0.87 | about 5.4 s |

When a conversation is short enough to be read in full, the state after the earlier turns stays in memory, and the next question reads only the new tokens. In three questions about a document of about 5,900 tokens, the first token of the second and third answers came after about 1 second instead of about 6, with the same answers as a full re-read. The saved state takes less than 1 GB at 8,192 tokens.

### Keep the lines closest in meaning (word vectors, `--selector`)

When a question uses other words than the document (the document says "a water pipe burst", the question asks when "water overflowed"), matching words does not find the line that answers it. An input longer than `--exact-tokens` therefore spends part of its exact tokens on the lines closest in meaning to the question.

- By default, the main model's own word vectors (its input and output embedding tables) measure how close each line is to the question, and the closest lines fill half of the exact tokens. This needs no download and no GPU; a 1,000-line document takes about 0.2 seconds on the CPU.
- With a small embedding model given to `--selector`, closeness is measured more accurately, and the closest lines fill three eighths of the exact tokens. The model is `Qwen3-Embedding-0.6B-Q8_0.gguf` from [Qwen/Qwen3-Embedding-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) (about 640 MB). It is loaded only while it ranks the lines and freed right after, so it holds no GPU memory between requests. Another question about the same document reuses the vectors of its lines. On the CPU one ranking takes tens of seconds, so use it with a GPU.
- With GPU memory to spare, the larger `Qwen3-Embedding-4B-Q8_0.gguf` from [Qwen/Qwen3-Embedding-4B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF) (about 4.3 GB) also works. `--selector-resident` keeps the embedding model loaded instead of loading it for every ranking: faster, but it holds GPU memory. On an L4 with `--exact-tokens 2048` the peak GPU memory was about 9.8 GB with word vectors, 10.7 GB with the 0.6B model kept loaded and 14.5 GB with the 4B one, so the 4B model does not fit a 12 GB GPU.
- The embedding model gets an instruction made for reworded questions: "Given a question that describes something in other, everyday words, retrieve the line of the text that records it" (chosen on the 288 questions in the `--search` section below; the `--selector` numbers in the tables before them used Qwen's generic instruction).
- `--line-rewrites FILE.json` takes `{"line": ["rewrite", ...]}`, and each line is ranked by whichever of itself and its rewrites is closest to the question (doc2query, Nogueira et al. 2019). The rewrites are made beforehand with another model.

~~~sh
./shino-engine chat .photon/model.photon --device gpu --selector Qwen3-Embedding-0.6B-Q8_0.gguf
~~~

On the GPU, 48 questions asked about events in work logs in other words than the logs used. "No meaning ranking" is the earlier behavior, without word vectors.

| Document | Mode | Correct | First token |
| --- | --- | --- | --- |
| 300 lines (about 6,900 tokens) | Original model (full context) | 44/48 | about 7.2 s |
| 〃 | `--exact-tokens 1024` (the CPU default), no meaning ranking → word vectors | 18/48 → 31/48 | about 1.7 s |
| 〃 | `--exact-tokens 2048`, no meaning ranking → word vectors | 32/48 → 41/48 | about 2.8 s |
| 〃 | `--exact-tokens 2048 --selector ...` | 46/48 | about 3.1 s |
| 1,000 lines (about 22,000 tokens) | Original model (full context) | 42/48 | about 27.7 s |
| 〃 | Default (`--exact-tokens 8192`), no meaning ranking → word vectors | 37/48 → 44/48 | about 10.5 s |
| 〃 | Default with `--selector ...` | 46/48 | about 10.8 s |

On the 20 of the 30 questions above with about 8,000 and 16,000 tokens (`--exact-tokens 2048` and `4096`), neither word vectors nor `--selector` changed the score.

### Let the model search again (`--search`)

The lines kept exact can still miss the one a question needs. With `--search N` (1 to 8), a short note at the end of a long request lets the model write `_search <words>` before it answers. The engine gives back, as a user's turn, the 10 lines of the input closest in meaning to those words (ranked by word vectors, or by `--selector` when it is given), and the model searches again with other words or answers. It may also write `_grep <text>` to get the lines that contain the text exactly (`a|b` for either), as ARC reads an archived document (Dang et al. 2026, arXiv:2607.25066). The question's own line is left out of the results. After N searches it answers. Only the answer is shown. It is off by default (`--search 0`) and does not change an input that is read in full.

~~~sh
./shino-engine chat .photon/model.photon --device gpu --search 4
~~~

The 48 questions about the 300-line work log above, with `--exact-tokens 2048`. The first token comes after the searches.

| GPU | Mode | Correct | First token |
| --- | --- | --- | --- |
| RTX 4070 | Word vectors | 40/48 | about 2.6 s |
| 〃 | Word vectors, `--search 4` | 47/48 | about 3.0 s |
| T4 (Google Colab) | Word vectors | 41/48 | about 9.8 s |
| 〃 | Word vectors, `--search 4` | 45/48 | about 12.4 s |
| 〃 | `--selector ...` | 44/48 | about 10.1 s |
| 〃 | `--selector ... --search 4` | 45/48 | about 12.9 s |

On both GPUs, all 24 questions that look up a locker number in a list were answered with and without `--search`. The model searched 1.1 to 1.2 times per question on average and almost always wrote `_search` (`_grep` once, on the T4).

The note that offers `_grep` changed the words the model searched with ("thanks letter" for "a thank-you message"). On the RTX 4070 it raised `--search 4` from 44/48 (the same engine with the earlier note) to 47/48. On the T4, an earlier version without `_grep` had answered 47/48, so a difference of two or three of these 48 questions is within what changes between GPUs and runs. The questions still missed are rewordings that no search found ("insects' home" for a wasp nest) and near lines the model chose over the right one, even when the right one came first.

On the T4 we also measured 288 questions: these 48 and 240 more rewordings, each over a 300-line log, with `--exact-tokens 2048`. Word vectors alone answered 236/288 (82%); with `--search 4`, 269/288 (93%). Searching turned 36 misses into right answers and 3 right answers into misses. The same engine with only the earlier note answered 268/288, so the note's wording made no difference. Reading the whole log exactly (`--exact-tokens 16384`, about 28 s a question) answered 48 of the 55 questions missed by either of the first two. If it also answers the rest, that is about 281/288, so searching closes about three quarters of the gap to reading everything. Many of the misses after searching searched with the question's own words, such as "building's color" for a line about repainting the walls. One question ("the count of goods differed from the written count") turned out to have three fitting lines in its log.

Most misses were questions for which no search put the right line in the top 10 ("the care that makes the floor shine" for a line about waxing the floor). So we measured the same 288 questions with other rankings on an L4 (Google Colab), with `--exact-tokens 2048` and `--search 4`.

| Ranking | Right | First token |
| --- | --- | --- |
| Word vectors | 272/288 | about 4.4 s |
| Word vectors, `--line-rewrites` (three rewrites of each line by Qwen3-8B) | 279/288 | about 4.4 s |
| `--selector` 0.6B (about 4.4 s with `--selector-resident`) | 283/288 | about 5.0 s |
| `--selector` 4B, Qwen's generic instruction | 278/288 | about 4.4 s |
| `--selector` 4B `--selector-resident` | 286/288 | about 4.4 s |
| 〃, no `--search` | 283/288 | about 3.4 s |
| 〃, `--exact-tokens 1024` | 283/288 | about 3.0 s |
| `--selector` 8B | 285/288 | about 9.5 s |

With the 4B model, 14 misses of word vectors became right answers and no right answer became a miss. It also beats reading the whole log (about 281/288). The instruction, however, was chosen from three on these 288 questions. On questions not used to choose it (48 over 1,000-line logs and the 24 locker questions), word vectors answered 44/48 and 24/24 and the 4B model 45/48 and 24/24: no difference.

### Questions written before the document

In an input longer than `--exact-tokens`, when the last paragraph does not read as a question or request (no "?", "please", "ください" and the like) and the first paragraph does, the first paragraph (through its first blank line, at most 128 tokens) is taken as the question. It stays exact and is repeated at the end of the input, because a question far above the end of a long document is easily lost.

| Document (question first) | Mode | Correct | First token |
| --- | --- | --- | --- |
| 300 lines, `--exact-tokens 2048` | Original model (full context) | 44/48 | about 7.0 s |
| 〃 | Before → after repeating the question (no meaning ranking) | 31/48 → 32/48 | about 2.7 s |
| 〃 | Default (word vectors) | 42/48 | about 2.8 s |
| 〃 | With `--selector`, before → after | 45/48 → 47/48 | about 3.1 s |
| 700 lines (about 15,500 tokens), default | Original model (full context) | 36/48 | about 18.6 s |
| 〃 | Before → after repeating the question (no meaning ranking) | 38/48 → 45/48 | about 10.0 s |
| 〃 | Default (word vectors) | 48/48 | about 10.1 s |
| 〃 | With `--selector`, before → after | 38/48 → 47/48 | about 10.5 s |

### Questions with choices after a document

A request after a long document can be longer than its last paragraph: a question, its choices, then a line on the answer's format. The lines kept exact used to be ranked against that last line alone ("Format your response as follows…"), and the question and its choices could fall out of the window. Now the engine reads the request's paragraphs back from the end, up to 1,024 tokens (or half of `--exact-tokens`), to the one with a question mark (or, without one, the one that reads as a request). That block stays exact, and its question ranks the lines.

We measured 90 random questions of LongBench v2's short set (seed 1, four choices, so chance is 22.5) on an L4 (Google Colab), with word vectors:

| Mode | Before | After | Per question |
| --- | --- | --- | --- |
| `--exact-tokens 2048`, no `--search` | 19/90 | 30/90 | about 4.2 s |
| `--exact-tokens 2048`, `--search 4` | 35/90 | 39/90 | about 7.7 s |
| 〃, `--selector` 0.6B | 27/90 | 37/90 | about 8.4 s |
| `--exact-tokens 4096`, `--search 4` | — | 43/90 | about 10.6 s |

Reading nearly all of each input exactly (`--exact-tokens 32768`, before the change) answered 41/90 in about 41 s. Only the gain without `--search` is clearly more than chance (18 questions better, 7 worse); 90 questions cannot separate the other differences.

### A smaller KV cache (`--kv-type`)

`--kv-type q4_0` stores the keys and values of the generation contexts in 4 bits instead of 16 (`q8_0`: 8 bits; default `f16`). llama.cpp rotates quantized keys and values by a Walsh-Hadamard matrix before storing them, so one large channel no longer sets the scale of a whole block (the idea behind rotation-based KV quantization such as TurboQuant). CUDA's flash attention covers `f16`, `q8_0` and `q4_0` when keys and values share the type; a pair such as `q8_0/q4_0` (keys/values) needs llama.cpp built with `GGML_CUDA_FA_ALL_QUANTS`.

The same 90 LongBench v2 questions, word vectors and `--search 4`, on an L4:

| KV cache | `--exact-tokens` | Correct | Median per question | Peak GPU memory |
| --- | --- | --- | --- | --- |
| `f16` | 4096 | 43/90 | 10.5 s | 10,076 MiB |
| `q8_0` | 4096 | 42/90 | 10.4 s | 9,740 MiB |
| `q4_0` | 4096 | 43/90 | 10.6 s | 9,556 MiB |
| `q4_0` without the rotation (`LLAMA_ATTN_ROT_DISABLE=1`) | 4096 | 35/90 | 10.3 s | 9,548 MiB |
| `f16` | 8192 | 42/90 | 15.9 s | 10,592 MiB |
| `q4_0` | 8192 | 45/90 | 16.0 s | 9,736 MiB |

`q4_0` lost nothing against `f16` (3 questions better, 3 worse). Without the rotation it lost clearly (1 better, 9 worse). With `q4_0`, an exact window of 8192 tokens takes less memory than 4096 in `f16`. The saving is 0.3 to 0.9 GB, because PHOTON already replaces most of a long prompt with latents and the weights (about 8.6 GB) take most of the memory. Our lookups among similar records (72 questions) and the 20 reworded lookups were answered as often with `q8_0` and `q4_0` as with `f16` (65/72 and 19/20).

On an RTX 4070 (12 GB, Windows, desktop apps holding 1.5 to 2.2 GB) every setting fit without spilling into shared memory. `f16` with 4096 tokens answered 41/90 (median 6.5 s), `q4_0` with 4096 39/90 (6.4 s) and `q4_0` with 8192 37/90 (10.2 s); the whole GPU peaked at 11.5, 11.0 and 11.4 GB. Counted on both GPUs, `q4_0` turned 6 questions right and 8 wrong against `f16`, and neither GPU gained from the 8192-token window (the 45/90 on the L4 was 37/90 on the 4070). Use `--kv-type q4_0` to make room in GPU memory, not to answer more.

## Select a GGUF and convert it to `.photon`

1. Run `./shino-engine` in a terminal.
2. At the `GGUF>` prompt, enter the path to the GGUF file and press Enter. Enter paths with spaces directly at this prompt without adding quotes.
3. The converter prints the saved file path. For `model.gguf`, the default is `.photon/model.photon`.

You can also specify the input and output paths directly.

~~~sh
./shino-engine "/path/to/model.gguf" --output model.photon
~~~

If the hierarchy weights are stored separately, specify them with `--sidecar`.

~~~sh
./shino-engine "/path/to/model.gguf" --sidecar "/path/to/hierarchy.gguf" --output model.photon
~~~

Keep all parts of a split GGUF in the same directory and select any part. The converter merges the tensors into the `.photon` bundle without requantizing them. Allow temporary space for an additional merged GGUF while converting.

The converter checks the model's native token and latent input paths. For models with token-dependent layer inputs, it uses the backend's continuous latent path for the hierarchy and native token IDs for text. Matching hierarchy weights are verified by SHA-256. If no matching weights are available, the converter calibrates the sidecar with PyTorch or the native backend while keeping the base model fixed. For automatic backend selection use `--calibration-backend auto`. On a CUDA-enabled build, use `--calibration-device cuda` to run calibration on the GPU. Conversion ends after saving the bundle.

To check a new architecture before conversion, use the worker built above:

```sh
.build/photon-core check-portable "/path/to/model.gguf"
```

Use an unsplit GGUF for this check. It loads the model on the CPU and checks its native token and continuous-input paths without training or writing a bundle. A successful check is not a model-quality result. `converter.py inspect` only reads GGUF metadata; an embedding tensor in that report does not prove the native check will pass.

## Start the engine

Pass the resulting file to `chat`. You can use the same command with an existing `.photon` file.

~~~sh
./shino-engine chat .photon/model.photon
~~~

Type a message at `You>` and press Enter to stream the response under `Shino Engine>`. The runtime uses the CPU by default. With a compatible CUDA build, select the GPU as follows.

~~~sh
./shino-engine chat .photon/model.photon --device cuda
~~~

On first launch, the engine verifies the weights and extracts them to `.photon/bundles` by default. Allow space for an extra copy of the weights. Use `--bundle-cache` to change the cache location.

## Commands

| Command or option | Purpose |
| --- | --- |
| `./shino-engine --help` | Show conversion options |
| `./shino-engine chat --help` | Show launch options |
| `--output model.photon` | Name the converted file |
| `--output-dir ./models` | Set the conversion output directory |
| `--sidecar hierarchy.gguf` | Choose hierarchy weights for conversion |
| `./shino-engine devices` | List the detected inference devices and GPUs |
| `chat ... --prompt "Hello" --max-tokens 128` | Generate one reply and exit |
| `chat ... --device cpu` / `--device cuda` / `--device gpu` | Select the inference device (`gpu`: CUDA, else another GPU such as Vulkan) |
| `chat ... --device cuda --tensor-split W0,W1` | Override the automatic multi-GPU weights (advanced) |
| `chat ... --device cuda --split-mode none --main-gpu 1` | Pin the model to one GPU |
| `chat ... --threads 4 --context 8192` | Set CPU threads and the context limit |
| `chat ... --exact-tokens 8192` | Read prompts up to this length in full, and keep this many of a longer prompt's own tokens (default 8192 on a GPU, 1024 on the CPU; `0` turns it off) |
| `chat ... --selector Qwen3-Embedding-0.6B-Q8_0.gguf` | In a long prompt, rank the lines closest in meaning to the question with a small embedding model instead of the default word vectors (optional, for a GPU) |
| `chat ... --selector ... --selector-resident` | Keep the embedding model loaded (faster, but it keeps holding GPU memory) |
| `chat ... --line-rewrites FILE.json` | Also rank each line by rewrites of it made beforehand |
| `chat ... --search 4` | In a long prompt, let the model search the input by meaning or exact text up to this many times before it answers (default 0: off) |
| `chat ... --kv-type q4_0` | Keep the KV cache in 4 bits (`q8_0`: 8 bits; default `f16`). llama.cpp rotates it first; LongBench v2 kept its accuracy (it makes room, it does not answer more) |
| `chat ... --bundle-cache ./cache` | Choose an extraction cache |
| `python3 converter.py inspect model.gguf` | Show the GGUF architecture and tensor metadata |
| `/clear` | Clear the current chat history |
| `/exit` / `/quit` | Exit the chat |

[PHOTON file format](PHOTON-FORMAT.md) · [CUDA runtime for JSON Lines applications](runtime/)

## Download a sample PHOTON model

[Kiyo1130/Inkling2-mini-unlock-PHOTON](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON)

No Hugging Face sign-in is required for the download. Build the Inkling-compatible backend using the [Linux CUDA guide](CUDA.md), or use the CPU source build above. The model download does not include an executable.

## License

The [PHOTON Rebuilt Noncommercial No-Fee License](LICENSE) applies to the project's original implementation. Noncommercial, no-fee use has no duration or scale limit. The original PHOTON research, llama.cpp, and model weights retain their respective terms.

[Fujitsu's introduction to PHOTON](https://global.fujitsu/ja-jp/technology/research/article/topics/202606-photon-architecture) · [Original paper at ACL 2026](https://aclanthology.org/2026.acl-long.1778/)
