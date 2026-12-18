# PHOTON Rebuilt

本项目的独立重建实现获得了富士通人工智能研究所市川佑馬（Yuma Ichikawa）博士的公开许可，**仅限非商业且免费的使用**。

PHOTON Rebuilt 是参考公开发表的 PHOTON 论文独立实现的项目。  
这是非官方实现，并非富士通的官方项目。

[English](README.md) · [日本語](README.ja.md) · [更新日志](CHANGELOG.md) · [致谢](CREDITS.md) · [PHOTON-Adapter](PHOTON-ADAPTER.md)

PHOTON Rebuilt 将兼容的 GGUF 文本模型转换为 `.photon` 模型包，以便通过 PHOTON HierGen 在本地运行。**Shino Engine** 是加载这些模型包的运行时。模型包包含原模型权重、层级附加权重和运行配置。原模型权重按原字节保存。

## α1.4 (experimental prerelease)

[α1.4 发布说明](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/releases/tag/v1.4-alpha) · [更新日志](CHANGELOG.md)

可用以下选项让已归档的用户角色标头先于训练好的 HierGen 潜在前缀进入局部解码器。

```bash
python photon.py chat model.photon --header-first
```

此选项需要新版 worker 和含已训练转换器的模型包。默认行为和内置检索保持不变。已测试的 Inkling 路径添加两个聊天模板的角色标记。未压缩的短输入以及保留工具声明或当前轮次前缀的输入沿用原有路径。

在先前评估过的 60 道 LongBench v2 开发题上，公开 CLI 的正确数从 α1.3 的 15 道增至启用 `--header-first` 的 α1.4 的 19 道（+6.67 个百分点，配对 95% 区间 −1.67 至 +16.67）。通用准确率提升仍待验证。[冻结研究版的复现步骤](research/header-first-replay/)使用独立的 worker、完整任务标头和指定的原文恢复范围。

旧版本的变更请参阅[更新日志](CHANGELOG.md)。

这是试验版，可能会出现故障。

目前已确认以下问题与限制：

- 转换器可能无法正确转换某些模型，导致转换后的模型回答质量下降。
- 推理引擎的问题可能导致长文阅读理解的准确率下降（[阅读长文](#阅读长文--exact-tokens)中的设置已有所改善）。

欢迎提交修复这些问题的 Pull Request。

## Linux 环境准备（CPU）

安装 Git、CMake 3.20 或更高版本、包含 `gcc` 和 `g++` 的 C/C++17 工具链，以及支持 `venv` 的 Python 3.11 或更高版本。克隆仓库后，使用同一版本的 llama.cpp 构建转换器和 Shino Engine 共用的原生程序。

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

转换和对话使用同一个 CLI，均调用 `.build/photon-core`。如果使用其他兼容构建，请通过 `--llama-source` 和 `--llama-lib` 指定匹配的源码和共享库。

Linux CPU 版可使用公开的 llama.cpp 源码构建。[用于基准测试的 JSON Lines 程序](runtime/)采用另一条运行路径。

## Linux 环境准备（CUDA）

按照 [Linux CUDA 安装说明](CUDA.md) 从公开源码构建示例模型的后端。

## 使用多块 GPU

指定 `--device cuda` 后，Shino Engine 会使用原生后端可见的全部 CUDA GPU，并按层拆分模型。默认会根据各 GPU 的空闲显存自动分配，因此不同容量的 GPU 混用也无需额外参数。对于通过循环层扩展逻辑层数的模型，会按物理块分配，避免权重全部集中到第一块 GPU。若要限制可见的 GPU，请在启动前设置 `CUDA_VISIBLE_DEVICES`。

~~~sh
./shino-engine devices
./shino-engine chat model.photon --device cuda
./shino-engine chat model.photon --device cuda --split-mode none --main-gpu 1
~~~

- `devices` 列出原生程序检测到的推理后端与 GPU。
- `--gpu-layers N` 指定放到 GPU 上的层数，默认加载全部层。
- `--split-mode layer|none` 选择多 GPU 拆分方式，默认 `layer` 最稳妥；`none` 表示只用一块 GPU。
- `--main-gpu N` 指定 `--split-mode none` 时使用的 GPU。
- `--tensor-split W0,W1` 覆盖自动分配比例（高级）。数值对应 llama.cpp 的逻辑层数，循环层模型会扩展逻辑层，因此通常自动分配更合适。

## macOS 环境准备（Apple Silicon CPU）

安装 Xcode Command Line Tools、CMake 3.20 或更高版本，以及 Python 3.11 或更高版本。按照 Linux CPU 步骤执行到 `python -m pip install ../llama.cpp/gguf-py`，准备好虚拟环境和指定版本的 llama.cpp 源码。运行以下命令，构建用于转换和聊天的 CPU 程序 `.build/photon-core`。

~~~sh
python build.py --llama-source ../llama.cpp
~~~

在 Apple Silicon 上使用 Metal 时，请构建单独的运行程序，并在打开现有的 `.photon` 模型包时指定它。

~~~sh
python build.py --llama-source ../llama.cpp --metal --output .build/photon-core-metal
./shino-engine chat model.photon --worker .build/photon-core-metal --device gpu
~~~

默认构建和运行设备仍为 CPU。Metal 可用并不保证所有 GGUF 模型与层级附加权重的组合都能运行。

## Windows x64 环境准备（CPU）

安装带有 `py` 启动器的 Python 3.12、Git、CMake 3.20 或更高版本，以及 Visual Studio Build Tools 中的“使用 C++ 的桌面开发”工作负载。在 PowerShell 中克隆仓库并构建 Windows 原生程序。

~~~powershell
git clone https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver.git PHOTON-Rebuilt
Set-Location PHOTON-Rebuilt
py -3.12 -m pip install numpy jinja2
git clone https://github.com/ggml-org/llama.cpp.git ..\llama.cpp
git -C ..\llama.cpp checkout 527b67126edabbaec810786ef4ffa98046f6e7b0
py -3.12 -m pip install ..\llama.cpp\gguf-py
py -3.12 .\build.py --llama-source ..\llama.cpp
~~~

运行转换器，在 `GGUF>` 提示后输入文件路径。若输入为 `model.gguf` 并使用默认输出路径，可用第二条命令打开转换结果。

~~~powershell
py -3.12 .\shino-engine
py -3.12 .\shino-engine chat .\.photon\model.photon --device cpu
~~~

在 Windows 上执行下方的 Linux 示例时，请将 `./shino-engine` 替换为 `py -3.12 .\shino-engine`。

仅使用 PyTorch 校准后端时才需要安装 PyTorch 和 Transformers。原生校准及预先转换的模型包仅需上述基础依赖。

## Windows ARM64、Vulkan 与 CUDA 环境准备

在 Windows on ARM 上，请安装 ARM64 版的 Python 3.12 和 CMake，以及 Visual Studio Build Tools 中的 C++ ARM64 生成工具。`build.py` 会按照运行它的 Python 的架构构建工作程序。如需通过 Vulkan 使用 GPU，还需安装 [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) 并加上 `--vulkan`。Vulkan 构建的嵌套路径接近 Windows 的 260 字符限制，请将仓库放在较短的路径下，例如 `C:\src\PHOTON-Rebuilt`。

~~~powershell
py -3.12 .\build.py --llama-source ..\llama.cpp --vulkan
py -3.12 .\shino-engine chat .\.photon\model.photon --device gpu
~~~

`--device gpu` 优先使用 CUDA GPU，否则使用 llama.cpp 找到的第一个其他 GPU（包括集成 GPU）；`--device cuda` 只使用 CUDA GPU。在支持现代待机的笔记本电脑上，屏幕关闭后 Windows 会把 GPU 的内存移到系统内存，因此在 GPU 上运行模型时请保持屏幕开启。

公开的 Inkling 示例已按此方法在 NVIDIA RTX Spark N1X（Windows 11 ARM64，Vulkan SDK 1.4.363.0）上运行，49/49 层加载到 GPU。这是启动与生成的确认，不是速度或模型质量的基准测试。

MSYS2 UCRT64 GCC（见上文）也可以构建 Vulkan 版。此时无需 Vulkan SDK，请安装 `mingw-w64-ucrt-x86_64-vulkan-headers`、`mingw-w64-ucrt-x86_64-vulkan-loader` 和 `mingw-w64-ucrt-x86_64-shaderc`。若未设置 `VULKAN_SDK` 且 `glslc` 在 PATH 中，构建会自动使用该 UCRT64 目录。用这种方法，路径中含有日文字符时也能构建。在 RTX 4070（12 GB）和 Ryzen 7 5700X（Windows 11 x64）上，Qwen3.8 27B IQ2_S 的生成速度从 CPU 的约每秒 3 个 token 提高到约每秒 36 个。输入为 2,266 个 token 时，完整上下文推理的首个 token 时间从约 142 秒缩短到约 2.4 秒，PHOTON 推理从约 6.9 秒缩短到约 0.6 秒。首次启动时，准备 GPU 着色器可能需要约一分钟。

如需改用 CUDA 在 NVIDIA GPU 上运行，请在安装 Visual Studio Build Tools 之后安装 [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)（会同时安装 Visual Studio 集成），并加上 `--cuda`。Windows on ARM 需要 CUDA Toolkit 13.4 或更高版本，请使用 `arm64` 安装程序。安装后请打开新的终端，以便设置 `CUDA_PATH` 等环境变量。在 ARM64 上，构建会为找到的 GPU 编译 CUDA 内核，需要几分钟。

~~~powershell
py -3.12 .\build.py --llama-source ..\llama.cpp --cuda
py -3.12 .\shino-engine chat .\.photon\model.photon --device cuda
~~~

工作程序从 `PATH` 加载 CUDA 运行时和 cuBLAS 的 DLL（CUDA Toolkit 安装程序会将其加入 `PATH`）。在同一台 RTX Spark N1X 上使用 CUDA Toolkit 13.5.1 时，公开的 Inkling 示例 49/49 层加载到 GPU，生成速度约为每秒 49 个词元（Vulkan 约为 34 个）。

## 阅读长文（`--exact-tokens`）

PHOTON 把长输入每 64 个 token 汇总成一个潜在向量来加快阅读，但汇总几乎保留不了文章内容。因此，不超过 `--exact-tokens` 的输入不压缩，像原模型一样完整读取。更长的输入会按原顺序保留至多这么多原文 token：与问题意思相近的行、包含问题中词语的行、内容特殊的行，以及在全文中均匀选取的行。回答在此范围内也保持原文。GPU 默认 8192，CPU 默认 1024；`--exact-tokens 0` 恢复以前的行为。

在 GPU 上，用约 3,000、8,000 和 16,000 个 token 的点检记录和文章提出 30 个问题，询问异常件数、所有异常记录编号、特别事件、第一条记录和话题。

| 方式 | 正确率 | 首个 token（约 16,000 个 token） |
| --- | --- | --- |
| 原模型（完整上下文） | 0.87 | 约 17.5 秒 |
| 以前的 PHOTON | 0.35 | 约 1.2 秒 |
| `--exact-tokens 8192`（默认） | 0.87 | 约 9.8 秒 |
| `--exact-tokens 4096` | 0.87 | 约 5.4 秒 |

对话长度在完整读取范围内时，会把读完之前各轮后的状态保留在内存中，下一个问题只读取新增的部分。对约 5,900 个 token 的文档连续提问 3 次，第 2 次和第 3 次回答的首个 token 时间从约 6 秒缩短到约 1 秒，回答与重新完整读取时相同。8,192 个 token 时保存的状态小于 1 GB。

### 保留意思相近的行（词向量、`--selector`）

问题与文档用词不同时（文档写"水管破裂"，问题问"水溢出来"），靠词语匹配找不到答案所在的行。因此，比 `--exact-tokens` 更长的输入会把一部分原文 token 用于与问题意思最接近的行。

- 默认用主模型自身的词向量（输入和输出嵌入表）衡量各行与问题的意思远近，最接近的行占用一半原文 token。不需要额外下载，也不需要 GPU；1,000 行的文档在 CPU 上约需 0.2 秒。
- 给 `--selector` 指定一个小型嵌入模型后，可以更准确地衡量意思远近，最接近的行占用八分之三的原文 token。可使用 [Qwen/Qwen3-Embedding-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) 中的 `Qwen3-Embedding-0.6B-Q8_0.gguf`（约 640 MB）。该模型只在为各行排序时加载，用完立即释放，因此请求之间不占用 GPU 内存。对同一文档继续提问时，会重复使用各行的计算结果。在 CPU 上一次排序需要几十秒，建议配合 GPU 使用。
- 如果 GPU 内存有余量，也可以使用更大的 [Qwen/Qwen3-Embedding-4B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF) 中的 `Qwen3-Embedding-4B-Q8_0.gguf`（约 4.3 GB）。加上 `--selector-resident` 后，嵌入模型会一直保持加载，不再每次排序时重新加载：速度更快，但会持续占用 GPU 内存。在 L4 上使用 `--exact-tokens 2048` 时，GPU 内存峰值约为：词向量 9.8 GB，保持加载 0.6B 模型 10.7 GB，4B 模型 14.5 GB，因此 12 GB 的 GPU 无法使用 4B 模型。
- 嵌入模型使用针对改写问题的指令："Given a question that describes something in other, everyday words, retrieve the line of the text that records it"（根据下面 `--search` 一节的 288 个问题选定；在那之前的表格中 `--selector` 的数字使用的是 Qwen 的通用指令）。
- 给 `--line-rewrites FILE.json` 传入 `{"行的文字": ["改写", ...]}` 后，每一行按其本身和各改写中与问题最接近的一个来排序（doc2query，Nogueira 等 2019）。改写需事先用其他模型生成。

~~~sh
./shino-engine chat .photon/model.photon --device gpu --selector Qwen3-Embedding-0.6B-Q8_0.gguf
~~~

在 GPU 上，用工作记录提出 48 个问题，用与记录不同的词语询问其中的事件。"不按意思选择"指不使用词向量的旧行为。

| 文档 | 方式 | 答对 | 首个 token |
| --- | --- | --- | --- |
| 300 行（约 6,900 个 token） | 原模型（完整上下文） | 44/48 | 约 7.2 秒 |
| 〃 | `--exact-tokens 1024`（CPU 默认长度），不按意思选择 → 词向量 | 18/48 → 31/48 | 约 1.7 秒 |
| 〃 | `--exact-tokens 2048`，不按意思选择 → 词向量 | 32/48 → 41/48 | 约 2.8 秒 |
| 〃 | `--exact-tokens 2048 --selector ...` | 46/48 | 约 3.1 秒 |
| 1,000 行（约 22,000 个 token） | 原模型（完整上下文） | 42/48 | 约 27.7 秒 |
| 〃 | 默认（`--exact-tokens 8192`），不按意思选择 → 词向量 | 37/48 → 44/48 | 约 10.5 秒 |
| 〃 | 默认加 `--selector ...` | 46/48 | 约 10.8 秒 |

在上面 30 个问题中约 8,000 和 16,000 个 token 的 20 个问题上（`--exact-tokens 2048` 和 `4096`），使用词向量或 `--selector` 后正确率都不变。

### 让模型重新搜索（`--search`）

保留为原文的行中，仍可能缺少回答问题所需的那一行。指定 `--search N`（1～8）后，长输入的末尾会附上一段简短说明，模型可以在回答前写出 `_search <词语>`。引擎以用户发言的形式返回输入中与这些词语意思最接近的 10 行（用词向量排序；指定 `--selector` 时用该嵌入模型），模型再用其他词语重新搜索，或直接回答。模型也可以写 `_grep <文字>`，取得原样包含这些文字的行（`a|b` 表示任一）；这是 ARC（Dang 等 2026，arXiv:2607.25066）读取归档文档的方式。问题本身所在的行不会出现在结果中。搜索 N 次后必须回答。只显示回答。默认关闭（`--search 0`），对完整读取的输入没有影响。

~~~sh
./shino-engine chat .photon/model.photon --device gpu --search 4
~~~

用 `--exact-tokens 2048` 测试上文 300 行工作记录的 48 个问题。首个 token 在搜索之后输出。

| GPU | 方式 | 答对 | 首个 token |
| --- | --- | --- | --- |
| RTX 4070 | 词向量 | 40/48 | 约 2.6 秒 |
| 〃 | 词向量 + `--search 4` | 47/48 | 约 3.0 秒 |
| T4（Google Colab） | 词向量 | 41/48 | 约 9.8 秒 |
| 〃 | 词向量 + `--search 4` | 45/48 | 约 12.4 秒 |
| 〃 | `--selector ...` | 44/48 | 约 10.1 秒 |
| 〃 | `--selector ...` + `--search 4` | 45/48 | 约 12.9 秒 |

在两块 GPU 上，从列表中查找储物柜号码的 24 个问题，无论是否使用 `--search` 都全部答对。平均每题搜索 1.1～1.2 次，几乎都是 `_search`（`_grep` 只在 T4 上用过 1 次）。

加入 `_grep` 的说明改变了模型搜索时用的词（例如把"致谢的消息"搜成"致谢 感谢 信"）。在 RTX 4070 上，`--search 4` 从 44/48（同一引擎、只用旧说明）提高到 47/48；而在 T4 上，没有 `_grep` 的旧版本曾答对 47/48。因此，这 48 个问题中两三题的差别，处在 GPU 和运行之间的正常波动范围内。仍然答错的，是任何搜索都找不到的改写（用"虫子的窝"问马蜂窝），以及正确的行即使排在第一、模型仍选了相近另一行的问题。

在 T4 上，我们又用 288 个问题做了测量：上面的 48 个加上 240 个新的改写问题，每个文档都是 300 行，`--exact-tokens 2048`。只用词向量答对 236/288（82%），加上 `--search 4` 答对 269/288（93%）。搜索让 36 个错题变成答对，也让 3 个原本答对的题答错。只把说明换成旧版的同一引擎答对 268/288，说明的写法没有带来差别。前两种方式中任一种答错的 55 题，用整篇原样读取（`--exact-tokens 16384`，每题约 28 秒）答对了 48 题。如果其余问题它也都答对，整篇读取约为 281/288，因此搜索填补了与整篇读取之间约四分之三的差距。搜索后仍答错的题，很多是直接用问题里的词去搜（例如用"建筑的颜色"去找重新粉刷墙壁的那一行）。另有 1 题（"货品数量与记载的数量不符"）在文档里有 3 行都符合，答案不唯一。

答错的问题大多是任何一次搜索都没有把正确的行排进前 10 的问题（例如用"让地板发亮的保养"去找"给地板打蜡"的那一行）。因此我们在 L4（Google Colab）上用其他排序方式重新测量了这 288 个问题（`--exact-tokens 2048`，`--search 4`）。

| 排序方式 | 答对 | 首个 token |
| --- | --- | --- |
| 词向量 | 272/288 | 约 4.4 秒 |
| 词向量 + `--line-rewrites`（由 Qwen3-8B 为每行写出 3 种改写） | 279/288 | 约 4.4 秒 |
| `--selector` 0.6B（加 `--selector-resident` 约 4.4 秒） | 283/288 | 约 5.0 秒 |
| `--selector` 4B，Qwen 的通用指令 | 278/288 | 约 4.4 秒 |
| `--selector` 4B `--selector-resident` | 286/288 | 约 4.4 秒 |
| 〃，不用 `--search` | 283/288 | 约 3.4 秒 |
| 〃，`--exact-tokens 1024` | 283/288 | 约 3.0 秒 |
| `--selector` 8B | 285/288 | 约 9.5 秒 |

使用 4B 模型时，与词向量相比有 14 个问题由错变对，没有问题由对变错，也超过了完整读取全文（约 281/288）。不过，指令是在这 288 个问题上从 3 个候选中选出的。在没有用于选择指令的问题上（1,000 行文档的 48 个问题和储物柜编号的 24 个问题），词向量为 44/48 和 24/24，4B 模型为 45/48 和 24/24，没有差别。

### 问题写在文档前面时

在比 `--exact-tokens` 更长的输入中，如果最后一段不像问题或请求（没有"？""请""ください"等），而第一段像问题，就把第一段（到第一个空行为止，最多 128 个 token）当作问题。这一段保持原文，并在输入末尾再放一次，因为长文档前面的问题容易被模型遗漏。

| 文档（问题在前） | 方式 | 答对 | 首个 token |
| --- | --- | --- | --- |
| 300 行，`--exact-tokens 2048` | 原模型（完整上下文） | 44/48 | 约 7.0 秒 |
| 〃 | 再放一次问题之前 → 之后（不按意思选择） | 31/48 → 32/48 | 约 2.7 秒 |
| 〃 | 默认（词向量） | 42/48 | 约 2.8 秒 |
| 〃 | 加 `--selector`，之前 → 之后 | 45/48 → 47/48 | 约 3.1 秒 |
| 700 行（约 15,500 个 token），默认 | 原模型（完整上下文） | 36/48 | 约 18.6 秒 |
| 〃 | 再放一次问题之前 → 之后（不按意思选择） | 38/48 → 45/48 | 约 10.0 秒 |
| 〃 | 默认（词向量） | 48/48 | 约 10.1 秒 |
| 〃 | 加 `--selector`，之前 → 之后 | 38/48 → 47/48 | 约 10.5 秒 |

### 文档后面带选项的问题

长文档后面的请求不一定只有最后一段：可能依次是问题、选项和对回答格式的要求。以前只用最后一行（“Format your response as follows…”）来挑选保留原文的行，问题和选项可能被挤出窗口。现在引擎从末尾往回读请求的段落，最多 1,024 个 token（或 `--exact-tokens` 的一半），找到带问号的段落（没有的话，找读起来像请求的段落）。从那里到末尾保留原文，并用其中的问题来挑选行。

我们在 L4（Google Colab）上用词向量测了 LongBench v2 short 中随机选的 90 题（seed 1，四选一，随机猜约 22.5 题）。

| 设置 | 修改前 | 修改后 | 每题 |
| --- | --- | --- | --- |
| `--exact-tokens 2048`，不用 `--search` | 19/90 | 30/90 | 约 4.2 秒 |
| `--exact-tokens 2048`，`--search 4` | 35/90 | 39/90 | 约 7.7 秒 |
| 〃，`--selector` 0.6B | 27/90 | 37/90 | 约 8.4 秒 |
| `--exact-tokens 4096`，`--search 4` | — | 43/90 | 约 10.6 秒 |

几乎按原文读完每个输入（`--exact-tokens 32768`，修改前）为 41/90，约 41 秒。只有不用 `--search` 时的提升明显超出偶然（变好 18 题，变差 7 题）；其他差别 90 题无法区分。

### 更小的 KV 缓存（`--kv-type`）

`--kv-type q4_0` 用 4 位而不是 16 位保存生成用的 Key 和 Value（`q8_0` 为 8 位，默认 `f16`）。llama.cpp 在保存量化的 Key 和 Value 之前，先用 Walsh-Hadamard 矩阵旋转，因此即使有一个特别大的通道，也不会决定整个块的刻度（与 TurboQuant 等基于旋转的 KV 量化思路相同）。CUDA 的 flash attention 支持 Key 和 Value 类型相同的 `f16`、`q8_0`、`q4_0`；像 `q8_0/q4_0`（Key/Value）这样分开设置，需要用 `GGML_CUDA_FA_ALL_QUANTS` 编译 llama.cpp。

同样的 LongBench v2 90 题，词向量加 `--search 4`，L4 上的结果：

| KV 缓存 | `--exact-tokens` | 正确 | 每题中位数 | GPU 显存峰值 |
| --- | --- | --- | --- | --- |
| `f16` | 4096 | 43/90 | 10.5 秒 | 10,076 MiB |
| `q8_0` | 4096 | 42/90 | 10.4 秒 | 9,740 MiB |
| `q4_0` | 4096 | 43/90 | 10.6 秒 | 9,556 MiB |
| `q4_0`，不旋转（`LLAMA_ATTN_ROT_DISABLE=1`） | 4096 | 35/90 | 10.3 秒 | 9,548 MiB |
| `f16` | 8192 | 42/90 | 15.9 秒 | 10,592 MiB |
| `q4_0` | 8192 | 45/90 | 16.0 秒 | 9,736 MiB |

`q4_0` 与 `f16` 相比没有变差（变好 3 题，变差 3 题）。不旋转则明显变差（变好 1 题，变差 9 题）。用 `q4_0` 时，8192 token 的原文窗口比 `f16` 的 4096 还省显存。节省 0.3–0.9 GB，因为 PHOTON 已把长输入的大部分换成 latent，显存主要被权重（约 8.6 GB）占用。在相似记录中查找的 72 题和换了说法的 20 题，`q8_0`、`q4_0` 与 `f16` 答对的数量相同（65/72、19/20）。

在 RTX 4070（12 GB，Windows，其他应用占用 1.5–2.2 GB）上，所有设置都没有溢出到共享内存。`f16` 4096 token 为 41/90（中位数 6.5 秒），`q4_0` 4096 为 39/90（6.4 秒），`q4_0` 8192 为 37/90（10.2 秒）；整个 GPU 的显存峰值分别为 11.5、11.0、11.4 GB。两块 GPU 合计，`q4_0` 与 `f16` 相比变好 6 题、变差 8 题；8192 token 的窗口在两块 GPU 上都没有提升（L4 上的 45/90 在 4070 上为 37/90）。`--kv-type q4_0` 用来腾出显存，而不是用来答对更多题。

## 选择 GGUF 并转换为 `.photon`

1. 在终端运行 `./shino-engine`。
2. 出现 `GGUF>` 提示后，输入要转换的 GGUF 文件路径并按 Enter。路径中有空格时，也可以在提示符后直接输入，无需加引号。
3. 转换完成后会显示保存位置。输入文件为 `model.gguf` 时，默认保存为 `.photon/model.photon`。

也可以直接指定输入路径和输出文件。

~~~sh
./shino-engine "/path/to/model.gguf" --output model.photon
~~~

若层级权重存放在其他位置，可用 `--sidecar` 指定。

~~~sh
./shino-engine "/path/to/model.gguf" --sidecar "/path/to/hierarchy.gguf" --output model.photon
~~~

转换分片 GGUF 时，请将所有分片放在同一目录，然后选择任意一个分片。转换器会在不重新量化张量的情况下合并分片。转换过程中需要为合并后的 GGUF 预留临时磁盘空间。

转换器检查模型的原生 token 和连续潜在向量输入路径。对于依赖 token ID 的分层输入，层级使用后端的连续潜在向量路径，原文和生成使用原生 token ID。转换器使用 SHA-256 验证层级权重。若找不到匹配的权重，会通过 PyTorch 或原生后端校准层级权重，原模型权重保持固定。`--calibration-backend auto` 自动选择后端。使用启用了 CUDA 的构建时，`--calibration-device cuda` 可在 GPU 上校准。转换在保存文件后结束。

要在转换前检查新模型架构的兼容性，请使用上面构建的工作程序：

```sh
.build/photon-core check-portable "/path/to/model.gguf"
```

请使用未分片的 GGUF。该命令在 CPU 上加载模型，检查原生 token 输入和连续潜在向量输入，不进行训练，也不生成 `.photon` 模型包。通过检查不代表模型的推理质量达标。`converter.py inspect` 只读取 GGUF 元数据：即使显示了嵌入张量，也不表示此项检查一定能通过。

## 启动引擎

将生成的文件传给 `chat`。已有的 `.photon` 文件也可用相同方式启动。

~~~sh
./shino-engine chat .photon/model.photon
~~~

启动后，在 `You>` 输入消息并按 Enter，回复会在 `Shino Engine>` 后流式显示。默认使用 CPU。使用兼容的 CUDA 构建时，可按如下方式启用 GPU。

~~~sh
./shino-engine chat .photon/model.photon --device cuda
~~~

首次启动会验证权重，并默认解包到 `.photon/bundles`。请预留一份权重所需的额外磁盘空间。用 `--bundle-cache` 修改缓存位置。

## 命令

| 命令或选项 | 用途 |
| --- | --- |
| `./shino-engine --help` | 查看转换选项 |
| `./shino-engine chat --help` | 查看启动选项 |
| `--output model.photon` | 指定转换后的文件名 |
| `--output-dir ./models` | 指定转换输出目录 |
| `--sidecar hierarchy.gguf` | 指定转换使用的层级权重 |
| `./shino-engine devices` | 列出检测到的推理设备与 GPU |
| `chat ... --prompt "你好" --max-tokens 128` | 生成一次回复后退出 |
| `chat ... --device cpu` / `--device cuda` / `--device gpu` | 选择推理设备（`gpu`：CUDA，否则为 Vulkan 等其他 GPU） |
| `chat ... --device cuda --tensor-split W0,W1` | 覆盖多 GPU 自动分配比例（高级） |
| `chat ... --device cuda --split-mode none --main-gpu 1` | 固定使用一块 GPU |
| `chat ... --threads 4 --context 8192` | 设置 CPU 线程数和上下文长度上限 |
| `chat ... --exact-tokens 8192` | 不超过此长度的输入不压缩、完整读取；更长的输入也保留这么多原文 token（默认 GPU 为 8192，CPU 为 1024，`0` 为关闭） |
| `chat ... --selector Qwen3-Embedding-0.6B-Q8_0.gguf` | 在长输入中，用小型嵌入模型代替默认的词向量，选出与问题意思相近的行并保留（可选，适用于 GPU） |
| `chat ... --selector ... --selector-resident` | 让嵌入模型一直保持加载（更快，但持续占用 GPU 内存） |
| `chat ... --line-rewrites FILE.json` | 也用事先生成的改写为各行排序 |
| `chat ... --search 4` | 在长输入中，允许模型在回答前按意思或文字重新搜索输入，最多这么多次（默认 0，关闭） |
| `chat ... --kv-type q4_0` | 用 4 位保存 KV 缓存（`q8_0` 为 8 位，默认 `f16`）。llama.cpp 会先旋转；LongBench v2 的正确率没有下降（用于腾出显存，不会答对更多） |
| `chat ... --bundle-cache ./cache` | 指定解包缓存位置 |
| `python3 converter.py inspect model.gguf` | 查看 GGUF 架构和张量元数据 |
| `/clear` | 清除当前对话历史 |
| `/exit` / `/quit` | 退出对话 |

[PHOTON 文件格式](PHOTON-FORMAT.md) · [面向 JSON Lines 应用的 CUDA 运行时](runtime/)

## 下载 PHOTON 模型（示例）

[Kiyo1130/Inkling2-mini-unlock-PHOTON](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON)

下载无需登录 Hugging Face。运行所需的后端可按 [Linux CUDA 安装说明](CUDA.md) 或上述 CPU 步骤构建；模型下载不含可执行文件。

## 许可证

[PHOTON Rebuilt Noncommercial No-Fee License](LICENSE) 适用于本项目的原创实现。非商业且免费的使用没有期限或规模限制。PHOTON 原始研究、llama.cpp 和模型权重适用各自的条款。

[富士通的 PHOTON 论文介绍](https://global.fujitsu/ja-jp/technology/research/article/topics/202606-photon-architecture) · [PHOTON 原始论文（ACL 2026）](https://aclanthology.org/2026.acl-long.1778/)
