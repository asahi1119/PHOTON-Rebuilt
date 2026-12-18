# PHOTON Rebuilt

本再構築実装は、富士通人工知能研究所の市川佑馬博士より、**非商用かつ無償での利用に限る**条件で公開の許可をいただいています。

PHOTON Rebuiltは、PHOTONの公開論文を参考にした独自実装です。  
これは富士通の公式ではなく、“非公式”です。

[English](README.md) · [简体中文](README.zh-CN.md) · [更新履歴](CHANGELOG.md) · [クレジット](CREDITS.md) · [PHOTON-Adapter](PHOTON-ADAPTER.md)

PHOTON Rebuiltは、対応するGGUFテキストモデルを `.photon` に変換し、PHOTON HierGenでローカル推論を行うプロジェクトです。**Shino Engine** は、`.photon` を実行するランタイムです。元モデルの重み、階層追加重み、実行設定を一つのファイルに収録します。元の重みはバイト単位でそのまま格納します。

## α1.4 (experimental prerelease)

[α1.4のリリースノート](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/releases/tag/v1.4-alpha) · [更新履歴](CHANGELOG.md)

次のオプションで、アーカイブ済みのユーザーロールヘッダを、学習済みHierGenの潜在行より先に局所デコーダへ渡せます。

```bash
python photon.py chat model.photon --header-first
```

新版ワーカーと学習済み変換器を含むバンドルが必要です。原文検索と既定動作は従来どおりです。確認したInklingでは、チャットテンプレートのロール境界を示す2トークンを追加します。圧縮されない短文と、ツール宣言または進行中のターンの前置きが保持される場合は、従来の経路を使います。

既評価のLongBench v2開発60問では、公開CLIの正答数はα1.3の15問から、α1.4で `--header-first` を指定した場合の19問になりました（+6.67ポイント、対応95% CI −1.67〜+16.67）。一般的な精度向上は未確認です。タスクヘッダ全体と明示的な原文復元範囲を使う実験は、[凍結研究版の再現手順](research/header-first-replay/)に分けています。

過去のリリースについては[更新履歴](CHANGELOG.md)をご覧ください。

これは試験版です。不具合が発生する可能性があります。

現在、以下の不具合・制約を確認しています。

- 一部のモデルで変換が正常に行われず、変換後の応答品質が低下することがあります。
- 推論エンジンの不具合により、長文読解の精度が低下することがあります（[長い文章を読む](#長い文章を読む--exact-tokens)の設定で改善しました）。

これらの不具合を修正するプルリクエストを歓迎します。

## Linuxでの準備（CPU）

Git、CMake 3.20以降、`gcc` と `g++` を含むC/C++17ツールチェーン、`venv` が使えるPython 3.11以降をインストールします。以下の手順でリポジトリを取得し、同じリビジョンのllama.cppを使って変換器とShino Engineが共用するネイティブワーカーをビルドします。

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

同じCLIから変換とチャットを実行できます。どちらも `.build/photon-core` を使います。別の対応ビルドを使う場合は、`--llama-source` と `--llama-lib` に対応するソースと共有ライブラリを指定してください。

LinuxのCPU版は公開されているllama.cppからビルドできます。[ベンチマーク向けJSON Linesワーカー](runtime/)は別の実行経路です。

## Linuxでの準備（CUDA）

公開サンプル用バックエンドは、[Linux CUDAセットアップ](CUDA.md)の手順で公開ソースからビルドできます。

## 複数GPUで動かす

`--device cuda` を指定すると、ネイティブバックエンドから見えるCUDA GPUをすべて使い、モデルをレイヤー単位で分散します。既定では各GPUの空きメモリ量に応じて自動配分するため、容量の異なるGPUを混在させても追加指定は不要です。ループ層で論理レイヤー数が増えるモデルでは、物理ブロック単位で配分するため、ウェイトがすべて1枚目のGPUに集中しません。使用するGPUを絞る場合は、起動前に `CUDA_VISIBLE_DEVICES` を設定します。

~~~sh
./shino-engine devices
./shino-engine chat model.photon --device cuda
./shino-engine chat model.photon --device cuda --split-mode none --main-gpu 1
~~~

- `devices` はネイティブワーカーが検出した推論バックエンドとGPUを一覧表示します。
- `--gpu-layers N` はGPUへ載せるレイヤー数を指定します。既定は全レイヤーです。
- `--split-mode layer|none` は複数GPUへの分散方法を指定します。既定の `layer` が安全です。`none` は1枚のGPUにまとめます。
- `--main-gpu N` は `--split-mode none` のときに使うGPUを指定します。
- `--tensor-split W0,W1` は自動配分を上書きします（上級者向け）。値はllama.cppの論理レイヤー数に対応し、ループ層モデルでは拡張されるため、通常は自動配分の方が適切です。

## macOSでの準備（Apple Silicon CPU）

Xcode Command Line Tools、CMake 3.20以降、Python 3.11以降を用意します。LinuxのCPU手順にある `python -m pip install ../llama.cpp/gguf-py` までを実行し、仮想環境と指定リビジョンのllama.cppを準備します。次のコマンドで、変換とチャットに使うCPUワーカー `.build/photon-core` をビルドします。

~~~sh
python build.py --llama-source ../llama.cpp
~~~

Apple SiliconでMetalを使う場合は、CPU版とは別のワーカーをビルドし、既存の `.photon` モデルを開くときに指定します。

~~~sh
python build.py --llama-source ../llama.cpp --metal --output .build/photon-core-metal
./shino-engine chat model.photon --worker .build/photon-core-metal --device gpu
~~~

既定のビルドと実行デバイスはCPUのままです。Metalが利用できても、すべてのGGUFと階層追加重みの組み合わせで動作するとは限りません。

## Windows x64での準備（CPU）

Python 3.12と `py` ランチャー、Git、CMake 3.20以降、Visual Studio Build Toolsの「C++によるデスクトップ開発」をインストールします。PowerShellでリポジトリを取得し、Windows用のネイティブワーカーをビルドします。

~~~powershell
git clone https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver.git PHOTON-Rebuilt
Set-Location PHOTON-Rebuilt
py -3.12 -m pip install numpy jinja2
git clone https://github.com/ggml-org/llama.cpp.git ..\llama.cpp
git -C ..\llama.cpp checkout 527b67126edabbaec810786ef4ffa98046f6e7b0
py -3.12 -m pip install ..\llama.cpp\gguf-py
py -3.12 .\build.py --llama-source ..\llama.cpp
~~~

MSYS2 UCRT64のGCCでビルドする場合は、`gcc`、`g++`、`ninja`、`cmake` にPATHを通し、最初のビルドの前にPowerShellで `$env:CMAKE_GENERATOR = 'Ninja'`、`$env:CC = 'gcc'`、`$env:CXX = 'g++'` を設定します。その後は同じ `build.py` コマンドを実行できます。実行時もUCRT64の `bin` をPATHに含めます。

次のコマンドで変換を開始し、`GGUF>` にファイルのパスを入力します。既定の出力名を使った場合、入力が `model.gguf` なら、2行目でそのファイルを開けます。

~~~powershell
py -3.12 .\shino-engine
py -3.12 .\shino-engine chat .\.photon\model.photon --device cpu
~~~

以下のLinux向けの例をWindowsで実行する場合は、`./shino-engine` を `py -3.12 .\shino-engine` に置き換えてください。

PyTorchとTransformersは、PyTorchによる校正を使う場合にインストールしてください。ネイティブ校正と変換済みバンドルは上の基本依存関係で動作します。

## Windows ARM64、Vulkan、CUDAでの準備

Windows on ARMでは、Python 3.12とCMakeのARM64版、Visual Studio Build ToolsのC++ ARM64ビルドツールをインストールします。`build.py` は、実行したPythonと同じアーキテクチャ向けにワーカーをビルドします。VulkanでGPUを使う場合は、[Vulkan SDK](https://vulkan.lunarg.com/sdk/home)もインストールし、`--vulkan` を付けます。Vulkan版のビルドは入れ子になったパスがWindowsの260文字の上限に近づくため、`C:\src\PHOTON-Rebuilt` のような短い場所に取得してください。

~~~powershell
py -3.12 .\build.py --llama-source ..\llama.cpp --vulkan
py -3.12 .\shino-engine chat .\.photon\model.photon --device gpu
~~~

`--device gpu` はCUDAのGPUを優先し、なければllama.cppが最初に見つけたほかのGPU（内蔵GPUを含む）を使います。`--device cuda` はCUDAのGPUだけを使います。モダンスタンバイ対応のノートPCでは、画面が消えるとWindowsがGPUのメモリをシステムメモリへ移すため、GPUで動かしている間は画面を消さないでください。

公開Inklingサンプルは、この手順でNVIDIA RTX Spark N1X（Windows 11 ARM64、Vulkan SDK 1.4.363.0）上で49/49層をGPUに載せて動作しました。これは起動と生成の確認で、速度やモデル品質のベンチマークではありません。

MSYS2 UCRT64のGCC（上記）でもVulkan版をビルドできます。その場合はVulkan SDKの代わりに `mingw-w64-ucrt-x86_64-vulkan-headers`、`mingw-w64-ucrt-x86_64-vulkan-loader`、`mingw-w64-ucrt-x86_64-shaderc` を入れておきます。`VULKAN_SDK` が未設定で `glslc` がPATHにあれば、そのUCRT64を自動で参照します。この方法では、日本語を含む場所でもビルドできました。RTX 4070（12 GB）とRyzen 7 5700X（Windows 11 x64）で、Qwen3.8 27B IQ2_Sの生成速度はCPUの約3トークン/秒から約36トークン/秒になりました。2,266トークンの入力では、通常推論の最初のトークンまでが約142秒から約2.4秒、PHOTON推論では約6.9秒から約0.6秒です。初めて起動したときは、GPU用シェーダーの準備に1分ほどかかることがあります。

代わりにCUDAでNVIDIAのGPUを使う場合は、Visual Studio Build Toolsの後に[CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)をインストールし（Visual Studioとの連携も入ります）、`--cuda` を付けます。Windows on ARMではCUDA Toolkit 13.4以降の `arm64` 版のインストーラーを使います。インストール後は、`CUDA_PATH` などの環境変数が入るように新しいターミナルを開いてください。ARM64では見つかったGPU向けにCUDAのカーネルをコンパイルするため、ビルドに数分かかります。

~~~powershell
py -3.12 .\build.py --llama-source ..\llama.cpp --cuda
py -3.12 .\shino-engine chat .\.photon\model.photon --device cuda
~~~

ワーカーはCUDAランタイムとcuBLASのDLLを `PATH` から読み込みます（CUDA Toolkitのインストーラーが `PATH` に追加します）。同じRTX Spark N1XとCUDA Toolkit 13.5.1で、公開Inklingサンプルは49/49層をGPUに載せて動作し、生成は毎秒約49トークンでした（Vulkanでは約34トークン）。

## 長い文章を読む（`--exact-tokens`）

PHOTONは長い入力を64トークンごとの要約にして速く読みますが、要約には文章の中身がほとんど残りません。そのため、`--exact-tokens` 以下の長さの入力は要約せず、元のモデルと同じように全文を読みます。それより長い入力では、質問と意味の近い行、質問と同じ言葉を含む行、珍しい内容の行、文章全体から均等に選んだ行を、このトークン数まで原文のまま残します。回答も、この範囲に収まるうちは原文のまま保ちます。既定値はGPUで8192、CPUで1024です。`--exact-tokens 0` で以前の動作に戻ります。

約3,000・8,000・16,000トークンの点検記録と文章で、異常の件数、異常のある記録番号の列挙、特別な出来事、最初の記録、話題を問う30問をGPUで試しました。

| 方式 | 正答率 | 最初のトークンまで（約16,000トークン） |
| --- | --- | --- |
| 元のモデル（全文） | 0.87 | 約17.5秒 |
| 以前のPHOTON | 0.35 | 約1.2秒 |
| `--exact-tokens 8192`（既定） | 0.87 | 約9.8秒 |
| `--exact-tokens 4096` | 0.87 | 約5.4秒 |

全文を読む長さの会話では、前のターンまでを読んだ状態をメモリに残し、次の質問では新しく増えた部分だけを読みます。約5,900トークンの文書について3回続けて質問したところ、2回目以降の最初のトークンまでが約6秒から約1秒になり、回答は読み直した場合と同じでした。保存する状態は8,192トークンで1 GB未満です。

### 意味の近い行を選ぶ（単語ベクトル、`--selector`）

質問が文書と違う言葉で書かれていると（例：文書は「水道管が破裂し」、質問は「水があふれて」）、言葉の一致では答えの行を見つけられません。そこで `--exact-tokens` より長い入力では、残すトークンの一部を、質問と意味が近い行に使います。

- 既定では、メインモデル自身の単語ベクトル（入力と出力の埋め込み表）で各行と質問の意味の近さを測り、残すトークンの半分に使います。追加のダウンロードもGPUも不要で、1,000行の文書でもCPUで0.2秒ほどです。
- `--selector` に小さな埋め込みモデルを指定すると、意味の近さをより正確に測ります（残すトークンの8分の3）。使えるのは [Qwen/Qwen3-Embedding-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) の `Qwen3-Embedding-0.6B-Q8_0.gguf`（約640 MB）です。モデルは使うときだけ読み込み、すぐに解放するので、常にGPUメモリを使うことはありません。同じ文書に続けて質問した場合は、各行の計算結果を使い回します。CPUでは1回に数十秒かかるため、GPUでの使用をおすすめします。
- GPUメモリに余裕があれば、大きい [Qwen3-Embedding-4B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF) の `Qwen3-Embedding-4B-Q8_0.gguf`（約4.3 GB）も使えます。`--selector-resident` を付けると、埋め込みモデルを読み込んだままにして、並べ替えのたびに読み込み直しません（速くなりますが、その分GPUメモリを使います。L4で `--exact-tokens 2048` のとき、GPUメモリの最大使用量は単語ベクトルで約9.8 GB、0.6Bを読み込んだままで約10.7 GB、4Bでは約14.5 GBでした。12 GBのGPUで4Bは使えません）。
- 埋め込みモデルには、質問の言い換えに合わせた指示文「Given a question that describes something in other, everyday words, retrieve the line of the text that records it」を渡します（下の `--search` の288問の測定で決めました。それより前の表の `--selector` の数値は、Qwenの汎用の指示文によるものです）。
- `--line-rewrites FILE.json` に `{"行の文字列": ["言い換え", ...]}` を渡すと、各行はその行と言い換えのうち質問に一番近いもので並べられます（doc2query、Nogueira ほか 2019）。言い換えは別のモデルで前もって作っておきます。

~~~sh
./shino-engine chat .photon/model.photon --device gpu --selector Qwen3-Embedding-0.6B-Q8_0.gguf
~~~

作業記録で、出来事を別の言葉で尋ねる48問をGPUで試しました。「意味で選ばない」は、単語ベクトルを使わない以前の動作です。

| 文書 | 方式 | 正答 | 最初のトークンまで |
| --- | --- | --- | --- |
| 300行（約6,900トークン） | 元のモデル（全文） | 44/48 | 約7.2秒 |
| 〃 | `--exact-tokens 1024`（CPUの既定の長さ）、意味で選ばない → 単語ベクトル | 18/48 → 31/48 | 約1.7秒 |
| 〃 | `--exact-tokens 2048`、意味で選ばない → 単語ベクトル | 32/48 → 41/48 | 約2.8秒 |
| 〃 | `--exact-tokens 2048 --selector ...` | 46/48 | 約3.1秒 |
| 1,000行（約22,000トークン） | 元のモデル（全文） | 42/48 | 約27.7秒 |
| 〃 | 既定（`--exact-tokens 8192`）、意味で選ばない → 単語ベクトル | 37/48 → 44/48 | 約10.5秒 |
| 〃 | 既定＋`--selector ...` | 46/48 | 約10.8秒 |

上の30問のうち約8,000・16,000トークンの20問（`--exact-tokens 2048` と `4096`）では、単語ベクトルや `--selector` を使っても正答率は変わりませんでした。

### モデルに探し直させる（`--search`）

正確に残した行の中に、質問に必要な行がないこともあります。`--search N`（1〜8）を指定すると、長い入力の最後に短い案内が付き、モデルは答える前に `_search <言葉>` と書けるようになります。エンジンは、その言葉と意味の近い入力中の10行をユーザーの発言として返します（並べ方は単語ベクトル、`--selector` を指定した場合はその埋め込みモデル）。モデルは別の言葉で探し直すか、答えます。`_grep <文字>` と書けば、その文字をそのまま含む行も探せます（`a|b` でどちらか）。これはARC（Dang ほか 2026、arXiv:2607.25066）が保管した文書を読むやり方です。質問そのものの行は結果に入れません。N回探したあとは答えます。表示されるのは答えだけです。既定では無効（`--search 0`）で、全文を読む入力には影響しません。

~~~sh
./shino-engine chat .photon/model.photon --device gpu --search 4
~~~

上の300行の作業記録への48問を `--exact-tokens 2048` で試しました。最初のトークンは検索のあとに出ます。

| GPU | 方式 | 正答 | 最初のトークンまで |
| --- | --- | --- | --- |
| RTX 4070 | 単語ベクトル | 40/48 | 約2.6秒 |
| 〃 | 単語ベクトル＋`--search 4` | 47/48 | 約3.0秒 |
| T4（Google Colab） | 単語ベクトル | 41/48 | 約9.8秒 |
| 〃 | 単語ベクトル＋`--search 4` | 45/48 | 約12.4秒 |
| 〃 | `--selector ...` | 44/48 | 約10.1秒 |
| 〃 | `--selector ...`＋`--search 4` | 45/48 | 約12.9秒 |

どちらのGPUでも、一覧からロッカー番号を探す24問は `--search` の有無にかかわらず全問正解でした。検索は1問あたり平均1.1〜1.2回で、ほとんど `_search` でした（`_grep` はT4で1回）。

`_grep` を加えた案内で、モデルが探す言葉が変わりました（「お礼のメッセージ」に「お礼 感謝 手紙」など）。RTX 4070では、`--search 4` が44/48（同じエンジンで案内だけ以前のもの）から47/48になりました。一方T4では、`_grep` のない以前の版が47/48でした。この48問での2〜3問の差は、GPUや実行による違いの範囲です。まだ外れるのは、どの検索でも見つからない言い換え（ハチの巣を「虫のすみか」と聞く）と、正しい行が1番目に出ても、モデルが似た別の行を選ぶ問題です。

T4では、言い換えた質問を240問増やした288問でも測りました（文書はどれも300行、`--exact-tokens 2048`）。単語ベクトルだけでは236/288（82%）、`--search 4` では269/288（93%）でした。検索で正解に変わったのは36問、反対に間違いに変わったのは3問です。案内だけ以前のものにしたエンジンは268/288で、案内の書き方による差はありませんでした。最初の2つのどちらかで外れた55問を、文書全体をそのまま読む設定（`--exact-tokens 16384`、1問約28秒）で解くと、48問が正解でした。全文を読めば288問中281問ほど（ほかの問題も正解と仮定）になるので、検索はその差の4分の3ほどを埋めています。検索のあとも外れる問題の多くは、質問の言葉のまま探したものです（壁の塗り替えを「建物の色」で探すなど）。なお1問（「品物の数が書いてある数と違っていた」）は、文書に当てはまる行が3つあり、答えが1つに決まりませんでした。

外れる問題の多くは、どの検索でも正しい行が上位10行に入らないものでした（「足元を光らせる手入れ」で「床にワックス」の行など）。そこで並べ方を変えて、同じ288問をL4（Google Colab）で測りました（`--exact-tokens 2048`、`--search 4`）。

| 並べ方 | 正答 | 最初のトークンまで |
| --- | --- | --- |
| 単語ベクトル | 272/288 | 約4.4秒 |
| 単語ベクトル＋`--line-rewrites`（Qwen3-8Bが各行を3通りに言い換えたもの） | 279/288 | 約4.4秒 |
| `--selector` 0.6B（`--selector-resident` なら約4.4秒） | 283/288 | 約5.0秒 |
| `--selector` 4B、Qwenの汎用の指示文 | 278/288 | 約4.4秒 |
| `--selector` 4B `--selector-resident` | 286/288 | 約4.4秒 |
| 〃、`--search` なし | 283/288 | 約3.4秒 |
| 〃、`--exact-tokens 1024` | 283/288 | 約3.0秒 |
| `--selector` 8B | 285/288 | 約9.5秒 |

4Bでは、単語ベクトルに比べて14問が正解に変わり、間違いに変わった問題はありませんでした。全文を読む場合（約281/288）も上回ります。ただし指示文はこの288問で3つの案から選んだものです。選ぶのに使っていない問題（1,000行の文書への48問、ロッカー番号の24問）では、単語ベクトルが44/48と24/24、4Bが45/48と24/24で、差はありませんでした。

### 質問を文書の前に書いた場合

`--exact-tokens` より長い入力で、最後の段落が質問や依頼に見えず（「？」「ください」「〜して」などがない）、最初の段落が質問に見えるときは、最初の段落（最初の空行まで、最大128トークン）を質問として扱います。その段落は原文のまま残し、入力の最後にもう一度置きます。長い文書の前にある質問は、モデルが見失いやすいためです。

| 文書（質問は先頭） | 方式 | 正答 | 最初のトークンまで |
| --- | --- | --- | --- |
| 300行、`--exact-tokens 2048` | 元のモデル（全文） | 44/48 | 約7.0秒 |
| 〃 | 質問をもう一度置く前 → 後（意味で選ばない） | 31/48 → 32/48 | 約2.7秒 |
| 〃 | 既定（単語ベクトル） | 42/48 | 約2.8秒 |
| 〃 | `--selector` 付き、前 → 後 | 45/48 → 47/48 | 約3.1秒 |
| 700行（約15,500トークン）、既定 | 元のモデル（全文） | 36/48 | 約18.6秒 |
| 〃 | 質問をもう一度置く前 → 後（意味で選ばない） | 38/48 → 45/48 | 約10.0秒 |
| 〃 | 既定（単語ベクトル） | 48/48 | 約10.1秒 |
| 〃 | `--selector` 付き、前 → 後 | 38/48 → 47/48 | 約10.5秒 |

### 文書の後に選択肢つきの質問がある場合

長い文書の後の依頼は、最後の段落だけとは限りません。質問、その選択肢、答え方の指定の順に並ぶこともあります。これまでは原文のまま残す行を最後の行（「Format your response as follows…」）だけで選んでいたため、質問と選択肢が窓から落ちることがありました。今は、依頼の段落を末尾から 1,024 トークン（または `--exact-tokens` の半分）までさかのぼり、疑問符のある段落（なければ依頼に読める段落）を探します。そこから後ろは原文のまま残し、その質問で行を選びます。

LongBench v2 の short から無作為に選んだ 90 問（seed 1、4 択なので当てずっぽうは 22.5 問）を、L4（Google Colab）で単語ベクトルを使って測りました。

| 設定 | 修正前 | 修正後 | 1 問あたり |
| --- | --- | --- | --- |
| `--exact-tokens 2048`、`--search` なし | 19/90 | 30/90 | 約 4.2 秒 |
| `--exact-tokens 2048`、`--search 4` | 35/90 | 39/90 | 約 7.7 秒 |
| 〃、`--selector` 0.6B | 27/90 | 37/90 | 約 8.4 秒 |
| `--exact-tokens 4096`、`--search 4` | — | 43/90 | 約 10.6 秒 |

入力のほぼ全部を原文のまま読む設定（`--exact-tokens 32768`、修正前）は 41/90、約 41 秒でした。偶然ではないとはっきり言えるのは `--search` なしの改善だけです（良くなった 18 問、悪くなった 7 問）。ほかの差は 90 問では区別できません。

### KV キャッシュを小さくする（`--kv-type`）

`--kv-type q4_0` は、生成に使う Key と Value を 16 ビットではなく 4 ビットで保存します（`q8_0` は 8 ビット、既定は `f16`）。llama.cpp は量子化する Key と Value を保存の前に Walsh-Hadamard 行列で回転させるので、飛び抜けて大きいチャンネルが 1 つあっても、ブロック全体の目盛りがそれに引きずられません（TurboQuant など、回転を使う KV 量子化と同じ考え方です）。CUDA の flash attention が対応しているのは、Key と Value が同じ型の `f16`・`q8_0`・`q4_0` です。`q8_0/q4_0`（Key/Value）のように型を分けるには、`GGML_CUDA_FA_ALL_QUANTS` を付けて llama.cpp を組み立てる必要があります。

上と同じ LongBench v2 の 90 問、単語ベクトルと `--search 4`、L4 での結果です。

| KV キャッシュ | `--exact-tokens` | 正答 | 1 問の中央値 | GPU メモリの最大 |
| --- | --- | --- | --- | --- |
| `f16` | 4096 | 43/90 | 10.5 秒 | 10,076 MiB |
| `q8_0` | 4096 | 42/90 | 10.4 秒 | 9,740 MiB |
| `q4_0` | 4096 | 43/90 | 10.6 秒 | 9,556 MiB |
| `q4_0`、回転なし（`LLAMA_ATTN_ROT_DISABLE=1`） | 4096 | 35/90 | 10.3 秒 | 9,548 MiB |
| `f16` | 8192 | 42/90 | 15.9 秒 | 10,592 MiB |
| `q4_0` | 8192 | 45/90 | 16.0 秒 | 9,736 MiB |

`q4_0` は `f16` と比べて落ちませんでした（良くなった 3 問、悪くなった 3 問）。回転なしでは、はっきり落ちました（良くなった 1 問、悪くなった 9 問）。`q4_0` なら、原文の窓 8192 トークンでも `f16` の 4096 より少ないメモリで済みます。減る量は 0.3〜0.9 GB です。PHOTON は長い入力の大部分をすでに latent に置き換えていて、メモリの大半はモデルの重み（約 8.6 GB）だからです。似た記録の中から探す 72 問と、言い換えた 20 問の探し物は、`q8_0`・`q4_0` でも `f16` と同じ数だけ正解しました（65/72、19/20）。

RTX 4070（12 GB、Windows。ほかのアプリが 1.5〜2.2 GB 使用）でも、どの設定も共有メモリにあふれずに入りました。`f16` で 4096 トークンは 41/90（中央値 6.5 秒）、`q4_0` で 4096 は 39/90（6.4 秒）、`q4_0` で 8192 は 37/90（10.2 秒）で、GPU 全体の最大使用量は 11.5、11.0、11.4 GB でした。2 台の GPU を合わせて数えると、`q4_0` は `f16` と比べて良くなった問題が 6、悪くなった問題が 8 で、原文の窓を 8192 にしてもどちらの GPU でも上がりませんでした（L4 の 45/90 は 4070 では 37/90）。`--kv-type q4_0` は、正答を増やすためではなく、GPU メモリに余裕を作るために使ってください。

## GGUFを選択して `.photon` に変換する

1. ターミナルで `./shino-engine` を実行します。
2. `GGUF>` と表示されたら、変換したいGGUFのパスを入力してEnterを押します。パスに空白があっても、ここでは引用符を付けずに入力できます。
3. 変換が終わると保存先が表示されます。入力が `model.gguf` なら、既定の保存先は `.photon/model.photon` です。

パスと保存先をコマンドで直接指定することもできます。

~~~sh
./shino-engine "/path/to/model.gguf" --output model.photon
~~~

階層追加重みを別の場所に置いている場合は `--sidecar` で指定します。

~~~sh
./shino-engine "/path/to/model.gguf" --sidecar "/path/to/hierarchy.gguf" --output model.photon
~~~

分割GGUFは全パートを同じディレクトリに置き、いずれかのパートを選択します。テンソルは再量子化せずに統合します。変換中は、統合後のGGUF 1個分の一時ディスク容量も必要です。

変換器は、モデルが通常のトークン入力と連続潜在ベクトルの入力を処理できることを確認します。トークンIDに依存する層を持つモデルでは、階層にはバックエンドの連続潜在経路を使い、原文と生成にはトークンIDを使います。階層追加重みは元のGGUFのSHA-256で照合します。一致する重みがなければ、元の重みを固定したまま追加重みをPyTorchまたはネイティブバックエンドで校正します。自動選択は `--calibration-backend auto`、CUDA対応ビルドでのGPU校正は `--calibration-device cuda` です。変換は `.photon` の保存で終了します。

変換前に新しいモデルアーキテクチャとの互換性を確認するには、上でビルドしたワーカーを使います。

```sh
.build/photon-core check-portable "/path/to/model.gguf"
```

この確認には分割されていないGGUFを使います。モデルをCPUに読み込み、通常のトークン入力と連続潜在ベクトル入力の両方を検査します。追加学習や `.photon` の書き出しは行いません。通過しても推論精度を保証するものではありません。`converter.py inspect` はメタデータのみを読むため、埋め込みテンソルが表示されても、この確認を通るとは限りません。

## エンジンを起動する

手順どおりに対話式で変換した場合は、生成されたファイルを `chat` に渡します。配布済みの `.photon` ファイルも同じコマンドで開けます。

~~~sh
./shino-engine chat .photon/model.photon
~~~

起動後は `You>` にメッセージを入力してEnterを押すと、`Shino Engine>` に応答が流れます。既定ではCPUを使用します。CUDA対応ビルドでGPUを使う場合は、次のように指定します。

~~~sh
./shino-engine chat .photon/model.photon --device cuda
~~~

初回は重みを検証し、既定で `.photon/bundles` に展開します。重みのコピー分の空き容量が必要です。保存先は `--bundle-cache` で変更できます。

## コマンド一覧

| コマンド・オプション | 用途 |
| --- | --- |
| `./shino-engine --help` | 変換オプションを表示 |
| `./shino-engine chat --help` | 起動オプションを表示 |
| `--output model.photon` | 変換後のファイル名を指定 |
| `--output-dir ./models` | 変換後のファイルの保存先を指定 |
| `--sidecar hierarchy.gguf` | 変換に使う階層追加重みを指定 |
| `./shino-engine devices` | 検出された推論デバイスとGPUを一覧表示 |
| `chat ... --prompt "こんにちは" --max-tokens 128` | 1回だけ応答を生成して終了 |
| `chat ... --device cpu` / `--device cuda` / `--device gpu` | 推論デバイスを選択（`gpu`: CUDA、なければVulkanなどほかのGPU） |
| `chat ... --device cuda --tensor-split W0,W1` | 複数GPUの自動配分を上書き（上級者向け） |
| `chat ... --device cuda --split-mode none --main-gpu 1` | 1枚のGPUに固定 |
| `chat ... --threads 4 --context 8192` | CPUスレッド数とコンテキスト長の上限を指定 |
| `chat ... --exact-tokens 8192` | この長さまでの入力は圧縮せずに全文を読み、より長い入力でもこのトークン数だけ原文を残す（既定はGPUで8192、CPUで1024、`0` で無効） |
| `chat ... --selector Qwen3-Embedding-0.6B-Q8_0.gguf` | 長い入力で、質問と意味の近い行を、既定の単語ベクトルの代わりに小さな埋め込みモデルで選んで残す（任意、GPU向け） |
| `chat ... --selector ... --selector-resident` | 埋め込みモデルを読み込んだままにする（速いが、GPUメモリを使い続ける） |
| `chat ... --line-rewrites FILE.json` | 各行を、前もって作った言い換えとも比べて並べる |
| `chat ... --search 4` | 長い入力で、答える前にモデルが意味や文字で入力を探し直せるようにする（回数の上限。既定0で無効） |
| `chat ... --kv-type q4_0` | KV キャッシュを 4 ビットで持つ（`q8_0` は 8 ビット、既定は `f16`）。llama.cpp が先に回転させる。LongBench v2 の正答率は落ちなかった（メモリに余裕を作るためで、正答は増えない） |
| `chat ... --bundle-cache ./cache` | 推論時の展開キャッシュを指定 |
| `python3 converter.py inspect model.gguf` | GGUFのアーキテクチャやテンソル情報を表示 |
| `/clear` | チャット中の会話履歴を消去 |
| `/exit` / `/quit` | チャットを終了 |

[PHOTONファイル形式](PHOTON-FORMAT.md) · [JSON Lines連携用のCUDAランタイム](runtime/)

## ダウンロードモデル（サンプル）

[Kiyo1130/Inkling2-mini-unlock-PHOTON](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON)

ダウンロードにHugging Faceへのログインは不要です。実行用バックエンドは、[Linux CUDAセットアップ](CUDA.md)または上記のCPU手順でビルドしてください。モデルに実行ファイルは同梱していません。

## ライセンス

[PHOTON Rebuilt Noncommercial No-Fee License](LICENSE) は、このプロジェクト独自の実装に適用されます。非商用かつ無償の利用には期間・規模の上限がありません。原論文のPHOTON技術、llama.cpp、モデル重みにはそれぞれの条件が適用されます。

[富士通によるPHOTONの論文紹介](https://global.fujitsu/ja-jp/technology/research/article/topics/202606-photon-architecture) · [PHOTON原論文（ACL 2026）](https://aclanthology.org/2026.acl-long.1778/)
