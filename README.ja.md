# PHOTON Rebuilt

本再構築実装は、富士通人工知能研究所の市川佑馬博士より、**非商用かつ無償での利用に限る**条件で公開の許可をいただいています。

PHOTON Rebuiltは、PHOTONの公開論文を参考にした独自実装です。  
これは富士通の公式ではなく、“非公式”です。

[English](README.md) · [简体中文](README.zh-CN.md) · [更新履歴](CHANGELOG.md)

PHOTON Rebuiltは、対応するGGUFテキストモデルを `.photon` に変換し、PHOTON HierGenでローカル推論を行うプロジェクトです。**Shino Engine** は、`.photon` を実行するランタイムです。元モデルの重み、階層追加重み、実行設定を一つのファイルに収録します。元の重みはバイト単位でそのまま格納します。

## α1.1（試験版）

α1.1では、公開Inklingサンプル（`.photon`）をLinux上でCUDA推論できるようになりました。[CUDAセットアップ](CUDA.md)をご覧ください。

これは試験版です。動作は保証しません。

現在、以下の不具合を確認しています。

- 一部のモデルで変換が正常に行われず、変換後の応答品質が低下することがあります。
- 推論エンジンの不具合により、長文読解の精度が低下することがあります。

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
| `chat ... --prompt "こんにちは" --max-tokens 128` | 1回だけ応答を生成して終了 |
| `chat ... --device cpu` / `--device cuda` | 推論デバイスを選択 |
| `chat ... --threads 4 --context 8192` | CPUスレッド数とコンテキスト長の上限を指定 |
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
