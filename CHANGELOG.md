# Changelog / 更新履歴 / 更新日志

## α1.2 — 2026-12-08

- [PR #17](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/17) Windows向けCUDAビルドを追加。投稿者がWindows 11 ARM64（RTX Spark）で確認。Windows x64は未検証。 / Added Windows CUDA builds. Tested by the contributor on Windows 11 ARM64 (RTX Spark); Windows x64 is unverified. / 新增 Windows CUDA 构建。贡献者已在 Windows 11 ARM64（RTX Spark）上验证；Windows x64 尚未验证。

## α1.1.1 — 2026-12-07

[貢献者一覧 / Credits / 致谢](CREDITS.md)

- [PR #1](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/1) 一時ディレクトリがシンボリックリンクの場合のスモークテストを修正。 / Fixed smoke tests for symlinked temporary directories. / 修复临时目录为符号链接时的冒烟测试。
- [PR #2](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/2) Apple SiliconでCPUビルドに対応。 / Added CPU builds on Apple Silicon. / 支持 Apple Silicon CPU 构建。
- [PR #3](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/3) 短いコンテキストで自動校正できるよう修正。 / Fixed automatic calibration for short contexts. / 修复短上下文的自动校准。
- [PR #4](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/4) 読解差を再現する診断を追加（精度修正ではありません）。 / Added a reading diagnostic, not an accuracy fix. / 新增阅读诊断，不涉及精度修复。
- [PR #5](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/5) Windows ARM64とVulkanでの推論に対応。 / Added Windows ARM64 and Vulkan inference support. / 支持 Windows ARM64 和 Vulkan 推理。
- [PR #6](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/6) 64トークン境界での早期終了を再現する診断を追加。 / Added a diagnostic for early termination at the 64-token boundary. / 新增 64 token 边界提前结束的诊断。
- [PR #8](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/8) GGUFのネイティブ互換性を事前確認する手順を追加。 / Documented the native GGUF compatibility preflight. / 补充原生 GGUF 兼容性预检查说明。
- [PR #9](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/9) Apple Siliconで任意のMetalビルドに対応。 / Added opt-in Metal builds for Apple Silicon. / 为 Apple Silicon 新增可选的 Metal 构建。
- [PR #12](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/12) HierGenの計算用出力バッファを削減。プロセス全体のピークメモリ削減を示すものではありません。 / Reduced HierGen compute output buffers; this does not establish a reduction in peak process memory. / 减少 HierGen 计算输出缓冲区，不代表进程峰值内存下降。
- [PR #13](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/13) 階層重みの校正を改善。実モデルの長文読解への効果は未検証。 / Improved hierarchy-sidecar calibration; long-context reading gains on real models have not been verified. / 改进层级权重校准，尚未验证实际模型的长文本阅读效果。

- [PR #14](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/14) 長文検索の末尾取りこぼしを修正し、複数のチャット形式に対応。実モデルの読解スコアは未確認。 / Fixed end-of-window retrieval and added multiple chat formats; real-model reading accuracy is unverified. / 修复检索窗口末尾的遗漏并支持多种聊天格式；尚未验证实际模型的阅读准确率。
- [PR #15](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/15) MTP投機デコードを任意で利用できるように変更。既定では無効。実モデルの速度は未検証。 / Added opt-in MTP speculative decoding, disabled by default; real-model speed is unverified. / 添加可选的 MTP 投机解码，默认关闭；尚未验证实际模型的速度。

## α1.1 — 2026-12-07 | Linux CUDA

- 公開ソースだけで Inkling サンプルを使う [Linux CUDA セットアップ](CUDA.md)を追加。RTX 5090で全49層をGPUに載せ、短い日本語応答を確認。WindowsのCUDA動作は未検証。
- Added a [public-source Linux CUDA build](CUDA.md) for the Inkling sample. Verified all 49 layers ran on an RTX 5090 and produced a short Japanese response. Windows CUDA has not been tested.
- 添加示例模型的 [Linux CUDA 源码安装说明](CUDA.md)，并在 RTX 5090 上验证全部 49 层加载到 GPU 并生成简短的日语回复。尚未验证 Windows CUDA。

## α1.0 — 2026-12-07

### 日本語

- PHOTON Rebuiltの試験版を公開。対応するGGUFから `.photon` への変換器と、HierGen推論用ランタイムのソースを収録。
- 日本語・英語・中国語の導入手順と、Hugging FaceのInklingサンプルモデルページを掲載。
- 富士通の公式実装ではないことと、モデル変換後の応答品質および長文読解に関する既知の制約を明記。

### English

- Published the experimental PHOTON Rebuilt source, including conversion from compatible GGUF models to `.photon` and a HierGen inference runtime.
- Added Japanese, English, and Simplified Chinese setup guides and a link to the Inkling sample model page on Hugging Face.
- Clarified that the implementation is unofficial and documented known limitations in conversion quality and long-context comprehension.

### 简体中文

- 发布 PHOTON Rebuilt 试验版源码，包括将兼容 GGUF 转换为 `.photon` 的转换器及 HierGen 推理运行时。
- 添加日语、英语和简体中文安装说明，以及 Hugging Face 上的 Inkling 示例模型页面链接。
- 明确本实现并非富士通官方项目，并说明模型转换后的回答质量和长文本理解方面的已知限制。
