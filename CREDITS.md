# Credits / クレジット / 致谢

## Original research / 原研究 / 原始研究

PHOTON Rebuilt is an independent, unofficial implementation based on the [PHOTON paper by Yuma Ichikawa and coauthors](https://aclanthology.org/2026.acl-long.1778/). Thank you to the authors and the Fujitsu research team.

PHOTON Rebuiltは、市川佑馬博士らの[論文](https://aclanthology.org/2026.acl-long.1778/)を参考にした非公式の独自実装です。論文著者の皆さまと、富士通の研究チームに感謝します。

PHOTON Rebuilt 是参考[市川佑馬博士等人的论文](https://aclanthology.org/2026.acl-long.1778/)完成的非官方独立实现。感谢论文作者与富士通研究团队。

## Community contributions / コミュニティの貢献 / 社区贡献

- [@Nicolas0315](https://github.com/Nicolas0315), [PR #1](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/1): fixed a smoke-test failure when the temporary directory is accessed through a symbolic link.
  - 一時ディレクトリをシンボリックリンク経由で使うとスモークテストが失敗する問題を修正。
  - 修复了通过符号链接访问临时目录时冒烟测试失败的问题。

- [@Nicolas0315](https://github.com/Nicolas0315), [PR #2](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/2): Apple Silicon CPU build and setup instructions. / Apple Silicon向けCPUビルドと導入手順。 / Apple Silicon CPU 构建及安装说明。
- [@Nicolas0315](https://github.com/Nicolas0315), [PR #3](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/3): token-budget-aware automatic calibration samples. / トークン上限に収まる自動校正サンプル。 / 自动调整校准样本以适应令牌上限。
- [@Nicolas0315](https://github.com/Nicolas0315), [PR #4](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/4): paired reading diagnostic for the base GGUF and HierGen. / 元GGUFとHierGenを比較する読解診断。 / 比较原始 GGUF 和 HierGen 的阅读诊断。
- [@yuuna](https://github.com/yuuna), [PR #5](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/5): Windows ARM64 builds and Vulkan inference. / Windows ARM64ビルドとVulkan推論。 / Windows ARM64 构建与 Vulkan 推理。
- [@Nicolas0315](https://github.com/Nicolas0315), [PR #6](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/6): diagnostic for early termination at the 64-token boundary. / 64トークン境界での早期終了の診断。 / 64 token 边界提前结束的诊断。
- [@chriskzy](https://github.com/chriskzy), [PR #8](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/8): documented the native GGUF compatibility check. / ネイティブGGUFの事前互換性チェック手順を追記。 / 补充原生 GGUF 兼容性预检查说明。
- [@chriskzy](https://github.com/chriskzy), [PR #9](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/9): added opt-in Metal builds for Apple Silicon. / Apple Siliconで任意のMetalビルドに対応。 / 为 Apple Silicon 新增可选的 Metal 构建。
- [@TKY-27](https://github.com/TKY-27), [PR #12](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/12): reduced HierGen output-buffer reservations and added regression coverage. / HierGenの出力バッファ確保量を削減し、回帰テストを追加。 / 减少 HierGen 输出缓冲区的预留量，并补充回归测试。
- [@jraw95](https://github.com/jraw95), [PR #13](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/13): improved sidecar calibration with teacher-KL supervision, gain search, and validation rollback. / 教師モデルとのKL損失、ゲイン探索、検証結果に基づく巻き戻しで階層重みの校正を改善。 / 通过教师模型 KL 监督、增益搜索和基于验证结果的回退改进层级权重校准。

- [@jraw95](https://github.com/jraw95), [PR #14](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/14): fixed retrieval-window tail coverage and expanded chat-format handling. / 検索窓の末尾を拾うように修正し、対応チャット形式を拡大。 / 修复检索窗口末尾覆盖并扩展聊天格式支持。
- [@jraw95](https://github.com/jraw95), [PR #15](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/15): implemented optional in-block MTP verification. / ブロック内MTP検証を任意機能として実装。 / 实现可选的块内 MTP 验证。

- [@yuuna](https://github.com/yuuna), [PR #17](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/17): added Windows CUDA builds and verified inference on Windows ARM64. / WindowsのCUDAビルドを追加し、Windows ARM64で推論を確認。 / 新增 Windows CUDA 构建并验证 Windows ARM64 推理。

## 改善に使用した資料 / References used for improvements / 改进参考资料

- [ゆいまる：PHOTON Rebuiltの変換器とShino Engineの解説（note）](https://note.com/humble_bobcat51/n/nfeee25dcf05b)
- [@eiho_tsukuyomi（X）](https://x.com/eiho_tsukuyomi/status/2129924696108110016)

[All pull requests / プルリクエスト一覧 / 所有拉取请求](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pulls) · [Changelog / 更新履歴 / 更新日志](CHANGELOG.md)
