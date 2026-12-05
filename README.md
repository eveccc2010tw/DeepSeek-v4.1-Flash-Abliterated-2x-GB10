# DeepSeek V4.1 Flash 去限制配方：雙 DGX Spark／GX10

這是 Thx／OSSLab 在兩台 GB10 上部署 **DeepSeek V4.1 Flash 1017 去限制（Abliterated／ABLIT）權重覆層**的經驗配方，採用 Mia EAQ v1.1 EXL3 2.9 bpw、drowzeys Keys attention graft，以及 TensorFold 原生 Zig 引擎。中文文件記錄固定版本、48-row 調校、記憶體保護、長對話快取及更新前後 A/B。

**這裡的「去權重」指去限制權重配方**：以 attention output projection 的權重覆層改變模型行為，沒有使用 runtime GLP steering。這個專案不附模型權重、Engram、覆層檔或容器映像；請從原作者來源取得。名稱說明其技術來源，並不代表已量化證明拒答率下降或模型品質提升。

目前配方固定 Mia recipe `c7f2b85`，以官方 53 支加自有 0100–0103 共 57 支引擎補丁，另有兩支 inputs 補丁；範例容器設定已啟用雙 rail RoCE（`TF_RDMA_DEVICES`／`NCCL_IB_HCA` 雙裝置＋`NCCL_CROSS_NIC=0`）、`TF_DS_RDMA_CPUS=0`（將 `tf-rdma-proxy` 綁定於 GB10 Cortex-A725 小核 CPU 0）與 `TF_DS_ENGRAM_LEAD=1`（Engram chunk-ahead 預讀）。單對話設定上限 1,048,576 tokens，分片共享池 2,101,248，3 路並行，round／copy rows 均為 48。**實機驗收到約 300K；尚未測滿 1M。**

## 閱讀與使用

| 文件 | 內容 |
| --- | --- |
| [安裝與重現](docs/setup.zh-TW.md) | 固定來源、去限制 graft、引擎建置、兩端容器與常駐監督 |
| [經驗與調校](docs/experience.zh-TW.md) | 48-row、KV／SSD、編譯 OOM、MTP dtype、更新與回退 |
| [性能 A/B 與驗收](docs/ab-results.zh-TW.md) | 方法、24 筆逐筆紀錄、300K 長文與限制 |
| [版本鎖定](recipe.lock.json) | 引擎、模型、覆層、Engram、kit、Zig 的 revision 與 SHA256 |
| [補丁來源](patches/README.zh-TW.md) | 0100–0103 的用途、上游歸因與 metadata 整理 |
| [路線 A：vLLM `e22-perf7`＋C5 雙項加速](docs/route-a-vllm-e22.zh-TW.md) | `sfxnz e22-perf7` 去限制嫁接、雙軌 RoCE Direct AR（2.26x）與 GPU Suffix Extender（`code_edit` 118 tok/s） |
| [vLLM C5 補丁與編譯說明](patches/vllm-e22-c5/README.zh-TW.md) | `roce_direct_ar.{cu,py}`、`gpu_suffix_ext.py` 與 `dspark_adaptive_b2cap.patch` |
| [本次公開版驗證](docs/verification.zh-TW.md) | 可重複命令、測試結果及未驗範圍 |

需要兩台各 128 GB 統一記憶體的 DGX Spark／GX10、可用的 ConnectX-7 RoCE／RDMA 直連、各自的本機 NVMe、aarch64 CUDA／sm121 工具鏈及 NVIDIA Container Toolkit。預留模型、Engram、graft、rank cache、建置與 spill 空間；完整準備通常需要數百 GB，不能只按約 196 GiB 的模型大小估算磁碟。

## 實測結果

2026-11-17（台灣時間），固定相同模型與 48-row 設定，只比較更新前後引擎。每組重載後 warmup，再跑三輪四個合成提示，主要測量共 24 筆；兩組提示與輸出 SHA256 一致。

| 場景 | A tok/s | B tok/s | 差異 |
| --- | ---: | ---: | ---: |
| 短提示，9 筆／組 | 90.42 | 90.85 | +0.48% |
| 1,735-token 提示，3 筆／組 | 85.49 | 86.18 | +0.81% |

普通生成吞吐持平；小樣本差異不能當成穩定加速。保留 B 的理由是工具解析修正及功能驗收通過。A/B 兩邊都使用去限制覆層，**這不是 stock 與 abliteration 的對照實驗**。過去不同權重、context、copy workload 的 100–200+ tok/s 數字不併入這張比較表。

已驗：Chat SSE、工具特殊字串、Responses、Anthropic thinking、合成圖片、三路並行、兩個約 300K 對話交替快取、短請求插入、取消後恢復 131,072 tokens，以及雙 rank 重啟後 SSD restore。詳細紀錄和限制見 [A/B 報告](docs/ab-results.zh-TW.md)。

2026-11-20（台灣時間），在相同 B 映像與 48-row 基礎上完成兩項免重編運行時參數的 A1 → B → A2 實測並合併部署：

- **`TF_DS_RDMA_CPUS=0`**：將 `tf-rdma-proxy` 釘在 Cortex-A725 小核 CPU 0，單流／3-stream 總吞吐持平（`<1%`），3-stream 壓測期間雙機 `acpitz` 峰值溫度降低約 `2–4.5 °C`，輸出 SHA256 一致。
- **`TF_DS_ENGRAM_LEAD=1`**：開啟 Engram chunk-ahead 預讀，64K 冷啟動 prefill TTFT 由 `29.841s`／`30.316s` 降至 `28.690s`（`-4.6%`／`+4.8% tok/s`），131K 冷啟動由 `62.108s`／`63.343s` 降至 `59.186s`（`-5.6%`／`+6.0% tok/s`），輸出 SHA256 一致。
- **合併部署回歸（`TF_DS_RDMA_CPUS=0`＋`TF_DS_ENGRAM_LEAD=1`）**：3 輪短提示中位 `91.61 tok/s`、3 輪 1735-token 提示中位 `85.78 tok/s`、冷啟動 64K TTFT `28.641s`（`2279.4 tok/s`）。

2026-12-05（台灣時間），於上述相同映像與設定上完成 **雙 rail RoCE**（`rocep1s0f1,roceP2p1s0f1`＋`NCCL_CROSS_NIC=0`）A1 → B → A2 交叉實測並**正式切換上線驗收**，硬體計數器確認兩條 rail 呈 50% / 50% 負載分流、輸出 SHA256 全數一致：

- **A1 → B → A2 交叉實測**：單流短提示 **`90.91 → 93.00 tok/s`（`+2.30%`）**、1735-token 提示 **`85.47 → 86.98 tok/s`（`+1.76%`／TTFT `-5.33%`）**、3-stream sum **`135.65 → 141.41 tok/s`（`+4.24%`）**、Cold 64K Prefill TTFT **`30.45s → 27.18s`（`-10.75%`／`+12.05% tok/s`）**。
- **正式雙 rail 上線後實測驗證**：API smoke 全數通過（401、Chat SSE、10 段串流 DSML 工具參數、Responses、Anthropic thinking、Vision），matched 短提示 9 筆中位 **`92.64 tok/s`**（TTFT `0.307s`）、1735-token 提示 3 筆中位 **`87.03 tok/s`**（TTFT `1.052s`）、3-stream 併發 sum **`141.43 tok/s`**、Cold 64K Prefill TTFT **`27.178s`（`2,397.5 tok/s`）**、Cold 131K Prefill（`130,609` tok，`cached=0`）TTFT **`56.554s`（`2,309.5 tok/s`）**（`MemAvailable` 最低 `6.353 / 6.846 GiB`）。

同日亦於同組 2× GB10 完成 **路線 A（[sfxnz e22-perf7](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark)＋`drowzeys` FP8 `wo_b_l10_35_1017` 去限制嫁接＋C5 雙項加速）** 實作與驗證（詳見 [路線 A 報告](docs/route-a-vllm-e22.zh-TW.md)）：
- **雙軌 200G RoCEv2 Direct All-Reduce（項目 2）**：80× BF16 All-Reduce CUDA Graph 達 `15.7 µs/call`（`M=6`，**2.26x** NCCL）與 `20.6 µs/call`（`M=10`，**2.22x**），bit-exact（`max_abs_diff = 0.0`）。
- **GPU 零延遲 Prompt 錨定 Suffix Draft Extender（項目 1）＋項目 2 合併（C5）**：對比路線 A 原版 `A0` 五項單流全面提升（程式三項幾何平均 **`75.74 → 85.85 tok/s` `+13.3%`**、五項總平均 **`74.99 → 83.46 tok/s` `+11.3%`**）：`matched_short` **`78.68 tok/s`**（峰值 `81.51`）、`code_edit` 改檔重構 **`118.01 tok/s`**（峰值 `118.76`，**+26.3%**）、`bench_decode code` **`68.14 tok/s`**、`prose` **`52.72 tok/s`**、`structured` **`121.58 tok/s`**；64K 冷啟動 Prefill `16.98s`（`3,832 tok/s`，較單軌 TensorFold 快 ~80%）。

## 上游與授權

- [sfxnz 雙 Spark vLLM EXL3 2.7bpw recipe](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark)（`e22-perf7`；其 `vllm-exl3` 插件採 `AGPL-3.0-only`）。

- [Mia 的雙 Spark recipe](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks)、[EAQ v1.1 模型](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1.1-2.9-bpw)。
- [drowzeys／Keys 去限制覆層](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated)。
- [bertholomus／TensorFold](https://github.com/bertholomus/TensorFold)、[雙 GB10 kernel kit](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10)。
- [sehoon123 Tuned](https://github.com/sehoon123/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks-Tuned)：0103 的 Responses buffer 成長策略來源。
- DeepSeek、TensorFold、turboderp／ExLlamaV3，以及上述專案的原始貢獻者。

本專案的整合工具與文件採 [Apache-2.0](LICENSE)。補丁上下文及引用程式保留原授權；模型、覆層、kit、CUDA／NVIDIA 映像各依來源授權與存取條件。歸因及第三方聲明見 [NOTICE](NOTICE) 與 [LICENSES](LICENSES)。
