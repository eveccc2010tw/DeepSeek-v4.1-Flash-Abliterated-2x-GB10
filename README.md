# DeepSeek V4.1 Flash 去限制配方：雙 DGX Spark／GX10

兩台 NVIDIA DGX Spark／GB10（各 128 GB 統一記憶體、雙軌 200GbE RoCEv2 直連）上部署 **DeepSeek V4.1 Flash 1017 去限制（Abliterated）權重覆層** 的實戰配方與自研加速補丁。本倉提供兩條完整驗收路線：

- **路線 A（現行主力，推薦 Coding Agent／長上下文／併發／Vision）**：`sfxnz e22-perf7` vLLM（EXL3 2.70 bpw + MXFP8）＋ `drowzeys` FP8 `wo_b` 去限制嫁接 ＋ **S7 穩定高速配置**（Blackwell 一致性硬化版雙軌 200G RoCEv2 Direct All-Reduce，並停用上游 `e22-perf7` 引發 4K–20K+ 長上下文劣化與 prefix-cache 當機之實驗旗標；另保留可選 C5 GPU Suffix 改檔重構補丁）。
- **路線 B（保留備援，偏極短題純單流／1M 視窗＋SSD 續接）**：TensorFold 原生 Zig 引擎（Mia EAQ v1.1 EXL3 2.9 bpw）＋ `drowzeys` Keys 去限制覆層 ＋ **雙 rail RoCE／`ENGRAM_LEAD=1`／`RDMA_CPUS=0`／48-row**。

> **聲明**：本倉「去權重／去限制」均指對 attention output projection 套用去限制權重覆層（非 runtime GLP steering）；專案**不附**模型權重、Engram、覆層檔或容器映像，請自上游原作者取得。

---

## 最新實測速度總覽（2026-12-07，2× DGX Spark，`cached=0`）

| 關鍵指標 | 路線 A：`vLLM e22-perf7` ＋ **S7 正式穩定版**（2.7 bpw） | 路線 B：TensorFold **雙 rail 調校**（2.9 bpw） | 說明 |
| --- | ---: | ---: | --- |
| **短題程式單流（`matched_short`）** | **`83.10 tok/s`**（峰值 **`84.87`**） | **`92.64 tok/s`**（A/B `93.00`） | S7 比同機原版 `e22-perf7`（`73.79`）快 **`+12.6%`** |
| **改檔重構單流（`code_edit`，110 行）** | **`95.29 tok/s`** *(開啟可選 C5 GPU Suffix 可達 `118.01`)* | — *(短／長單流基準 87–93)* | S7 關閉 Block-2 換取長上下文零劣化 |
| **結構化 JSON 單流（`structured`）** | **`109.04 tok/s`** *(C5 `121.58`)* | — *(無 strict schema)* | 內建 xgrammar strict JSON schema |
| **從零寫演算法 / 散文單流** | **`65.66` / `43.96 tok/s`** | — | `bench_decode` `code` / `prose` 3 輪中位 |
| **20K 長上下文多輪 Agent（`thinking`＋`tools`）** | **5 輪 100% 精準、`0` 當機** | 已驗 300K | S7 修正上游 `e22` 18K+ UUID 損毀與 14K cache 當機 |
| **3-stream 併發總吞吐** | **`147.19+ tok/s`** *(A0 實測；S7 另驗 C2 10K 2/2)* | `141.43 tok/s` | 路線 A 併發吞吐與長文表現占優 |
| **Cold 64K Prefill（`cached=0`）** | **`16.98s`（`3,832 tok/s`）** | `27.18s`（`2,398 tok/s`） | 路線 A 等待首字少約 **10.2 秒（快 ~60%）** |
| **短提示冷 TTFT（`cached=0`）** | **`141–199 ms`** | `307 ms` | 500K FP8 KV（1.99M tokens 容量）＋原生 Vision |

---

## 與其他 2× DGX Spark 同量化配方速度對比

### 1. 同量化 EXL3 2.70 bpw（vLLM `e22-perf7`）：原版 vs 本倉 S7 正式穩定版／C5 極限改檔版

固定**同一對 2× DGX Spark 硬體、同一份 `2.7bpw-mcg-hq`＋去限制權重、同一個 `e22-perf7` 映像**（`cached=0`、3 輪中位），對比原版 `sfxnz e22-perf7` 與掛載本倉 [patches/vllm-e22-c5](patches/vllm-e22-c5/README.zh-TW.md) 後的 **S7（現行正式穩定版）** 與 **C5（極限改檔重構參考）**：

| 測項（C1 單流） | 同機原版 `sfxnz e22-perf7`（`A0`） | **本倉 S7 正式穩定版（推薦）** | 本倉 C5 極限改檔參考 | 上游 `sfxnz` 公開參考 *(註 1)* |
| --- | ---: | ---: | ---: | ---: |
| **`matched_short`（短題程式）** | `73.79 tok/s` | **`83.10 tok/s`**（峰值 `84.87`，**`+12.6%`**） | `78.68 tok/s`（峰值 `81.51`） | — |
| **`code_edit`（110 行改檔重構）** | `93.46 tok/s` | **`95.29 tok/s`**（`+2.0%`） | **`118.01 tok/s`**（峰值 `118.76`，`+26.3%`） | — |
| **`bench_decode code`（從零寫 LRU）** | `63.00 tok/s` | **`65.66 tok/s`**（`+4.2%`） | **`68.14 tok/s`**（`+8.2%`） | — |
| **`bench_decode prose`** | `48.71 tok/s` | `43.96 tok/s` | **`52.72 tok/s`** | `53.9 tok/s` |
| **`bench_decode structured`** | `112.21 tok/s` | `109.04 tok/s` | **`121.58 tok/s`** | `120.9 tok/s` |
| **80× BF16 All-Reduce（`M=6` / `M=10`）** | NCCL `35.4` / `45.8 µs` | **硬化 RoCE Direct `15.7` / `20.6 µs`** | **`2.26x` / `2.22x`** *(bit-exact)* | — |
| **4K–20K+ 長上下文＋工具／思考** | UUID 損毀／14K cache 當機 | **20K 5 輪 100% 精準、`0` 當機** | 需關閉 Block-2 否則同 `A0` | *(未測 20K 工具多輪)* |

### 2. 同量化 EXL3 2.9 bpw（TensorFold 原生 Zig，Mia EAQ v1.1）：標準單 rail／跨站公開 vs 本倉路線 B 雙 rail

| 測項（2× DGX Spark，EXL3 2.9 bpw） | 同機標準單 rail 基線（`A1/A2`） | **本倉路線 B（雙 rail＋`ENGRAM_LEAD=1`＋`RDMA_CPUS=0`）** | 同機提升 | 跨站同量化公開參考（`sehoon123`） *(註 2)* |
| --- | ---: | ---: | ---: | ---: |
| **短提示單流（9 筆中位）** | `90.91 tok/s` | **`92.64 tok/s`**（A/B `93.00`） | **`+1.9%～+2.3%`** | Prose `74.9` / Code `109.9` *(不同題組)* |
| **較長提示 1,735→128（3 筆中位）** | `85.47 tok/s`（TTFT `1.130s`） | **`87.03 tok/s`**（TTFT **`1.052s`**） | **`+1.8%`**（TTFT **`-6.9%`**） | — |
| **3-stream 併發總吞吐** | `135.65 tok/s` | **`141.43 tok/s`** | **`+4.3%`** | 2-stream `105.5–139.8` / 4-stream `130.0–155.5` |
| **Cold 64K Prefill（`cached=0`）** | `30.45s`（`2,127 tok/s`） | **`27.18s`（`2,398 tok/s`）** | **`+12.7%`**（快 3.3s） | `30.9s`（`2,136 tok/s`，本倉快 **+12.3%**） |
| **Cold 128K–131K Prefill（`cached=0`）** | `62.7s`（`2,082 tok/s`） | **`56.55s`（`2,310 tok/s`，131K）** | **`+10.9%`**（快 6.2s） | `63.2s`（`2,079 tok/s`，128K，本倉快 **+11.1%**） |

> *註 1：`sfxnz` 上游 README 數據（2026-12-04）係原廠未去限制權重、鎖定 GPU 2,200 MHz、`DROP_HOST_CACHES=1` 下量測；同機 `A0` vs `C5` 則於完全相同硬體、時脈與去限制權重下對照。*
>
> *註 2：`sehoon123/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks-Tuned` 公開數據同為 2× DGX Spark 2.9 bpw TensorFold；其中 Cold 64K／128K Prefill 量測條件高度可比，Decode 題組與本倉 `matched-speed-cases.json` 不同，僅作參考不混算倍率。*

---

## 文件導覽

| 文件 | 內容 |
| --- | --- |
| [路線 A：vLLM `e22-perf7`＋S7 穩定高速配置](docs/route-a-vllm-e22.zh-TW.md) | 路線 A vs B 選型、去限制嫁接、硬化雙軌 RoCE Direct AR、長上下文缺陷修正與 `A0`/`C5`/`S7` 實測對照 |
| [vLLM 雙軌 RoCE／S7 補丁與編譯說明](patches/vllm-e22-c5/README.zh-TW.md) | 硬化版 `roce_direct_ar.{cu,py}`、S7 建議環境變數、可選 `gpu_suffix_ext.py` 與 `dspark_adaptive_b2cap.patch` |
| [路線 B：安裝與重現](docs/setup.zh-TW.md) | TensorFold 固定來源、去限制 graft、引擎建置、雙 rail 容器與常駐監督 |
| [路線 B：經驗與調校](docs/experience.zh-TW.md) | 48-row、KV／SSD、編譯 OOM、MTP dtype、更新與回退 |
| [完整歷史 A/B 與長文驗收](docs/ab-results.zh-TW.md) | 2026-11-17／11-20／12-05 各階段交叉實測、300K 長文續接與限制 |
| [版本鎖定](recipe.lock.json) / [補丁來源](patches/README.zh-TW.md) | 路線 B 引擎、模型、覆層、Engram、kit、Zig 之 revision 與 SHA256 |
| [本次公開版驗證](docs/verification.zh-TW.md) | 可重複檢查命令、單元／脫敏測試結果與未驗範圍 |

## 硬體需求

兩台各 128 GB 統一記憶體的 DGX Spark／GB10、雙軌 ConnectX-7 200GbE RoCEv2 直連、各自本機 NVMe（完整模型、Engram、覆層與暫存需預留數百 GB）、aarch64 CUDA／sm121 工具鏈及 NVIDIA Container Toolkit。

## 上游與授權

- [sfxnz 雙 Spark vLLM EXL3 2.7bpw recipe](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark)（`e22-perf7`；其 `vllm-exl3` 插件採 `AGPL-3.0-only`）。
- [Mia 的雙 Spark recipe](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks)、[EAQ v1.1 模型](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1.1-2.9-bpw)。
- [drowzeys／Keys 去限制覆層](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated)。
- [bertholomus／TensorFold](https://github.com/bertholomus/TensorFold)、[雙 GB10 kernel kit](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10)。
- [sehoon123 Tuned](https://github.com/sehoon123/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks-Tuned)：0103 的 Responses buffer 成長策略來源與同量化參考。
- DeepSeek、TensorFold、turboderp／ExLlamaV3，以及上述專案的原始貢獻者。

本專案的整合工具、自研補丁與文件採 [Apache-2.0](LICENSE)。上游補丁、引擎插件與權重各依來源授權與存取條件；歸因及第三方聲明見 [NOTICE](NOTICE) 與 [LICENSES](LICENSES)。
