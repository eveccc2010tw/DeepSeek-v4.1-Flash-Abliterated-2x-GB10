# 路線 A：vLLM `sfxnz e22-perf7` ＋ 去限制嫁接 ＋ C5 單流雙項加速

除本專案原收錄之 **路線 B（TensorFold 原生 Zig 引擎＋Mia EAQ v1.1 2.9 bpw＋雙 rail RoCE）** 外，2026-12-05（台灣時間）我們在同組 2× DGX Spark／GB10 上完整實作並驗收了 **路線 A（[sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark) `e22-perf7` ＋ `drowzeys` FP8 `wo_b_l10_35_1017` 去限制覆層）**，並針對其單流程式 decode 瓶頸開發了兩項可開關優化（合稱 **C5**，補丁見 [patches/vllm-e22-c5](../patches/vllm-e22-c5/README.zh-TW.md)）。

## 1. 路線 A vs 路線 B 怎麼選？

| 面向 | 路線 B：TensorFold 雙 rail RoCE（Mia 2.9 bpw） | **路線 A：`sfxnz e22-perf7` ＋ 去限制 ＋ C5（2.7 bpw EXL3 + MXFP8）** |
| --- | --- | --- |
| **Cold 64K Prefill（`cached=0`）** | `27.18s`（`2,398 tok/s`） | **`16.98s`（`3,832 tok/s`，快 ~60%）** |
| **短提示 TTFT（`cached=0`）** | `307 ms` | **`269–276 ms`** |
| **改檔重構單流（`code_edit`，110 行）** | *(未跑同腳本；單流基準 87–93)* | **`118.01 tok/s`（峰值 `118.76`）** |
| **短題純單流 Decode（無長上下文）** | **`92.64 tok/s`** | `78.68 tok/s`（峰值 `81.51`） |
| **結構化 JSON 單流（`structured`）** | *(無 xgrammar strict schema)* | **`121.58 tok/s`（原生 xgrammar strict schema）** |
| **3-stream 併發總吞吐** | `141.43 tok/s` | **`147.19+ tok/s`**（`A0` 實測；`C5` 加雙軌 RoCE AR 預期更高） |
| **多模態／視窗／重啟續接** | 1M context、32 GiB SSD KV spill 重啟續接 | **500K FP8 KV**、完整原生 **Vision**、`deepseek-recipe` Gateway 8/8 parity；無 SSD spill |
| **授權** | Apache-2.0 / MIT | `vllm-exl3` 插件為 **`AGPL-3.0-only`** |

- **主力給 Coding Agent（大量讀檔 16K–256K、改檔重構、併發、Vision、Strict Schema）**：推薦 **路線 A `C5`**。
- **主力給極短提示純文字單流、或強依賴 1M context＋重啟 SSD KV 續接／避開 AGPL**：推薦 **路線 B（TensorFold 雙 rail）**。

## 2. 去限制權重嫁接（免重轉）

`sfxnz/DeepSeek-V4.1-Flash-1017-EXL3`（`2.7bpw-mcg-hq`）僅對 routed experts 做 mixed-K EXL3，**完整保留 layers 0–39 原廠 FP8 `attn.wo_b.{weight,scale}`**；因此可直接對 `layers 10–35` 嫁接 [drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated) 的 `wo_b_l10_35_1017.safetensors`（`n_edited=52`），且 `model-00047/00048`（190 GB Engram）可直接與既有部署硬連結共享磁碟空間。

## 3. C5 兩項單流優化設計與獨立微基準

### 項目 2：雙軌 200G RoCEv2 Direct All-Reduce（`roce_direct_ar.{cu,py}`）
- 取代 vLLM TP=2 在 decode 期間的 NCCL `all_reduce`（每步 40 層 × 2＋DSpark 共 ~86–92 次）：
  - 在 GB10 Coherent UMA 申請零拷貝 `cudaHostAllocMapped` 多槽環形緩衝區（8 slots × 1 MiB），於雙軌 RoCEv2（`roce0,roce1`，自動偵測 IPv4 RoCEv2 GID）註冊為 `ibv_mr`。
  - **4-SM 協同單一 CUDA-Graph 可錄製 kernel**：多 SM 並行拷貝輸入 → system-scope release 敲響 CPU proxy doorbell → 雙軌 50/50 並行送出 `IBV_WR_RDMA_WRITE`＋inline 尾標記 → **接收端 GPU 直接輪詢尾標記（零接收端 CPU 參與）** → 直接讀取 L2 熱 `in_ptr`＋`recv_buf` 向量化加總輸出。
  - `> 1 MiB`（長文 prefill）或非 SUM／非 16B 對齊張量自動回退原 NCCL `GraphEagerRouter`。
- **80× BF16 All-Reduce CUDA Graph 雙機微基準（`bf16/fp16/fp32` `max_abs_diff == 0.0` bit-exact）**：

| Shape（bytes） | NCCL 80× | RoCE-Direct 80× | 單步節省（倍率） |
| --- | ---: | ---: | ---: |
| `M= 1`（10 KB） | `2.049 ms` (`25.6 µs`) | **`0.705 ms` (` 8.8 µs`)** | **`-1.344 ms`（2.91x）** |
| `M= 6`（60 KB） | `2.835 ms` (`35.4 µs`) | **`1.253 ms` (`15.7 µs`)** | **`-1.583 ms`（2.26x）** |
| `M=10`（100 KB） | `3.660 ms` (`45.8 µs`) | **`1.648 ms` (`20.6 µs`)** | **`-2.012 ms`（2.22x）** |
| `M=12`（120 KB） | `3.665 ms` (`45.8 µs`) | **`1.783 ms` (`22.3 µs`)** | **`-1.881 ms`（2.05x）** |
| `M=24`（240 KB） | `5.091 ms` (`63.6 µs`) | **`2.772 ms` (`34.6 µs`)** | **`-2.319 ms`（1.84x）** |

### 項目 1：GPU 零延遲 Prompt 錨定 Suffix Draft Extender（`gpu_suffix_ext.py`）
- 解決 `sam_draft_ext.py` 在 vLLM `AsyncScheduler` 下因上一輪實際接受數未知所導致的 CPU 偏移失準：
  - **CPU 僅負責寬度提示**：僅針對 `prompt_len >= 256` 且 4-gram 匹配來源位於 **prompt 內**（避免 JSON 陣列與短題生成自我重複誤觸發），動態挑選已預抓 CUDA Graph 寬度（`M = 12 / 15 / 18`）。
  - **GPU 零延遲比對填詞**：在 `post_update` 更新 `req_states.all_token_ids.gpu` 後、直接於 `speculator.propose` 以 1024-wide 向量化 Triton kernel 比對 exact 歷史＋Block-1 草稿（實測 `L=670` 僅 **`21.8 µs/call`**、`L=16384` 僅 **`146.1 µs/call`**），在寬圖步跳過 3 層 Block-2 前向（省 ~2.5–3 ms），並透過 `dspark_adaptive` 的 `_b2_cap_active` 零開銷守衛將未填滿尾槽遮罩至 anchor experts。

## 4. 單流 C1 拆測與合併實機對照（2026-12-05 台灣時間）

同一組單流腳本對 Gateway `/v1` 跑 5 種負載（全數 `cached_tokens=0`、每項 3 輪取中位數，單位 `tok/s`）：

| 組別 | 啟用項目 | `matched_short` | `code_edit`（110 行改檔） | `bench code`（從零寫 LRU） | `prose` | `structured` | 程式三項幾何平均 | 五項總幾何平均 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A0（原版基線）** | `sfxnz e22-perf7` 預設 | 73.79 | 93.46 | 63.00 | 48.71 | 112.21 | 75.74 | 74.99 |
| **C1（僅項目 2）** | 雙軌 RoCE Direct AR | 78.09 | 95.32 | 63.82 | **54.81** | **123.53** | 78.03 (+3.0%) | 80.02 (+6.7%) |
| **C2（僅項目 1 初版）** | GPU Suffix（全域 4-gram） | 72.43 | 109.56 | 55.35 | 41.07 | 111.45 | 75.99 (+0.3%) | 72.60 (-3.2%) |
| C3（1＋2 初合併） | 項目 2 ＋ 歷史 ≥6-gram | 69.94 | 104.48 (r1 116.75) | 56.96 | 44.55 | 107.14 | 74.66 | 72.42 |
| C4（1 v2＋2） | 項目 2 ＋ Prompt 錨定 | 76.37 | 113.08 (r2 116.99) | 60.08 | 50.84 | 114.44 | 80.36 (+6.1%) | 78.66 (+4.9%) |
| **C5（最終版）** | **C4 ＋ `_b2_cap_active` 零開銷守衛** | **78.68** (t2 **81.51**, **+6.6%**) | **118.01** (r3 **118.76**, **+26.3%**) | **68.14** (**+8.2%**) | **52.72** (**+8.2%**) | **121.58** (**+8.4%**) | **85.85 (+13.3%)** | **83.46 (+11.3%)** |

## 5. 上線驗收與未驗範圍

- **已驗**：`audit ok`、`/health` `{"gateway":"ok","upstream":"ok"}`、C2 併發（`code_edit` 256 tok＋`is_prime` 128 tok 並行通過）、4,830-token 長文 prefill（49.5 MiB 自動回退 NCCL＋decode 走 RoCE Direct AR，正確命中 `value_2247`）、8×8 PNG 多模態視覺（正確回 `Red`）、雙機補丁檔 SHA256 一致、雙機可用記憶體 `3.5 / 3.1 GiB`。
- **未驗**：尚未於 `C5` 重跑 64K/131K 冷啟動 prefill（超 1 MiB 走原 NCCL 路徑，與 `A0` 同底座）與 C4 滿併發長跑；首次觸發 `_gpu_suffix_extend_kernel` 有一次 Triton JIT（~0.2s），後續駐留快取。
