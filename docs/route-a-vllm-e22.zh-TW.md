# 路線 A：vLLM `sfxnz e22-perf7` ＋ 去限制嫁接 ＋ S7 正式穩定高速配置

除本專案原收錄之 **路線 B（TensorFold 原生 Zig 引擎＋Mia EAQ v1.1 2.9 bpw＋雙 rail RoCE）** 外，2026-12-05 起我們在同組 2× DGX Spark／GB10 上實作並驗收了 **路線 A（[sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark) `e22-perf7` ＋ `drowzeys` FP8 `wo_b_l10_35_1017` 去限制覆層）** 與雙軌 200G RoCEv2 Direct All-Reduce 等單流加速補丁（見 [patches/vllm-e22-c5](../patches/vllm-e22-c5/README.zh-TW.md)）。

2026-12-07（台灣時間）在 20K+ 長上下文 Coding Agent 多輪工具呼叫實測中定位上游 `e22-perf7` 兩項預設缺陷並完成硬化修正，正式推出 **S7 穩定高速配置**（Blackwell 一致性硬化雙軌 RoCE Direct AR ＋ 停用上游長上下文缺陷旗標），同時確認雙機 GB10 維持預設動態 boost（`unlocked`）優於鎖頻。

## 1. 路線 A（S7 正式版）vs 路線 B 怎麼選？

| 面向 | 路線 B：TensorFold 雙 rail RoCE（Mia 2.9 bpw） | **路線 A：`sfxnz e22-perf7` ＋ 去限制 ＋ S7 正式版（2.7 bpw EXL3 + MXFP8）** |
| --- | --- | --- |
| **Cold 64K Prefill（`cached=0`）** | `27.18s`（`2,398 tok/s`） | **`16.98s`（`3,832 tok/s`，快 ~60%）** |
| **短提示 TTFT（`cached=0`）** | `307 ms` | **`141–199 ms`**（S7 實測） |
| **短題程式單流（`matched_short`）** | **`92.64 tok/s`** | **`83.10 tok/s`（峰值 `84.87`，比原版 `A0` 快 `+12.6%`）** |
| **改檔重構單流（`code_edit`，110 行）** | *(未跑同腳本；單流基準 87–93)* | **`95.29 tok/s`**（S7 穩定版；開啟可選 `C5` GPU Suffix 可達 `118.01`） |
| **結構化 JSON 單流（`structured`）** | *(無 xgrammar strict schema)* | **`109.04 tok/s`（原生 xgrammar strict schema）** |
| **20K 長上下文多輪 Agent（`thinking`＋`tools`）** | 已驗證 300K | **5 輪 20K UUID／工具呼叫 100% 精準、`0` 當機（SpecDecode 64.4%–85.7%）** |
| **3-stream 併發總吞吐** | `141.43 tok/s` | **`147.19+ tok/s`**（`A0` 實測；S7 另通過 C2 10K 併發 `2/2 PASS`） |
| **多模態／視窗／KV 容量** | 1M context、32 GiB SSD KV spill 重啟續接 | **500K max_model_len（`1,990,804 tokens` FP8 KV）**、原生 **Vision**、`deepseek-recipe` Gateway 8/8 parity |
| **授權** | Apache-2.0 / MIT | `vllm-exl3` 插件為 **`AGPL-3.0-only`** |

- **主力給 Coding Agent（大量讀檔 16K–256K、多輪工具呼叫、併發、Vision、Strict Schema）**：推薦 **路線 A `S7` 正式版**。
- **主力給極短提示純文字單流、或強依賴 1M context＋重啟 SSD KV 續接／避開 AGPL**：推薦 **路線 B（TensorFold 雙 rail）**。

## 2. 去限制權重嫁接（免重轉）

`sfxnz/DeepSeek-V4.1-Flash-1017-EXL3`（`2.7bpw-mcg-hq`）僅對 routed experts 做 mixed-K EXL3，**完整保留 layers 0–39 原廠 FP8 `attn.wo_b.{weight,scale}`**；因此可直接對 `layers 10–35` 嫁接 [drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated) 的 `wo_b_l10_35_1017.safetensors`（`n_edited=52`），且 `model-00047/00048`（190 GB Engram）可直接與既有部署硬連結共享磁碟空間。

## 3. 自研補丁與長上下文穩定修正（S7）

### 項目 2：雙軌 200G RoCEv2 Direct All-Reduce（`roce_direct_ar.{cu,py}`，硬化版）
- 取代 vLLM TP=2 在 decode 期間的 NCCL `all_reduce`（每步 40 層 × 2＋MTP 共 ~82–92 次）：
  - 在 GB10 Coherent UMA 申請零拷貝 `cudaHostAllocMapped` 多槽環形緩衝區（8 slots × 1 MiB），於雙軌 RoCEv2（`roce0,roce1`，自動偵測 IPv4 RoCEv2 GID）註冊為 `ibv_mr`。
  - **4-SM 協同單一 CUDA-Graph 可錄製 kernel（Blackwell 一致性硬化）**：送端以 `st.global.wt.v4.u32`／`st.global.wt.u8` 寫穿＋per-CTA `__threadfence_system()` 確保所有 SM 資料對主機 CPU／NIC DMA 可見後才敲 doorbell → 雙軌 50/50 並行送出 `IBV_WR_RDMA_WRITE`＋inline 尾標記 → **接收端 GPU 直接輪詢尾標記** → 以 `ld.global.cv.v4.u32`／`ld.global.cv.u16`／`ld.global.cv.f32` 繞過 SM L1 避免讀到 `seq - NUM_SLOTS` 舊槽殘留，與 L2 熱 `in_ptr` 向量化加總輸出。
  - 獨立 80 異層（80 distinct layers）CUDA Graph 雙機壓測：`0/400` 誤差（`worst_diff=0.0000`，bit-exact）。
  - `> 1 MiB`（長文 prefill）或非 SUM／非 16B 對齊張量自動回退原 NCCL `GraphEagerRouter`。
- **80× BF16 All-Reduce CUDA Graph 雙機微基準（`bf16/fp16/fp32` `max_abs_diff == 0.0` bit-exact）**：

| Shape（bytes） | NCCL 80× | RoCE-Direct 80× | 單步節省（倍率） |
| --- | ---: | ---: | ---: |
| `M= 1`（10 KB） | `2.049 ms` (`25.6 µs`) | **`0.705 ms` (` 8.8 µs`)** | **`-1.344 ms`（2.91x）** |
| `M= 6`（60 KB） | `2.835 ms` (`35.4 µs`) | **`1.253 ms` (`15.7 µs`)** | **`-1.583 ms`（2.26x）** |
| `M=10`（100 KB） | `3.660 ms` (`45.8 µs`) | **`1.648 ms` (`20.6 µs`)** | **`-2.012 ms`（2.22x）** |
| `M=12`（120 KB） | `3.665 ms` (`45.8 µs`) | **`1.783 ms` (`22.3 µs`)** | **`-1.881 ms`（2.05x）** |
| `M=24`（240 KB） | `5.091 ms` (`63.6 µs`) | **`2.772 ms` (`34.6 µs`)** | **`-2.319 ms`（1.84x）** |

### 上游 `sfxnz e22-perf7` 長上下文缺陷定位與 S7 停用清單（2026-12-07）
在 18K–20K+ 長上下文搭配 `thinking`＋`tools` 多輪實測中，透過 2×2 雙機因子實驗（`A0`、`S1`–`S7`）確認兩類上游預設缺陷：
1. **準確率崩塌根因**：`DSV41_DSPARK_BLOCK2=1` ＋ `DSV41_DSPARK_ADAPTIVE=1`（Block-2 寬圖預測頭在 4K–18K+ 長上下文＋工具／思考下使 SpecDecode 接受率崩跌至 `17.7%`、UUID 損毀與幻覺工具呼叫）。關閉兩者後，4K／14K／18K 測試自 `0/7` 轉為 **`7/7（100%）`**，SpecDecode 回復 **`64.4%–91.9%`**，且少跑 3 層 Block-2 前向反而使 `matched_short` 拉升至 **`83.10 tok/s`**。
2. **長上下文 Prefix-Cache 當機根因**：`DSV41_MHC_DET_OVERLAP=1`（多 stream 非同步競態，在 `CUDA_LAUNCH_BLOCKING=1` 下消失）與 `DSV41_KV_PACKED_GROUPS=1`／`DSV41_SWA_META_FUSED=1`／`DSV41_SWA_META_BATCHED=1`／`PREFIX_CACHE_RETENTION_INTERVAL=4096`，在 `>=14K` prefix cache 命中時會觸發 `cudaErrorIllegalAddress`（HTTP 500 引擎崩潰）。S7 全數關閉（並顯式設 `PREFIX_CACHE_RETENTION_INTERVAL=0` 避免 `run.sh` 預設回退 `4096`）後，`0/11` 當機且保留完整 `1,990,804 tokens` FP8 KV 快取。
3. **實測不採納項目**：
   - **雙機 GB10 鎖頻**：實測 `unlocked`（`52.98 ms/step`）快於 `2200/2400/3003 MHz`（`53.93–54.41 ms/step`，受 55–65W SoC 功耗牆制約），雙機維持預設 `-rgc` 動態 boost。
   - **GPU Suffix 生成區跨段重用**：長段從零寫程式（`scratch_lru_1536`）反降 `-3.4%～-3.8%`，不採納；原版 Prompt 錨定 `gpu_suffix_ext.py` 保留為可選開關（S7 預設 `DSV41_GPU_SUFFIX_EXT=0`）。

## 4. 單流 C1 實機對照（`A0` vs `C5` vs `S7 正式版`）

同一組單流腳本對 Gateway `/v1` 跑 5 種負載（全數 `cached_tokens=0`、每項 3 輪取中位數，單位 `tok/s`）：

| 組別 | 啟用項目 | `matched_short` | `code_edit`（110 行改檔） | `bench code`（從零寫 LRU） | `prose` | `structured` | 長上下文 20K Agent 穩定性 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **A0（原版基線）** | `sfxnz e22-perf7` 預設 | 73.79 | 93.46 | 63.00 | 48.71 | 112.21 | 18K+ UUID 損毀／14K cache 當機 |
| **C1（僅項目 2）** | 雙軌 RoCE Direct AR | 78.09 | 95.32 | 63.82 | **54.81** | **123.53** | 同 `A0` 上游缺陷 |
| **C5（極限改檔版）** | RoCE AR ＋ Prompt 錨定 GPU Suffix | 78.68 (peak 81.51) | **118.01** (peak **118.76**) | **68.14** | 52.72 | 121.58 | 同 `A0` 上游缺陷（需關 Block2） |
| **S7（現行正式版）** | **硬化 RoCE Direct AR ＋ 關閉上游缺陷旗標** | **83.10** (peak **84.87**, **+12.6%**) | **95.29** (`acc=5.68`) | **65.66** (`acc=3.72`) | 43.96 (`acc=2.52`) | 109.04 (`acc=5.88`) | **20K 5 輪 100% 精準、`0` 當機** |

## 5. 上線驗收與未驗範圍（2026-12-07 +0800）

- **已驗**：
  - `/health` `{"gateway":"ok","upstream":"ok"}`；FP8 KV 容量 `1,990,804 tokens`（`3.98x @ 500K`）。
  - 硬化版 `roce_direct_ar.cu` 80 異層 CUDA Graph 雙機壓測：`0/400` 誤差（`worst_diff=0.0000`）。
  - 20K 多輪 Coding Agent 實測（5 輪、`temp=1.0`、`thinking=enabled`、雙 36 字元 UUID＋工具呼叫）：100% 精準、`0` 當機、SpecDecode `64.4%–85.7%`（`acc=4.22–5.29`）。
  - C2 10K 長上下文雙併發壓測：`2/2 PASS`。
  - 單流 `bench_decode`（`code 65.66`／`prose 43.96`／`structured 109.04 tok/s`）、`matched_short`（`83.10 tok/s`）、`code_edit`（`95.29 tok/s`）。
- **未驗**：尚未於 `S7` 重跑 64K/131K 冷啟動 prefill（超 1 MiB 走原 NCCL 路徑，與 `A0` 同底座）與 100K+ 超長多輪滿載長跑。
