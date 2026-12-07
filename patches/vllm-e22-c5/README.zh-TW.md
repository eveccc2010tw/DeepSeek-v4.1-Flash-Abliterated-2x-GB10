# vLLM `sfxnz e22-perf7` 路線 A 補丁（雙軌 RoCE Direct AR 硬化＋S7 正式穩定配置）

本目錄提供可直接掛載於 [sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark)（`e22-perf7`）的雙機單流加速補丁（預設皆為 `0` 關閉，不影響原版）：

| 檔案 | 角色 |
| --- | --- |
| `roce_direct_ar.cu` + `roce_direct_ar.py` | **項目 2：雙軌 200G RoCEv2 Direct All-Reduce（Blackwell 一致性硬化版）**（4-SM 協同單一 CUDA-Graph 可錄製 kernel + GB10 Coherent UMA 零拷貝 doorbell + `st.global.wt` 寫穿＋per-CTA `__threadfence_system()`＋`ld.global.cv` L1 繞過確保跨 SM／NIC DMA 一致性 + 接收端 GPU 直接輪詢尾標記；`<= 1 MiB` SUM 張量走雙軌直連，超大 prefill 自動回退原 NCCL `GraphEagerRouter`） |
| `gpu_suffix_ext.py` | **項目 1（可選）：GPU 零延遲 Prompt 錨定 Suffix Draft Extender**（僅對 `prompt_len >= 256` 之原文改寫輸出寬度提示 `M=12/15/18`；推薦於 S7 正式穩定配置中預設關閉，僅於短中段改檔重構情境按需開啟） |
| `dspark_adaptive_b2cap.patch` | 於 `docker/patch/dspark_adaptive.py` 補上帶 `_b2_cap_active` 布林守衛的 `set_block2_cap` / `reset_block2_cap`（非寬圖步零額外 GPU op） |

## 編譯與套用方式

1. 於兩台 GB10 主機使用與服務相同之 `dsv41-flash-exl3-sm121:e22-perf7` 容器編譯 `libroce_direct_ar.so`：
   ```bash
   docker run --rm --entrypoint nvcc -v "$PWD":/work dsv41-flash-exl3-sm121:e22-perf7 \
     -O3 -arch=sm_121a --shared -Xcompiler -fPIC \
     /work/roce_direct_ar.cu -o /work/libroce_direct_ar.so -libverbs -lpthread
   ```
2. 將 `roce_direct_ar.cu`、`roce_direct_ar.py`、`libroce_direct_ar.so`、`gpu_suffix_ext.py` 放進雙機掛載的 `docker/patch/` 目錄（兩台主機檔案 SHA256 必須一致），對 `dspark_adaptive.py` 套用 `dspark_adaptive_b2cap.patch`。
3. 在 `docker/patch/sitecustomize.py` 註冊：
   - 於 `nccl_eager_twin` 之後註冊 `_on_import("vllm.distributed.device_communicators.cuda_communicator", "roce_direct_ar", ...)`
   - 於 `dspark_block2_worker` 之後註冊 `gpu_suffix_ext_sched` 與 `gpu_suffix_ext_worker`
4. **推薦正式配置（S7 穩定高速，長上下文＋多輪工具／思考驗證通過）**：
   ```bash
   DSV41_ROCE_DIRECT_AR=1 \
   DSV41_ROCE_AR_HEAD_IP=<head-roce-ip> \
   DSV41_ROCE_AR_PORT=29660 \
   DSV41_ROCE_AR_DEVS=roce0,roce1 \
   DSV41_GPU_SUFFIX_EXT=0 \
   DSV41_DSPARK_BLOCK2=0 \
   DSV41_DSPARK_ADAPTIVE=0 \
   DSV41_KV_PACKED_GROUPS=0 \
   DSV41_SWA_META_FUSED=0 \
   DSV41_SWA_META_BATCHED=0 \
   DSV41_MHC_DET_OVERLAP=0 \
   PREFIX_CACHE_RETENTION_INTERVAL=0
   ```
   > **為何 S7 必須關閉上述上游 `e22-perf7` 預設旗標？**
   > - `DSV41_DSPARK_BLOCK2=1` ＋ `DSV41_DSPARK_ADAPTIVE=1`：在 4K–18K+ 長上下文搭配 `thinking`／`tools` 時會使草稿接受率跌至 `17.7%` 並造成 UUID／工具參數隨機損毀；關閉後 4K–20K 實測 100% 精準且 `matched_short` 達 `83.10 tok/s`。
   > - `DSV41_MHC_DET_OVERLAP=1` ＋ `KV_PACKED_GROUPS`/`SWA_META`/`PREFIX_CACHE_RETENTION_INTERVAL=4096`：在 `>=14K` prefix cache 命中時會觸發非同步 `cudaErrorIllegalAddress`（HTTP 500 引擎當機）；全關後 `0/11` 當機且保留完整 `1,990,804 tokens` FP8 KV 快取。
   > - 注意：上游 `run.sh` 對空字串會回退成 `PREFIX_CACHE_RETENTION_INTERVAL=4096`，必須明確設為 `0`。

## 授權說明

本目錄內之 `roce_direct_ar.{cu,py}`、`gpu_suffix_ext.py` 與 `dspark_adaptive_b2cap.patch` 採本專案 [Apache-2.0](../../LICENSE)；上游 `vllm-exl3` 插件採 `AGPL-3.0-only`，請依上游授權條款辦理。
