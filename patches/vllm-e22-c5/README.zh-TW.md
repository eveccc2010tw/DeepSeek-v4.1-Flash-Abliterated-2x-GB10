# vLLM `sfxnz e22-perf7` 路線 A 單流優化補丁（C5：項目 1＋項目 2）

本目錄提供可直接掛載於 [sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark)（`e22-perf7`）的兩項可開關單流 decode 加速補丁（預設皆為 `0` 關閉，不影響原版）：

| 檔案 | 角色 |
| --- | --- |
| `roce_direct_ar.cu` + `roce_direct_ar.py` | **項目 2：雙軌 200G RoCEv2 Direct All-Reduce**（4-SM 協同單一 CUDA-Graph 可錄製 kernel + GB10 Coherent UMA 零拷貝 doorbell + 接收端 GPU 直接輪詢 RDMA WRITE 尾標記、免接收端 CPU 參與 + L2 熱讀取 `in_ptr`；`<= 1 MiB` SUM 張量走雙軌直連，超大 prefill 自動回退原 NCCL `GraphEagerRouter`） |
| `gpu_suffix_ext.py` | **項目 1：GPU 零延遲 Prompt 錨定 Suffix Draft Extender**（CPU O(1) 4-gram 僅對 `prompt_len >= 256` 之原文改寫輸出寬度提示 `M=12/15/18`；GPU 1024-wide Triton kernel 直接掃描 `req_states.all_token_ids.gpu`＋Block-1 精確草稿，跳過 3 層 Block-2 前向並以 `b2_cap` 遮罩未填滿尾槽） |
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
4. 在 `run.sh` 的 `FORWARD_ENVS` 加入開關變數後即可動態切換：
   ```bash
   DSV41_ROCE_DIRECT_AR=1 \
   DSV41_ROCE_AR_HEAD_IP=<head-roce-ip> \
   DSV41_ROCE_AR_PORT=29660 \
   DSV41_ROCE_AR_DEVS=roce0,roce1 \
   DSV41_GPU_SUFFIX_EXT=1 \
   DSV41_GPU_SUFFIX_MIN_MATCH=4 \
   DSV41_GPU_SUFFIX_MAX_EXTRA=12 \
   DSV41_GPU_SUFFIX_FACTOR=2.5 \
   DSV41_GPU_SUFFIX_MAX_HIST=16384
   ```

## 授權說明

本目錄內之 `roce_direct_ar.{cu,py}`、`gpu_suffix_ext.py` 與 `dspark_adaptive_b2cap.patch` 採本專案 [Apache-2.0](../../LICENSE)；上游 `vllm-exl3` 插件採 `AGPL-3.0-only`，請依上游授權條款辦理。
