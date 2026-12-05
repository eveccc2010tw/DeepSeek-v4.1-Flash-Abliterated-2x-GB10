# 實機經驗與調校取捨

## 去限制是權重 graft，不是啟動參數

這套配方把 drowzeys 的 `exl3_wo_b_l10_35_mia29.safetensors` 接到 Mia EAQ v1.1：覆蓋 layers 10–35 的 26 個 attention output projection，共 104 個 EXL3 tensors。不是把 GLP vector 加到 runtime，也不是改 system prompt。其餘專家、vision、MTP 與 Engram 仍來自固定底座。

覆層最初的目標是 Mia EAQ v1。官方固定 recipe 的 `ABLIT=1` **拒絕 v1.1**；這裡記錄的是已部署驗收的客製組合，不能把 `EAQ_V1_1=1 ABLIT=1 ./start.sh` 當成一鍵安裝指令。shape／dtype 對得上及成功載入不代表已證明與原始模型品質等價。本次沒有廣泛品質或拒答率評估。

graft 應另建目錄，stock 留存。保留 MTP 原始 dtype，不加 `--jay-zig`；檢查 `n_edited=104`、`n_cast_f32=0`、`jay_zig_casts=false`。改模型後重建兩端原生 rank cache，Python 版本的 cache 不能直接交給原生 Zig 引擎。

## 48-row 與普通生成測速

round_rows／copy_rows 都設 48，兩個 rank 的 pool／streams／graphs 必須一致。helper 的相容預設仍是 32-row，**必須使用本專案範例 JSON 的明確設定**，不能只靠預設值重現現役。保留 copy skip、batch skip、自複製 cap 與 multi 的既有策略，沒有加入未採用的 `0104-prefetch-overlap.patch`。

Copy workload、普通生成、prefill 與並行總吞吐是不同測項。複製既有程式碼時的高 tok/s 不等於一般解題速度；並行 aggregate 也不能當成單一路速度。最新 A/B 兩邊都已是 48-row，不能用它推論 32→48 的效益。

## 記憶體要看 MemAvailable

GB10 的 GPU 和主機共用記憶體。`context=1M` 是請求上限，不是可配置記憶體的保證；載入時的 reserve 計算也不是另外保留的實體 RAM。先量兩端 MemAvailable，長文、graphs 與外部工作負載都會影響餘裕。

| 設定 | 本配方值 | 用意 |
| --- | ---: | --- |
| KV sharding／pool | 開啟／2,101,248 | 每端保留自己的 KV 分片 |
| graph cap | 128 | 限制長時間累積的 CUDA graphs |
| NCCL channels | 8 | 控制通訊資源占用 |
| prompt cache | 0.5 GiB | 快取狀態預算，與 KV pool 不是同一物件 |
| SSD spill | 每端 32 GiB | 保留可恢復的長對話狀態 |
| spill free floor | 35 GiB | 剩餘磁碟低於門檻時限制 spill |
| memguard soft／hold | 2.0 GiB／4 秒 | 持續低水位才停止 rank |
| memguard hard | 1.0 GiB | 連續兩次約 0.25 秒取樣低於門檻即處理 |

guard 先於 rank 啟動；一端 rank 結束，由 supervisor 停整對。停止 rank 失敗時不能先拆掉它的 guard。Supervisor 啟動新 pair 前要求兩端各 110 GiB MemAvailable；接管已健康運行的雙 rank 不要求再空出一份模型記憶體。

本配方的 2.0 GiB soft floor 是這組硬體的實測設定，不能保證其他桌面工作負載也足夠。最近測試仍未刻意觸發 hard guard 或 rank crash。

## RDMA Proxy 綁核與 Engram 預讀（2026-11-20 更新）

以下兩項都在既有 `fbbc9713`＋`c7f2b85`（含補丁 0035 與 0068）映像內建，不需重編引擎，透過雙端環境變數即可切換：

- **`TF_DS_RDMA_CPUS=0`（補丁 0068）**：`tf-rdma-proxy` 在 decode 期間會持續 busy-poll，未綁核時常被排程到 GB10 的 Cortex-X925（3.9 GHz）大核。設為 `0` 後透過 `taskset -pc` 確認雙端 proxy 均固定在 CPU 0（Cortex-A725 2.8 GHz 小核）。單流與 3-stream 總吞吐量皆持平（差異 `<1%`，與上游補丁註解一致），輸出完全一致，3-stream 壓測時雙機 `acpitz` 峰值溫度降低約 2–4.5 °C。
- **`TF_DS_ENGRAM_LEAD=1`（引擎內建＋補丁 0035）**：讓每個 Engram 層用獨立 reader 執行緒提前一個 chunk 預讀下一塊 prompt rows，與計算重疊。在 `O_DIRECT`（`TF_DS_ENGRAM_AIO=1`）實測下，64K 冷啟動 prefill TTFT 由 `29.841s`／`30.316s` 縮短至 `28.690s`（`-4.6%`／`+4.8% tok/s`），131K 冷啟動 TTFT 由 `62.108s`／`63.343s` 縮短至 `59.186s`（`-5.6%`／`+6.0% tok/s`）；131K 最低 `MemAvailable` 維持 `6.744 / 7.311 GiB`，未增加記憶體壓力。
- **不適用項說明**：對照同期間公開的 `GLM-5.3-Flash-DGX-Sparks-1104` 配方，其 `TF_GLM_PDL`、`qmmf`、DFlash2 草稿模型與 4bpw `mcg` 屬 GLM-5.3 架構專用，DeepSeek-V4.1（CSA2 + Engram + `/kit`）不適用；本配方已啟用 `KV_SHARD=1`、`L2_PREFETCH=1`、`HC_SIDE=1`、`ENGRAM_AIO=1`、`GRAPHS=1`（cap 128）、`ROUND_ROWS=48` 與 32 GiB SSD spill。

## 雙 Rail RoCE（2026-12-05 更新）

DGX Spark／GB10 的 ConnectX-7 單一 QSFP 埠暴露兩條獨立 PCIe link（兩組 netdev 與兩組 RDMA 裝置，常見為 `rocep1s0f1` 與 `roceP2p1s0f1`）。`bertholomus/TensorFold@fbbc9713` 原生即支援逗號分隔多裝置，免重編映像即可將 TP=2 decode 的 one-hop `rdma_gather` 與 NCCL 通訊分攤至雙 rail：

- **前置條件**：確認兩端兩組介面皆配置互連子網且 `ibdev2netdev` 顯示 `Up`、兩組裝置的 RoCE v2 GID index 一致（本實機皆為 `gid_index=3`、`path_mtu=5`），並於容器掛入兩組裝置對應的 `/dev/infiniband/uverbs*`。
- **設定方式**：將 `hostspec` 的 `rdma_device` 設為逗號分隔雙裝置並加 `"nccl_cross_nic": 0`（對應 `TF_RDMA_DEVICES`、`NCCL_IB_HCA`、worker `--rdma` 與 `NCCL_CROSS_NIC=0`）。啟動日誌兩端皆會出現 `rail 0` 與 `rail 1`，硬體 port 計數器確認呈 50% / 50% 分流。
- **實測收益與上線驗證**：A1 → B → A2 對照中，短提示串列 `+2.30%`（`90.91 → 93.00 tok/s`）、1735-token 較長提示 `+1.76%`（TTFT `-5.33%`）、3-stream 併發 `+4.24%`（sum `135.65 → 141.41 tok/s`）、Cold 64K Prefill TTFT **`-10.75%`（`30.45s → 27.18s`）**。正式切換上線後實測亦驗證 matched 短提示 `92.64 tok/s`、1735-token `87.03 tok/s`（TTFT `1.052s`）、3-stream `141.43 tok/s`、Cold 64K TTFT `27.178s`（`2,397.5 tok/s`）、Cold 131K TTFT **`56.554s`（`2,309.5 tok/s`）**（`MemAvailable` 最低 `6.353 / 6.846 GiB`），所有測項 `output_sha256` 完全一致且無額外記憶體壓力。

## 長文快取要分清楚 RAM 與 SSD

`fill_chunks=1`、`fill_first=1`、`fill_cut_in=8192` 讓長 prefill 之間可插入短請求。實測短請求 4.618 秒完成，早於長請求約 146 秒首字。這是該 workload 的結果，不是所有請求的延遲保證。

0101 每 65,536 tokens 保留 RAM 進度點，75 秒取消後重送命中 131,072 tokens；這不等於中途進度已落 SSD。雙 rank 重啟後，另確認 `disk_hits_committed` 由 0 增至正值，才把約 299K 的命中稱為真正 SSD restore。快取、spill 及其他已有能力不能全部歸因成此次更新新增。

## 編譯與回退

四核心編譯曾撞上 3,584 MiB build cgroup 上限；改成 CPU 0 單核心，RAM 和 memory-swap 同為 3584m、cpu-shares=2 後成功。memory-swap 等於 memory 表示沒有額外 swap 額度。容器 cgroup 能限制編譯工作，仍需監看共用主機總記憶體；請勿把它當成主機不會 OOM 的保證。

換引擎先保存舊 image ID、容器設定、權重／template 指紋與獨立 spill。候選先建不啟動，完整停止舊 pair 後才啟新 pair，不能同時載入兩份完整模型。新舊版本的 spill 身分不同，不要共用路徑或硬改 identity 嘗試命中舊 cache。回退時先停新 pair，還原舊 pair 設定及原 spill，再啟 worker、head 與 smoke 驗收。

原部署使用受管 SSH；公開版 supervisor 改為 OpenSSH alias，沿用相同 pair 狀態機。此移植已做單元驗證，尚未在另一組硬體重新部署。正式 supervisor 曾有 SSH 失敗，後續同服務環境連線與受控重啟正常；根因沒有重現，不宣稱已修復根因。
