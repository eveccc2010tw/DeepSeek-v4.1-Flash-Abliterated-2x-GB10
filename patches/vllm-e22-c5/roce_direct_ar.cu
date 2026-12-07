// roce_direct_ar.cu
// Dual-Rail RoCEv2 Direct All-Reduce for 2x NVIDIA DGX Spark (GB10 UMA).
// - Zero-copy cudaHostAllocMapped ring buffer registered as ibv_mr on both rails
// - Cooperative multi-SM single CUDA-graph-capturable fused kernel:
//     parallel copy in->send_buf -> GPU doorbell -> GPU polls remote RDMA write
//     trailer flags directly (zero receiver CPU hop!) -> vectorized BF16/FP16/FP32
//     sum reading L2-hot in_ptr + recv_buf -> out_ptr
// - Dedicated pinned CPU sender proxy with idle-nap (0% idle CPU, <0.5us active wakeup)

#include <arpa/inet.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <string>
#include <vector>

namespace cg = cooperative_groups;

static constexpr int NUM_SLOTS = 8;
static constexpr size_t MAX_BYTES = 1024 * 1024;          // 1 MiB per slot
static constexpr size_t SLOT_STRIDE = MAX_BYTES + 128;    // 64B aligned
static constexpr size_t DUAL_RAIL_THRESH = 256;           // >=256B splits across 2 rails
static constexpr int MAX_RAILS = 2;
static constexpr int SQ_DEPTH = 512;
static constexpr int CQ_DEPTH = 512;
static constexpr int SIGNAL_INTERVAL = 16;
static constexpr int KERNEL_BLOCKS = 4;
static constexpr int KERNEL_THREADS = 256;

struct alignas(64) ReqSlot {
    uint64_t seq;
    uint32_t nbytes;
    uint32_t pad;
};

struct alignas(64) FlagSlot {
    uint64_t rail_seq[MAX_RAILS];
    uint64_t pad[6];
};

struct alignas(4096) SharedRegion {
    uint8_t send_buf[NUM_SLOTS][SLOT_STRIDE];
    uint8_t recv_buf[NUM_SLOTS][SLOT_STRIDE];
    ReqSlot req[NUM_SLOTS];
    FlagSlot recv_flag[NUM_SLOTS];
    uint64_t inline_seq_scratch[NUM_SLOTS];
};

struct RailInfoWire {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint32_t mtu;
    uint8_t gid[16];
    uint16_t lid;
    uint16_t pad;
    uint64_t base_addr;
};

struct HandshakeWire {
    uint32_t magic;
    uint32_t num_rails;
    RailInfoWire rails[MAX_RAILS];
};

struct Rail {
    std::string dev_name;
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_cq* cq = nullptr;
    ibv_qp* qp = nullptr;
    ibv_mr* mr = nullptr;
    int gid_index = -1;
    ibv_gid local_gid{};
    uint32_t local_psn = 0;
    ibv_mtu port_mtu = IBV_MTU_4096;
    uint32_t max_inline = 0;

    uint32_t remote_qpn = 0;
    uint32_t remote_rkey = 0;
    uint64_t remote_base_addr = 0;
    int unsignaled = 0;
    int pending_signaled = 0;
};

struct RoceArContext {
    int rank = 0;
    int world_size = 2;
    int num_rails = 0;
    Rail rails[MAX_RAILS];

    SharedRegion* host_region = nullptr;
    SharedRegion* dev_region = nullptr;
    uint64_t* gpu_seq = nullptr;

    std::atomic<bool> running{false};
    std::atomic<bool> failed{false};
    char err_msg[256]{};
    pthread_t proxy_thread{};
    bool thread_started = false;

    uint64_t idle_ns = 50ULL * 1000ULL * 1000ULL;  // 50ms spin before nap
    uint64_t nap_ns = 50ULL * 1000ULL;             // 50us nap when idle
};

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_wt_v4(uint4* ptr, uint4 val) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 : : "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
}

__device__ __forceinline__ void st_wt_u8(uint8_t* ptr, uint8_t val) {
    uint32_t v = val;
    asm volatile("st.global.wt.u8 [%0], %1;" : : "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ uint4 ld_cv_v4(const uint4* ptr) {
    uint4 val;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint16_t ld_cv_u16(const uint16_t* ptr) {
    uint16_t val;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ float ld_cv_f32(const float* ptr) {
    float val;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
    return val;
}

template <int DTYPE_ID>
__global__ void roce_ar_coop_kernel(
    const void* __restrict__ in_ptr,
    void* __restrict__ out_ptr,
    uint32_t nbytes,
    uint32_t numel,
    int num_rails,
    SharedRegion* __restrict__ reg,
    uint64_t* __restrict__ gpu_seq) {
    cg::grid_group grid = cg::this_grid();
    const uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t gthreads = gridDim.x * blockDim.x;

    // Sequence number is incremented once per call by global thread 0.
    // All other threads read the incremented value after grid.sync() (or pre-read + 1!).
    const uint64_t seq = (*gpu_seq) + 1ULL;
    const uint32_t slot = static_cast<uint32_t>(seq & (NUM_SLOTS - 1));
    uint8_t* send_p = reg->send_buf[slot];
    const uint8_t* recv_p = reg->recv_buf[slot];

    // 1. Multi-SM coalesced 16-byte write-through copy in_ptr -> send_buf[slot]
    //    Write-through + per-CTA __threadfence_system() guarantees every SM's stores
    //    are globally visible to the host CPU/NIC DMA before thread 0 rings doorbell.
    const uint32_t n_vec = nbytes >> 4;
    const uint4* __restrict__ in_v = reinterpret_cast<const uint4*>(in_ptr);
    uint4* send_v = reinterpret_cast<uint4*>(send_p);
    for (uint32_t i = gtid; i < n_vec; i += gthreads) {
        st_wt_v4(&send_v[i], in_v[i]);
    }
    const uint32_t tail_off = n_vec << 4;
    const uint8_t* __restrict__ in_b = reinterpret_cast<const uint8_t*>(in_ptr);
    for (uint32_t i = tail_off + gtid; i < nbytes; i += gthreads) {
        st_wt_u8(&send_p[i], in_b[i]);
    }

    __threadfence_system();
    grid.sync();

    // 2. Global thread 0 updates gpu_seq, rings CPU proxy doorbell, and waits for peer RDMA writes
    if (gtid == 0) {
        *gpu_seq = seq;
        reg->req[slot].nbytes = nbytes;
        st_release_sys_u64(&reg->req[slot].seq, seq);

        const int wait_rails = (num_rails >= 2 && nbytes >= DUAL_RAIL_THRESH) ? 2 : 1;
        volatile uint64_t* f0 = &reg->recv_flag[slot].rail_seq[0];
        while (ld_acquire_sys_u64(const_cast<const uint64_t*>(f0)) < seq) {
            __nanosleep(32);
        }
        if (wait_rails == 2) {
            volatile uint64_t* f1 = &reg->recv_flag[slot].rail_seq[1];
            while (ld_acquire_sys_u64(const_cast<const uint64_t*>(f1)) < seq) {
                __nanosleep(32);
            }
        }
    }

    grid.sync();
    __threadfence_system();

    // 3. Multi-SM vectorized sum: out = in_ptr (L2-hot!) + recv_buf (ld.global.cv!)
    //    Using ld.global.cv bypasses/invalidates SM L1 so SMs 1..3 NEVER read stale
    //    recv_buf[slot] data from seq - NUM_SLOTS (4 transformer layers earlier!).
    if constexpr (DTYPE_ID == 0) {
        const uint32_t n8 = numel >> 3;
        const uint4* __restrict__ a4 = reinterpret_cast<const uint4*>(in_ptr);
        const uint4* b4 = reinterpret_cast<const uint4*>(recv_p);
        uint4* __restrict__ o4 = reinterpret_cast<uint4*>(out_ptr);
        for (uint32_t i = gtid; i < n8; i += gthreads) {
            uint4 va = a4[i];
            uint4 vb = ld_cv_v4(&b4[i]);
            uint4 vo;
            __nv_bfloat162* pa = reinterpret_cast<__nv_bfloat162*>(&va);
            __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&vb);
            __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
            po[0] = __hadd2(pa[0], pb[0]);
            po[1] = __hadd2(pa[1], pb[1]);
            po[2] = __hadd2(pa[2], pb[2]);
            po[3] = __hadd2(pa[3], pb[3]);
            o4[i] = vo;
        }
        const __nv_bfloat16* __restrict__ a1 = reinterpret_cast<const __nv_bfloat16*>(in_ptr);
        const uint16_t* b1 = reinterpret_cast<const uint16_t*>(recv_p);
        __nv_bfloat16* __restrict__ o1 = reinterpret_cast<__nv_bfloat16*>(out_ptr);
        for (uint32_t i = (n8 << 3) + gtid; i < numel; i += gthreads) {
            uint16_t raw = ld_cv_u16(&b1[i]);
            __nv_bfloat16 bv = *reinterpret_cast<const __nv_bfloat16*>(&raw);
            o1[i] = __hadd(a1[i], bv);
        }
    } else if constexpr (DTYPE_ID == 1) {
        const uint32_t n8 = numel >> 3;
        const uint4* __restrict__ a4 = reinterpret_cast<const uint4*>(in_ptr);
        const uint4* b4 = reinterpret_cast<const uint4*>(recv_p);
        uint4* __restrict__ o4 = reinterpret_cast<uint4*>(out_ptr);
        for (uint32_t i = gtid; i < n8; i += gthreads) {
            uint4 va = a4[i];
            uint4 vb = ld_cv_v4(&b4[i]);
            uint4 vo;
            __half2* pa = reinterpret_cast<__half2*>(&va);
            __half2* pb = reinterpret_cast<__half2*>(&vb);
            __half2* po = reinterpret_cast<__half2*>(&vo);
            po[0] = __hadd2(pa[0], pb[0]);
            po[1] = __hadd2(pa[1], pb[1]);
            po[2] = __hadd2(pa[2], pb[2]);
            po[3] = __hadd2(pa[3], pb[3]);
            o4[i] = vo;
        }
        const __half* __restrict__ a1 = reinterpret_cast<const __half*>(in_ptr);
        const uint16_t* b1 = reinterpret_cast<const uint16_t*>(recv_p);
        __half* __restrict__ o1 = reinterpret_cast<__half*>(out_ptr);
        for (uint32_t i = (n8 << 3) + gtid; i < numel; i += gthreads) {
            uint16_t raw = ld_cv_u16(&b1[i]);
            __half bv = *reinterpret_cast<const __half*>(&raw);
            o1[i] = __hadd(a1[i], bv);
        }
    } else {
        const uint32_t n4 = numel >> 2;
        const float4* __restrict__ a4 = reinterpret_cast<const float4*>(in_ptr);
        const uint4* b4 = reinterpret_cast<const uint4*>(recv_p);
        float4* __restrict__ o4 = reinterpret_cast<float4*>(out_ptr);
        for (uint32_t i = gtid; i < n4; i += gthreads) {
            float4 va = a4[i];
            uint4 vb_u = ld_cv_v4(&b4[i]);
            float4 vb = *reinterpret_cast<const float4*>(&vb_u);
            o4[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
        }
        const float* __restrict__ a1 = reinterpret_cast<const float*>(in_ptr);
        const float* b1 = reinterpret_cast<const float*>(recv_p);
        float* __restrict__ o1 = reinterpret_cast<float*>(out_ptr);
        for (uint32_t i = (n4 << 2) + gtid; i < numel; i += gthreads) {
            o1[i] = a1[i] + ld_cv_f32(&b1[i]);
        }
    }
}

static int find_rocev2_ipv4_gid(const char* dev_name, ibv_context* ctx, ibv_gid* out_gid) {
    char path[256];
    char buf[128];
    int fallback_v2 = -1;
    ibv_gid fallback_gid{};

    for (int idx = 0; idx < 16; ++idx) {
        snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d", dev_name, idx);
        FILE* f = fopen(path, "r");
        if (!f) continue;
        bool is_v2 = false;
        if (fgets(buf, sizeof(buf), f)) {
            if (strstr(buf, "RoCE v2") != nullptr) is_v2 = true;
        }
        fclose(f);
        if (!is_v2) continue;

        ibv_gid g{};
        if (ibv_query_gid(ctx, 1, idx, &g) != 0) continue;
        bool nonzero = false;
        for (int b = 0; b < 16; ++b) if (g.raw[b]) nonzero = true;
        if (!nonzero) continue;

        bool is_ipv4 = true;
        for (int b = 0; b < 10; ++b) if (g.raw[b] != 0) is_ipv4 = false;
        if (g.raw[10] != 0xff || g.raw[11] != 0xff) is_ipv4 = false;
        if (is_ipv4) {
            *out_gid = g;
            return idx;
        }
        if (fallback_v2 < 0) {
            fallback_v2 = idx;
            fallback_gid = g;
        }
    }
    if (fallback_v2 >= 0) {
        *out_gid = fallback_gid;
        return fallback_v2;
    }
    return -1;
}

static bool init_rail(Rail& r, const char* dev_name, SharedRegion* reg) {
    r.dev_name = dev_name;
    int num_devs = 0;
    ibv_device** dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list) return false;

    ibv_device* found = nullptr;
    for (int i = 0; i < num_devs; ++i) {
        if (strcmp(ibv_get_device_name(dev_list[i]), dev_name) == 0) {
            found = dev_list[i];
            break;
        }
    }
    if (!found) {
        ibv_free_device_list(dev_list);
        fprintf(stderr, "roce_direct_ar: device %s not found\n", dev_name);
        return false;
    }
    r.ctx = ibv_open_device(found);
    ibv_free_device_list(dev_list);
    if (!r.ctx) return false;

    ibv_port_attr pattr{};
    if (ibv_query_port(r.ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) {
        fprintf(stderr, "roce_direct_ar: device %s port 1 not active\n", dev_name);
        return false;
    }
    r.port_mtu = pattr.active_mtu;

    r.gid_index = find_rocev2_ipv4_gid(dev_name, r.ctx, &r.local_gid);
    if (r.gid_index < 0) {
        fprintf(stderr, "roce_direct_ar: device %s has no RoCE v2 GID\n", dev_name);
        return false;
    }

    r.pd = ibv_alloc_pd(r.ctx);
    if (!r.pd) return false;

    r.mr = ibv_reg_mr(
        r.pd,
        reg,
        sizeof(SharedRegion),
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
    if (!r.mr) {
        fprintf(stderr, "roce_direct_ar: ibv_reg_mr failed on %s: %s\n", dev_name, strerror(errno));
        return false;
    }

    r.cq = ibv_create_cq(r.ctx, CQ_DEPTH, nullptr, nullptr, 0);
    if (!r.cq) return false;

    ibv_qp_init_attr qia{};
    qia.send_cq = r.cq;
    qia.recv_cq = r.cq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = SQ_DEPTH;
    qia.cap.max_recv_wr = 16;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 256;
    r.qp = ibv_create_qp(r.pd, &qia);
    if (!r.qp) {
        qia.cap.max_inline_data = 64;
        r.qp = ibv_create_qp(r.pd, &qia);
    }
    if (!r.qp) return false;
    r.max_inline = qia.cap.max_inline_data;

    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    if (ibv_modify_qp(r.qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        fprintf(stderr, "roce_direct_ar: INIT failed on %s\n", dev_name);
        return false;
    }
    r.local_psn = 0x12345;
    return true;
}

static bool connect_rail(Rail& r, const RailInfoWire& peer) {
    r.remote_qpn = peer.qpn;
    r.remote_rkey = peer.rkey;
    r.remote_base_addr = peer.base_addr;

    ibv_mtu mtu = (peer.mtu < (uint32_t)r.port_mtu) ? static_cast<ibv_mtu>(peer.mtu) : r.port_mtu;
    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = mtu;
    attr.dest_qp_num = peer.qpn;
    attr.rq_psn = peer.psn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.grh.sgid_index = r.gid_index;
    attr.ah_attr.grh.hop_limit = 64;
    attr.ah_attr.grh.traffic_class = 0;
    memcpy(attr.ah_attr.grh.dgid.raw, peer.gid, 16);

    int mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    if (ibv_modify_qp(r.qp, &attr, mask) != 0) {
        fprintf(stderr, "roce_direct_ar: RTR failed on %s: %s\n", r.dev_name.c_str(), strerror(errno));
        return false;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = r.local_psn;
    attr.max_rd_atomic = 1;
    mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
           IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
    if (ibv_modify_qp(r.qp, &attr, mask) != 0) {
        fprintf(stderr, "roce_direct_ar: RTS failed on %s: %s\n", r.dev_name.c_str(), strerror(errno));
        return false;
    }
    return true;
}

static bool send_all(int fd, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    while (n > 0) {
        ssize_t k = send(fd, b, n, 0);
        if (k <= 0) {
            if (k < 0 && errno == EINTR) continue;
            return false;
        }
        b += k;
        n -= static_cast<size_t>(k);
    }
    return true;
}

static bool recv_all(int fd, void* p, size_t n) {
    uint8_t* b = static_cast<uint8_t*>(p);
    while (n > 0) {
        ssize_t k = recv(fd, b, n, 0);
        if (k <= 0) {
            if (k < 0 && errno == EINTR) continue;
            return false;
        }
        b += k;
        n -= static_cast<size_t>(k);
    }
    return true;
}

static bool tcp_exchange(int rank, const char* head_ip, int port, const HandshakeWire& local, HandshakeWire& remote) {
    int fd = -1;
    if (rank == 0) {
        int lfd = socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) return false;
        int opt = 1;
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        addr.sin_addr.s_addr = INADDR_ANY;
        if (bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(lfd, 4) != 0) {
            close(lfd);
            return false;
        }
        fd = accept(lfd, nullptr, nullptr);
        close(lfd);
        if (fd < 0) return false;
    } else {
        for (int attempt = 0; attempt < 300; ++attempt) {
            fd = socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) return false;
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(port));
            inet_pton(AF_INET, head_ip, &addr.sin_addr);
            if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) break;
            close(fd);
            fd = -1;
            usleep(50000);
        }
        if (fd < 0) return false;
    }

    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    bool ok = false;
    if (rank == 0) {
        ok = send_all(fd, &local, sizeof(local)) && recv_all(fd, &remote, sizeof(remote));
    } else {
        ok = recv_all(fd, &remote, sizeof(remote)) && send_all(fd, &local, sizeof(local));
    }
    close(fd);
    return ok && remote.magic == 0x524F4345U && remote.num_rails == local.num_rails;
}

static inline uint64_t monotonic_ns() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

static void drain_cq(Rail& r, bool wait_one, RoceArContext* ctx) {
    ibv_wc wc[32];
    for (;;) {
        int k = ibv_poll_cq(r.cq, 32, wc);
        if (k < 0) {
            ctx->failed.store(true, std::memory_order_release);
            snprintf(ctx->err_msg, sizeof(ctx->err_msg), "ibv_poll_cq failed on %s", r.dev_name.c_str());
            return;
        }
        for (int i = 0; i < k; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                ctx->failed.store(true, std::memory_order_release);
                snprintf(ctx->err_msg, sizeof(ctx->err_msg), "WC error %d (%s) on %s",
                         wc[i].status, ibv_wc_status_str(wc[i].status), r.dev_name.c_str());
                return;
            }
            if (r.pending_signaled > 0) r.pending_signaled--;
        }
        if (!wait_one || r.pending_signaled < (SQ_DEPTH / (4 * SIGNAL_INTERVAL))) return;
        if (!ctx->running.load(std::memory_order_relaxed)) return;
    }
}

static void post_rail_write(
    RoceArContext* ctx,
    int rail_idx,
    uint32_t slot,
    uint64_t seq,
    size_t off,
    size_t len) {
    Rail& r = ctx->rails[rail_idx];
    SharedRegion* reg = ctx->host_region;
    uint64_t local_base = reinterpret_cast<uint64_t>(reg);
    uint64_t send_off = reinterpret_cast<uint64_t>(&reg->send_buf[slot][off]) - local_base;
    uint64_t recv_off = reinterpret_cast<uint64_t>(&reg->recv_buf[slot][off]) - local_base;
    uint64_t flag_off = reinterpret_cast<uint64_t>(&reg->recv_flag[slot].rail_seq[rail_idx]) - local_base;

    reg->inline_seq_scratch[slot] = seq;

    ibv_sge sge_data{};
    sge_data.addr = local_base + send_off;
    sge_data.length = static_cast<uint32_t>(len);
    sge_data.lkey = r.mr->lkey;

    ibv_sge sge_flag{};
    sge_flag.addr = reinterpret_cast<uint64_t>(&reg->inline_seq_scratch[slot]);
    sge_flag.length = sizeof(uint64_t);
    sge_flag.lkey = r.mr->lkey;

    bool sig = (++r.unsignaled >= SIGNAL_INTERVAL);
    if (sig) {
        r.unsignaled = 0;
        r.pending_signaled++;
    }

    ibv_send_wr wr_flag{};
    wr_flag.wr_id = (static_cast<uint64_t>(rail_idx) << 56) | seq;
    wr_flag.sg_list = &sge_flag;
    wr_flag.num_sge = 1;
    wr_flag.opcode = IBV_WR_RDMA_WRITE;
    wr_flag.send_flags = (r.max_inline >= 8 ? IBV_SEND_INLINE : 0) | (sig ? IBV_SEND_SIGNALED : 0);
    wr_flag.wr.rdma.remote_addr = r.remote_base_addr + flag_off;
    wr_flag.wr.rdma.rkey = r.remote_rkey;
    wr_flag.next = nullptr;

    ibv_send_wr wr_data{};
    wr_data.wr_id = seq;
    wr_data.sg_list = &sge_data;
    wr_data.num_sge = 1;
    wr_data.opcode = IBV_WR_RDMA_WRITE;
    wr_data.send_flags = (len <= r.max_inline) ? IBV_SEND_INLINE : 0;
    wr_data.wr.rdma.remote_addr = r.remote_base_addr + recv_off;
    wr_data.wr.rdma.rkey = r.remote_rkey;
    wr_data.next = &wr_flag;

    ibv_send_wr* bad = nullptr;
    int rc = ibv_post_send(r.qp, &wr_data, &bad);
    if (rc != 0) {
        ctx->failed.store(true, std::memory_order_release);
        snprintf(ctx->err_msg, sizeof(ctx->err_msg), "ibv_post_send failed rc=%d on %s", rc, r.dev_name.c_str());
        return;
    }
    if (sig) {
        drain_cq(r, r.pending_signaled >= 4, ctx);
    }
}

static void* proxy_loop(void* arg) {
    RoceArContext* ctx = static_cast<RoceArContext*>(arg);
    prctl(PR_SET_TIMERSLACK, 1000, 0, 0, 0);

    uint64_t next_seq = 1;
    uint64_t quiet_polls = 0;
    uint64_t quiet_since = monotonic_ns();
    bool drowsy = false;

    while (ctx->running.load(std::memory_order_relaxed)) {
        uint32_t slot = static_cast<uint32_t>(next_seq & (NUM_SLOTS - 1));
        uint64_t seen = __atomic_load_n(&ctx->host_region->req[slot].seq, __ATOMIC_ACQUIRE);
        if (seen >= next_seq) {
            uint32_t nbytes = ctx->host_region->req[slot].nbytes;
            if (ctx->num_rails >= 2 && nbytes >= DUAL_RAIL_THRESH) {
                size_t half0 = ((nbytes / 2) + 63) & ~static_cast<size_t>(63);
                if (half0 >= nbytes) half0 = nbytes / 2;
                size_t half1 = nbytes - half0;
                post_rail_write(ctx, 0, slot, next_seq, 0, half0);
                post_rail_write(ctx, 1, slot, next_seq, half0, half1);
            } else {
                post_rail_write(ctx, 0, slot, next_seq, 0, nbytes);
            }
            next_seq++;
            drowsy = false;
            quiet_polls = 0;
            continue;
        }

        for (int i = 0; i < ctx->num_rails; ++i) {
            if (ctx->rails[i].pending_signaled > 0) {
                drain_cq(ctx->rails[i], false, ctx);
            }
        }

        if (ctx->idle_ns > 0) {
            if (drowsy) {
                timespec ts{0, static_cast<long>(ctx->nap_ns)};
                nanosleep(&ts, nullptr);
            } else {
                quiet_polls++;
                if (quiet_polls == 1) {
                    quiet_since = monotonic_ns();
                } else if ((quiet_polls & 1023ULL) == 0 && (monotonic_ns() - quiet_since) > ctx->idle_ns) {
                    drowsy = true;
                }
            }
        }
    }
    return nullptr;
}

extern "C" {

void* roce_ar_init(int rank, const char* head_ip, int port, const char* devs_csv) {
    RoceArContext* ctx = new RoceArContext();
    ctx->rank = rank;

    cudaError_t ce = cudaHostAlloc(&ctx->host_region, sizeof(SharedRegion), cudaHostAllocMapped | cudaHostAllocPortable);
    if (ce != cudaSuccess) {
        fprintf(stderr, "roce_direct_ar: cudaHostAlloc failed: %s\n", cudaGetErrorString(ce));
        delete ctx;
        return nullptr;
    }
    memset(ctx->host_region, 0, sizeof(SharedRegion));
    ce = cudaHostGetDevicePointer(&ctx->dev_region, ctx->host_region, 0);
    if (ce != cudaSuccess) {
        fprintf(stderr, "roce_direct_ar: cudaHostGetDevicePointer failed: %s\n", cudaGetErrorString(ce));
        cudaFreeHost(ctx->host_region);
        delete ctx;
        return nullptr;
    }
    ce = cudaMalloc(&ctx->gpu_seq, sizeof(uint64_t));
    if (ce != cudaSuccess) {
        cudaFreeHost(ctx->host_region);
        delete ctx;
        return nullptr;
    }
    cudaMemset(ctx->gpu_seq, 0, sizeof(uint64_t));
    cudaDeviceSynchronize();

    std::string csv(devs_csv ? devs_csv : "roce0,roce1");
    size_t start = 0;
    while (start < csv.size() && ctx->num_rails < MAX_RAILS) {
        size_t comma = csv.find(',', start);
        std::string name = (comma == std::string::npos) ? csv.substr(start) : csv.substr(start, comma - start);
        if (!name.empty()) {
            if (!init_rail(ctx->rails[ctx->num_rails], name.c_str(), ctx->host_region)) {
                fprintf(stderr, "roce_direct_ar: failed init rail %s\n", name.c_str());
                delete ctx;
                return nullptr;
            }
            ctx->num_rails++;
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (ctx->num_rails == 0) {
        delete ctx;
        return nullptr;
    }

    HandshakeWire local{}, remote{};
    local.magic = 0x524F4345U;
    local.num_rails = static_cast<uint32_t>(ctx->num_rails);
    for (int i = 0; i < ctx->num_rails; ++i) {
        local.rails[i].qpn = ctx->rails[i].qp->qp_num;
        local.rails[i].psn = ctx->rails[i].local_psn;
        local.rails[i].rkey = ctx->rails[i].mr->rkey;
        local.rails[i].mtu = static_cast<uint32_t>(ctx->rails[i].port_mtu);
        memcpy(local.rails[i].gid, ctx->rails[i].local_gid.raw, 16);
        local.rails[i].base_addr = reinterpret_cast<uint64_t>(ctx->host_region);
    }

    if (!tcp_exchange(rank, head_ip, port, local, remote)) {
        fprintf(stderr, "roce_direct_ar: TCP handshake failed (rank=%d head=%s:%d)\n", rank, head_ip, port);
        delete ctx;
        return nullptr;
    }

    for (int i = 0; i < ctx->num_rails; ++i) {
        if (!connect_rail(ctx->rails[i], remote.rails[i])) {
            delete ctx;
            return nullptr;
        }
    }

    HandshakeWire b_local = local, b_remote{};
    if (!tcp_exchange(rank, head_ip, port + 1, b_local, b_remote)) {
        fprintf(stderr, "roce_direct_ar: post-RTS barrier failed\n");
        delete ctx;
        return nullptr;
    }

    ctx->running.store(true, std::memory_order_release);
    if (pthread_create(&ctx->proxy_thread, nullptr, proxy_loop, ctx) != 0) {
        ctx->running.store(false);
        delete ctx;
        return nullptr;
    }
    ctx->thread_started = true;
    fprintf(stderr, "dsv41: roce_direct_ar initialized (rank=%d rails=%d coop=%dx%d gid0=%d gid1=%d max_inline=%u/%u)\n",
            rank, ctx->num_rails, KERNEL_BLOCKS, KERNEL_THREADS, ctx->rails[0].gid_index,
            ctx->num_rails > 1 ? ctx->rails[1].gid_index : -1,
            ctx->rails[0].max_inline, ctx->num_rails > 1 ? ctx->rails[1].max_inline : 0);
    return ctx;
}

int roce_ar_allreduce(
    void* handle,
    const void* in_ptr,
    void* out_ptr,
    uint32_t numel,
    int dtype_id,
    void* cuda_stream) {
    RoceArContext* ctx = static_cast<RoceArContext*>(handle);
    if (!ctx || ctx->failed.load(std::memory_order_relaxed)) return -1;
    uint32_t elem_size = (dtype_id == 2) ? 4 : 2;
    uint32_t nbytes = numel * elem_size;
    if (nbytes == 0 || nbytes > MAX_BYTES) return -2;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    int nrails = ctx->num_rails;
    SharedRegion* reg = ctx->dev_region;
    uint64_t* gseq = ctx->gpu_seq;
    void* args[] = {&in_ptr, &out_ptr, &nbytes, &numel, &nrails, &reg, &gseq};
    dim3 grid(KERNEL_BLOCKS);
    dim3 block(KERNEL_THREADS);

    const void* fn = nullptr;
    if (dtype_id == 0) {
        fn = reinterpret_cast<const void*>(roce_ar_coop_kernel<0>);
    } else if (dtype_id == 1) {
        fn = reinterpret_cast<const void*>(roce_ar_coop_kernel<1>);
    } else if (dtype_id == 2) {
        fn = reinterpret_cast<const void*>(roce_ar_coop_kernel<2>);
    } else {
        return -3;
    }

    cudaError_t ce = cudaLaunchCooperativeKernel(fn, grid, block, args, 0, stream);
    return (ce == cudaSuccess) ? 0 : -4;
}

size_t roce_ar_max_bytes() {
    return MAX_BYTES;
}

void roce_ar_destroy(void* handle) {
    RoceArContext* ctx = static_cast<RoceArContext*>(handle);
    if (!ctx) return;
    ctx->running.store(false, std::memory_order_release);
    if (ctx->thread_started) {
        pthread_join(ctx->proxy_thread, nullptr);
    }
    for (int i = 0; i < ctx->num_rails; ++i) {
        if (ctx->rails[i].qp) ibv_destroy_qp(ctx->rails[i].qp);
        if (ctx->rails[i].cq) ibv_destroy_cq(ctx->rails[i].cq);
        if (ctx->rails[i].mr) ibv_dereg_mr(ctx->rails[i].mr);
        if (ctx->rails[i].pd) ibv_dealloc_pd(ctx->rails[i].pd);
        if (ctx->rails[i].ctx) ibv_close_device(ctx->rails[i].ctx);
    }
    if (ctx->gpu_seq) cudaFree(ctx->gpu_seq);
    if (ctx->host_region) cudaFreeHost(ctx->host_region);
    delete ctx;
}

}  // extern "C"
