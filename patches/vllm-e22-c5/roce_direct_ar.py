"""Dual-Rail RoCEv2 Direct All-Reduce drop-in router for 2x DGX Spark (GB10 UMA).

DSV41_ROCE_DIRECT_AR=1 (default 0). Hooks CudaCommunicator.__init__ right after
nccl_eager_twin so tp:* collectives <= DSV41_ROCE_AR_MAX_BYTES (default 1 MiB)
with ReduceOp.SUM and contiguous 16B-aligned bf16/fp16/fp32 tensors execute via
libroce_direct_ar.so (4-SM cooperative single CUDA-graph-capturable kernel +
zero-receiver-CPU dual-rail 200G RoCEv2 RDMA WRITE). Everything else (large
prefill all-reduces > max_bytes, all_gather, broadcast, non-SUM) falls back
transparently to the underlying GraphEagerRouter (NCCL).
"""

from __future__ import annotations

import ctypes
import functools
import os

ENV = "DSV41_ROCE_DIRECT_AR"
ENV_HEAD_IP = "DSV41_ROCE_AR_HEAD_IP"
ENV_PORT = "DSV41_ROCE_AR_PORT"
ENV_DEVS = "DSV41_ROCE_AR_DEVS"
ENV_MAX_BYTES = "DSV41_ROCE_AR_MAX_BYTES"

LOG_ENGAGED = "dsv41: roce direct ar engaged"

_LIB = None


def lever_on(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV, "0") or "0").strip() == "1"


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libroce_direct_ar.so")
    if not os.path.exists(so_path):
        raise FileNotFoundError(f"missing {so_path}")
    lib = ctypes.CDLL(so_path)
    lib.roce_ar_init.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p]
    lib.roce_ar_init.restype = ctypes.c_void_p
    lib.roce_ar_allreduce.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.roce_ar_allreduce.restype = ctypes.c_int
    lib.roce_ar_max_bytes.argtypes = []
    lib.roce_ar_max_bytes.restype = ctypes.c_size_t
    lib.roce_ar_destroy.argtypes = [ctypes.c_void_p]
    lib.roce_ar_destroy.restype = None
    _LIB = lib
    return lib


class RoceDirectAllReduceRouter:
    """Wraps CudaCommunicator.pynccl_comm (or GraphEagerRouter) for TP=2 SUM all_reduce."""

    def __init__(self, inner, lib, handle, max_bytes: int, log=print):
        import torch
        from torch.distributed import ReduceOp

        d = self.__dict__
        d["_inner"] = inner
        d["_lib"] = lib
        d["_handle"] = handle
        d["_max_bytes"] = int(max_bytes)
        d["_log"] = log
        d["_sum_op"] = ReduceOp.SUM
        d["_dtype_map"] = {
            torch.bfloat16: 0,
            torch.float16: 1,
            torch.float32: 2,
        }
        d["_hits"] = 0
        d["_fallbacks"] = 0
        d["_reported"] = False
        d["_destroyed"] = False

    def all_reduce(self, in_tensor, out_tensor=None, op=None, stream=None):
        import torch
        from vllm.utils.torch_utils import current_stream

        d = self.__dict__
        if op is None:
            op = d["_sum_op"]
        if (
            not d["_destroyed"]
            and op == d["_sum_op"]
            and in_tensor.is_cuda
            and in_tensor.is_contiguous()
            and (out_tensor is None or (out_tensor.is_cuda and out_tensor.is_contiguous()))
        ):
            dtype_id = d["_dtype_map"].get(in_tensor.dtype)
            if dtype_id is not None:
                numel = int(in_tensor.numel())
                nbytes = numel * int(in_tensor.element_size())
                if 0 < nbytes <= d["_max_bytes"] and (in_tensor.data_ptr() & 15) == 0:
                    if out_tensor is None:
                        out_tensor = torch.empty_like(in_tensor)
                    if (out_tensor.data_ptr() & 15) == 0:
                        s = current_stream() if stream is None else stream
                        rc = d["_lib"].roce_ar_allreduce(
                            d["_handle"],
                            in_tensor.data_ptr(),
                            out_tensor.data_ptr(),
                            numel,
                            dtype_id,
                            s.cuda_stream,
                        )
                        if rc == 0:
                            d["_hits"] += 1
                            if not d["_reported"]:
                                d["_reported"] = True
                                d["_log"](
                                    f"dsv41: roce direct ar active (first call shape={tuple(in_tensor.shape)} "
                                    f"dtype={in_tensor.dtype} bytes={nbytes} capturing={torch.cuda.is_current_stream_capturing()})",
                                    flush=True,
                                )
                            return out_tensor
        d["_fallbacks"] += 1
        return d["_inner"].all_reduce(in_tensor, out_tensor=out_tensor, op=op, stream=stream)

    def destroy(self):
        d = self.__dict__
        if not d["_destroyed"]:
            d["_destroyed"] = True
            try:
                d["_lib"].roce_ar_destroy(d["_handle"])
            except Exception:
                pass
        return d["_inner"].destroy()

    def __getattr__(self, name):
        return getattr(self.__dict__["_inner"], name)

    def __setattr__(self, name, value):
        raise AttributeError(f"RoceDirectAllReduceRouter is read-only ({name})")


def install(env=None, log=print) -> str:
    env = os.environ if env is None else env

    def say(msg):
        log(msg, flush=True) if log is print else log(msg)

    if not lever_on(env):
        return "off"

    try:
        lib = _load_lib()
        from vllm.distributed.device_communicators import cuda_communicator as cc

        orig_init = cc.CudaCommunicator.__init__
        if getattr(orig_init, "_dsv41_roce_ar", False):
            return "armed"

        @functools.wraps(orig_init)
        def wrapped_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            name = str(getattr(self, "unique_name", "") or "")
            kind = name.split(":", 1)[0]
            world = int(getattr(self, "world_size", 1) or 1)
            rank = int(getattr(self, "rank", 0) or 0)
            inner = getattr(self, "pynccl_comm", None)
            if kind != "tp" or world != 2 or inner is None or getattr(inner, "disabled", True):
                return
            head_ip = (
                env.get(ENV_HEAD_IP)
                or env.get("HEAD_IP")
                or env.get("MASTER_ADDR")
                or "127.0.0.1"
            ).strip()
            port = int((env.get(ENV_PORT, "29660") or "29660").strip())
            devs = (
                env.get(ENV_DEVS)
                or env.get("NCCL_IB_HCA")
                or "roce0,roce1"
            ).strip()
            cap_lib = int(lib.roce_ar_max_bytes())
            req_max = int((env.get(ENV_MAX_BYTES, str(cap_lib)) or str(cap_lib)).strip())
            max_bytes = min(cap_lib, max(4096, req_max))
            handle = lib.roce_ar_init(rank, head_ip.encode(), port, devs.encode())
            if not handle:
                say(f"dsv41: roce direct ar DISARMED on {name}: roce_ar_init failed; falling back to NCCL")
                return
            self.pynccl_comm = RoceDirectAllReduceRouter(inner, lib, handle, max_bytes, log=log)
            say(
                f"{LOG_ENGAGED} on {name}: rank={rank} head={head_ip}:{port} "
                f"rails={devs} max_bytes={max_bytes}"
            )

        wrapped_init._dsv41_roce_ar = True
        cc.CudaCommunicator.__init__ = wrapped_init
    except Exception as exc:
        say(f"dsv41: roce direct ar DISARMED: {exc!r}; falling back to NCCL")
        return "disarmed"
    return "armed"
