"""RAPT GEMM (release) -- Python wrapper for the gfx1201 GEMM kernels in librapt_gemm.so.

Supported products: AMD Radeon AI PRO R9700 and R9600D only (device_supported() returns False on anything else,
and linear() then returns False instead of running).

    w_packed = rapt_gemm.pack_weight(w)        # once per weight, w [N, K]
    y = rapt_gemm.linear(x, w_packed)          # y[M,N] = x[M,K] @ w^T, bf16 output for bf16, fp16 and fp8 e4m3 inputs
                                               # (fp32 accumulator rounded straight to bf16 inside the kernel)
    y = rapt_gemm.linear(x8, w8_packed, scale_a=sa, scale_b=sb)   # fp8: y[m,n] = (x8 @ w8^T)[m,n] * sa[m] * sb[n]
        scale_a: per-tensor (1 element) or per-row of x: [M] or [M, 1] (torch._scaled_mm layout)
        scale_b: per-tensor (1 element) or per-row of w: [N] or [1, N] (torch._scaled_mm layout)
Shape rules: N % 256 == 0, K % 256 == 0 (fp8: K % 512 == 0), any M; x contiguous [M, K] on the GPU.
"""
import ctypes
from pathlib import Path

import torch

print("[RAPT GEMM] This kernel is specially tuned for the M=N=K=8192 case; for other shapes the performance "
      "might vary.")

_LIB = ctypes.CDLL(str(Path(__file__).resolve().parent / "librapt_gemm.so"))
for _f in (_LIB.rapt_gemm_bf16, _LIB.rapt_gemm_f16):
    _f.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    _f.restype = ctypes.c_int
_LIB.rapt_gemm_fp8.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p] + \
    [ctypes.c_void_p, ctypes.c_int] * 2
_LIB.rapt_gemm_fp8.restype = ctypes.c_int
_LIB.rapt_gemm_device_supported.argtypes = [ctypes.c_int]
_LIB.rapt_gemm_device_supported.restype = ctypes.c_int
FP8 = torch.float8_e4m3fn                      # OCP E4M3, the gfx12 WMMA fp8 format
_FN = {torch.bfloat16: _LIB.rapt_gemm_bf16, torch.float16: _LIB.rapt_gemm_f16, FP8: _LIB.rapt_gemm_fp8}
BN, GSM = 256, 8
_warned = set()


def device_supported(device=None) -> bool:
    """True only on an AMD Radeon AI PRO R9700 or R9600D."""
    if not torch.cuda.is_available():
        return False
    d = torch.device("cuda") if device is None else torch.device(device)
    if d.type != "cuda":
        return False
    return bool(_LIB.rapt_gemm_device_supported(torch.cuda.current_device() if d.index is None else d.index))


def k_granularity(dtype: torch.dtype) -> int:
    return 512 if dtype == FP8 else 256


def out_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.bfloat16


def supported(M: int, N: int, K: int, dtype: torch.dtype) -> bool:
    return dtype in _FN and M >= 1 and N % BN == 0 and K % k_granularity(dtype) == 0


def pack_weight(w: torch.Tensor) -> torch.Tensor:
    """[N, K] -> the kernel's WMMA fragment order (done once per weight; fp8 is packed in 16-bit units)."""
    N, K = w.shape
    if N % BN or K % k_granularity(w.dtype):
        raise ValueError(f"pack_weight: N={N} must be a multiple of {BN}, K={K} of {k_granularity(w.dtype)}")
    u = w.contiguous().view(torch.int16) if w.dtype == FP8 else w.contiguous()
    p = u.view(N // 16, 16, u.shape[1] // 128, 8, 2, 8).permute(0, 2, 3, 4, 1, 5).contiguous()
    return p.view(w.dtype) if w.dtype == FP8 else p


def _scale(s, row_shapes, x, name):
    """(pointer, step) of a scale: step 0 = per-tensor, 1 = one value per row"""
    if s is None:
        return None, 0
    if not (isinstance(s, torch.Tensor) and s.dtype == torch.float32 and s.device == x.device and s.is_contiguous()):
        raise ValueError(f"{name} must be a contiguous float32 tensor on {x.device}")
    if s.numel() == 1:
        return s.data_ptr(), 0
    if tuple(s.shape) not in row_shapes:
        raise ValueError(f"{name} must have 1 element (per-tensor) or shape {' or '.join(map(str, row_shapes))} "
                         f"(per-row), got {tuple(s.shape)}")
    return s.data_ptr(), 1


def linear(x: torch.Tensor, w_packed: torch.Tensor, out: torch.Tensor = None, scale_a: torch.Tensor = None,
           scale_b: torch.Tensor = None):
    """x [M, K] @ w^T with w packed by pack_weight; returns [M, N] bf16, or False when the GPU is not an R9700 /
    R9600D. fp8 only: float32 scales on the GPU, applied to the fp32 accumulator before the bf16 rounding,
    y[m,n] = acc[m,n] * scale_a[m] * scale_b[n]; scale_a = 1 element or [M] / [M, 1], scale_b = 1 element or
    [N] / [1, N] (per-tensor = torch._scaled_mm tensor-wise, per-row = its row-wise mode)."""
    if not device_supported(x.device):
        if x.device not in _warned:
            _warned.add(x.device)
            name = torch.cuda.get_device_name(x.device) if x.is_cuda else str(x.device)
            print(f"[RAPT GEMM] unsupported product '{name}': only AMD Radeon AI PRO R9700 / R9600D are supported")
        return False
    M, K = x.shape
    N = w_packed.shape[0] * 16
    if not supported(M, N, K, x.dtype) or w_packed.dtype != x.dtype:
        raise ValueError(f"unsupported GEMM M={M} N={N} K={K} {x.dtype} (weights {w_packed.dtype})")
    if not (x.is_contiguous() and w_packed.is_contiguous()):
        raise ValueError("x and w_packed must be contiguous GPU tensors")
    if (scale_a is not None or scale_b is not None) and x.dtype != FP8:
        raise ValueError("scale_a / scale_b are supported for fp8 inputs only")
    sa, sa_step = _scale(scale_a, [(M,), (M, 1)], x, "scale_a")
    sb, sb_step = _scale(scale_b, [(N,), (1, N)], x, "scale_b")
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    elif not (out.dtype == torch.bfloat16 and tuple(out.shape) == (M, N) and out.is_contiguous()
              and out.device == x.device):
        raise ValueError(f"out must be a contiguous bfloat16 [{M}, {N}] tensor on {x.device}")
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device).cuda_stream
        if x.dtype == FP8:
            err = _LIB.rapt_gemm_fp8(x.data_ptr(), w_packed.data_ptr(), out.data_ptr(), M, N, K, GSM, stream,
                                     sa, sa_step, sb, sb_step)
        else:
            err = _FN[x.dtype](x.data_ptr(), w_packed.data_ptr(), out.data_ptr(), M, N, K, GSM, stream)
    if err:
        raise RuntimeError(f"rapt_gemm launch failed (hipError {err})")
    return out
