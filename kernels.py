"""STUDENT FILE: implement the Triton kernels and pipeline drivers.

You implement:
  - Six @triton.jit kernels: f1_kernel, f2_kernel, transpose_kernel,
    f4_kernel_L2, dft_kernel, bailey_scale_kernel.
  - The f1_launch and f2_launch grid-choice wrappers around them.
  - The pipeline drivers: f3_launch, f5_launch, _f6_rec, _f7_rec.
  - f6_factor: the chunk-recipe for F6/F7.

You do NOT implement (left given below):
  - The thin launch wrappers _transpose, _fft_chunk, _scale, _lookup_tw.
    These are mechanical "pick the grid and launch one kernel" helpers.
  - The tuning constants F4_L2_BLOCK_B, DFT_BLOCK_B, SCALE_BLOCK,
    TRANSPOSE_BLOCK.

The signatures below are the ones the harness calls -- your job is to fill
the bodies. When your code passes sanity_check.py, you're done.
"""

import math

import torch
import triton
import triton.language as tl


# Tunings -- GIVEN.
F4_L2_BLOCK_B = 2
DFT_BLOCK_B = 16
SCALE_BLOCK = 32
TRANSPOSE_BLOCK = 32


# =============================================================================
# Device-function helper: complex matmul
# =============================================================================
# Implement this once -- f1_kernel, f4_kernel_L2, and dft_kernel all call it.


@triton.jit
def _cdot(a_re, a_im, b_re, b_im):
    """Complex matmul Y = A @ B as four real tl.dot calls.

    Returns (y_re, y_im) in fp32 (out_dtype=tl.float32). Caller is responsible
    for any fp16 down-cast on store. Works at any matmul shape tl.dot accepts.

    Used by f1_kernel, f4_kernel_L2, and dft_kernel. Don't reimplement the
    four-tl.dot expansion at each call site -- implement once here, call
    everywhere.

    """
    y_re = (tl.dot(a_re, b_re, out_dtype=tl.float32)
            - tl.dot(a_im, b_im, out_dtype=tl.float32))
    y_im = (tl.dot(a_re, b_im, out_dtype=tl.float32)
            + tl.dot(a_im, b_re, out_dtype=tl.float32))
    return y_re, y_im


# =============================================================================
# Chunk factorization for F6 / F7
# =============================================================================

def f6_factor(N: int) -> list[int]:
    """Factor N = 2^k into FFT chunks.

    Recipe: prefer 256-length chunks (radix-256, handled by f4_kernel_L2), then
    16-length (handled by dft_kernel via the padded radix-16 path), then a
    small leftover in {2, 4, 8} for the remaining bits. chunks[0] is the
    innermost (fastest) input axis. Examples:
        256 -> [256]                4096 -> [256, 16]
        65536 -> [256, 256]         1048576 -> [256, 256, 16]
        64 -> [16, 4]               2 -> [2]
    """
    assert N >= 2 and (N & (N - 1)) == 0, f"N must be a power of 2 >= 2; got {N}"
    k = N.bit_length() - 1              # N = 2^k
    n256, rest = divmod(k, 8)           # each 256-chunk eats 8 bits
    n16, small_bits = divmod(rest, 4)   # each 16-chunk eats 4 bits
    chunks = [256] * n256 + [16] * n16
    if small_bits:
        chunks.append(1 << small_bits)  # leftover 2, 4 or 8
    return chunks


f7_factor = f6_factor   # F7 reuses F6's chunk recipe


# =============================================================================
# F1: DFT as one dense complex matmul (four tl.dot)
# =============================================================================

@triton.jit
def f1_kernel(
    x_re_ptr, x_im_ptr,    # (B, N) fp16
    W_re_ptr, W_im_ptr,    # (N, N) fp16; W[n, k]
    y_re_ptr, y_im_ptr,    # (B, N) fp32
    B,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Y = X @ W^T as four (BLOCK_M, BLOCK_K) x (BLOCK_K, BLOCK_N) tl.dot calls.

    Y[b, n] = sum_k X[b, k] * W[n, k]. Load W in transposed access
    (W_T[k, n] = W[n, k]) so tl.dot reads it the way it wants.

    Use `_cdot(x_re, x_im, W_T_re, W_T_im)` for the per-block complex matmul;
    accumulate its fp32 output into `acc_re` / `acc_im`.

    Dtype contract (same as F4): loads are fp16, `tl.dot` runs with
    `out_dtype=tl.float32` (handled by `_cdot`), accumulator is fp32, store
    is fp32. Allocations in `f1_alloc` already match this -- x_re/x_im are
    fp16, y_re/y_im are fp32.

    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_b = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)     # batch rows of this tile
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)     # output bins of this tile
    mask_b = offs_b < B
    mask_n = offs_n < N

    acc_re = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_im = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, N, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < N
        # X tile: (BLOCK_M, BLOCK_K), x[b, k]
        x_off = offs_b[:, None] * N + offs_k[None, :]
        x_mask = mask_b[:, None] & mask_k[None, :]
        x_re = tl.load(x_re_ptr + x_off, mask=x_mask, other=0.0)
        x_im = tl.load(x_im_ptr + x_off, mask=x_mask, other=0.0)
        # W^T tile: (BLOCK_K, BLOCK_N), W_T[k, n] = W[n, k]
        w_off = offs_n[None, :] * N + offs_k[:, None]
        w_mask = mask_k[:, None] & mask_n[None, :]
        w_re = tl.load(W_re_ptr + w_off, mask=w_mask, other=0.0)
        w_im = tl.load(W_im_ptr + w_off, mask=w_mask, other=0.0)
        d_re, d_im = _cdot(x_re, x_im, w_re, w_im)
        acc_re += d_re
        acc_im += d_im

    y_off = offs_b[:, None] * N + offs_n[None, :]
    y_mask = mask_b[:, None] & mask_n[None, :]
    tl.store(y_re_ptr + y_off, acc_re, mask=y_mask)
    tl.store(y_im_ptr + y_off, acc_im, mask=y_mask)


def f1_launch(x_re, x_im, W_re, W_im, y_re, y_im):
    """Grid: (cdiv(B, BLOCK_M), cdiv(N, BLOCK_N)). One program tiles a
    (BLOCK_M, BLOCK_N) output square. tl.dot needs all three dims >=16, so B
    should be >= 16.

    """
    B, N = x_re.shape
    # 64-wide output tiles are fastest once the problem is big enough to fill
    # them (measured); small problems keep 32 so the tile is not mostly masked.
    BLOCK_M = 64 if B >= 64 else 32
    BLOCK_N = 64 if N >= 64 else 32
    BLOCK_K = 32
    grid = (triton.cdiv(B, BLOCK_M), triton.cdiv(N, BLOCK_N))
    f1_kernel[grid](
        x_re, x_im, W_re, W_im, y_re, y_im, B,
        N=N, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N,
    )


# =============================================================================
# F2: radix-2 Cooley-Tukey, single program per signal
# =============================================================================
# F3 reuses this kernel! For F2, only BAILEY_EPILOGUE=False, STRIDED_STORE=False need to be implemented.
#
# Call-site cheatsheet:
#   F2 vanilla:  pid -> one signal in (B, N). Grid: (B,).
#                BAILEY_EPILOGUE=False, STRIDED_STORE=False.
#                OUTER_DIM and N_TOTAL unused (pass 1 / 0).
#                bt_*_ptr: pass tw_*_ptr again (sentinel; never read).
#   F2-A (F3):   pid -> (b, n1). Grid: (B*N1,). FFT length N=N2.
#                BAILEY_EPILOGUE=True, STRIDED_STORE=False.
#                OUTER_DIM=N1 (n1 = pid % N1).
#                bt_*_ptr: real Bailey twiddles shape (N1, N2).
#   F2-B (F3):   pid -> (b, k2). Grid: (B*N2,). FFT length N=N1.
#                BAILEY_EPILOGUE=False, STRIDED_STORE=True.
#                OUTER_DIM=N2, N_TOTAL=N1*N2.
#                bt_*_ptr: sentinel.

@triton.jit
def f2_kernel(
    x_re_ptr, x_im_ptr,        # (B, N) fp32 input
    y_re_ptr, y_im_ptr,        # (B, N) fp32 output (layout depends on STRIDED_STORE)
    tw_re_ptr, tw_im_ptr,      # (N/2,) fp32 radix-2 twiddles
    perm_ptr,                   # (N,) int32 bit-reversal index
    bt_re_ptr, bt_im_ptr,       # (OUTER_DIM, N) fp32 Bailey twiddles (BAILEY_EPILOGUE only)
    OUTER_DIM, N_TOTAL,
    N: tl.constexpr,
    LOG2_N: tl.constexpr,
    BAILEY_EPILOGUE: tl.constexpr,
    STRIDED_STORE: tl.constexpr,
):
    """Radix-2 Cooley-Tukey FFT in registers, with optional Bailey epilogue and
    strided store. log2(N) butterfly stages via tl.gather for partner shuffle.

    """
    pid = tl.program_id(0)
    j = tl.arange(0, N)

    # Bit-reversed load: v[j] = x[pid, rev[j]].
    perm = tl.load(perm_ptr + j)
    base = pid * N
    v_re = tl.load(x_re_ptr + base + perm)
    v_im = tl.load(x_im_ptr + base + perm)

    # log2(N) butterfly stages, all in registers.
    for s in tl.static_range(LOG2_N):
        half = 1 << s
        partner = j ^ half
        upper = (j & half) != 0                 # j is the "minus" end of its pair
        tw_idx = (j & (half - 1)) * (N >> (s + 1))
        w_re = tl.load(tw_re_ptr + tw_idx)
        w_im = tl.load(tw_im_ptr + tw_idx)
        p_re = tl.gather(v_re, partner, 0)
        p_im = tl.gather(v_im, partner, 0)
        # a = lower element of the pair, b = upper element of the pair.
        a_re = tl.where(upper, p_re, v_re)
        a_im = tl.where(upper, p_im, v_im)
        b_re = tl.where(upper, v_re, p_re)
        b_im = tl.where(upper, v_im, p_im)
        t_re = w_re * b_re - w_im * b_im        # t = w * b
        t_im = w_re * b_im + w_im * b_re
        v_re = tl.where(upper, a_re - t_re, a_re + t_re)
        v_im = tl.where(upper, a_im - t_im, a_im + t_im)

    if BAILEY_EPILOGUE:
        # pid = (b, n1); multiply output bin k2 = j by w_Ntot^{n1 * k2}.
        n1 = pid % OUTER_DIM
        c_re = tl.load(bt_re_ptr + n1 * N + j)
        c_im = tl.load(bt_im_ptr + n1 * N + j)
        o_re = v_re * c_re - v_im * c_im
        o_im = v_re * c_im + v_im * c_re
        v_re = o_re
        v_im = o_im

    if STRIDED_STORE:
        # pid = (b, k2); FFT bin j = k1. Write X[b, k1, k2] directly (absorbs T3).
        b = pid // OUTER_DIM
        k2 = pid % OUTER_DIM
        out = b * N_TOTAL + j * OUTER_DIM + k2
        tl.store(y_re_ptr + out, v_re)
        tl.store(y_im_ptr + out, v_im)
    else:
        tl.store(y_re_ptr + base + j, v_re)
        tl.store(y_im_ptr + base + j, v_im)


def f2_launch(x_re, x_im, y_re, y_im, tw_re, tw_im, perm):
    """Grid: (B,). One program per length-N signal. Vanilla mode.

    """
    B, N = x_re.shape
    f2_kernel[(B,)](
        x_re, x_im, y_re, y_im, tw_re, tw_im, perm,
        tw_re, tw_im,              # Bailey-twiddle sentinels (never read)
        1, 0,                      # OUTER_DIM, N_TOTAL unused
        N=N, LOG2_N=N.bit_length() - 1,
        BAILEY_EPILOGUE=False, STRIDED_STORE=False,
    )


# =============================================================================
# transpose_kernel: (B, R, C) -> (B, C, R), paired re/im
# =============================================================================

@triton.jit
def transpose_kernel(
    x_re_ptr, x_im_ptr,     # (B*R*C,) fp16 or fp32 input
    y_re_ptr, y_im_ptr,     # (B*R*C,) fp16 or fp32 output
    R, C,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Logical (B, R, C) -> (B, C, R) transpose. Grid: (cdiv(R, BLOCK_R),
    cdiv(C, BLOCK_C), B). Each program copies a (BLOCK_R, BLOCK_C) tile.

    """
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    base = tl.program_id(2) * R * C
    mask = (r[:, None] < R) & (c[None, :] < C)
    src = base + r[:, None] * C + c[None, :]     # x[b, r, c]
    dst = base + c[None, :] * R + r[:, None]     # y[b, c, r]
    tl.store(y_re_ptr + dst, tl.load(x_re_ptr + src, mask=mask), mask=mask)
    tl.store(y_im_ptr + dst, tl.load(x_im_ptr + src, mask=mask), mask=mask)


# =============================================================================
# F4: tcFFT radix-16 single-program FFT (N = 256, L = 2)
# =============================================================================
# See the kernel docstring for the tl.permute tuple-literal gotcha.

@triton.jit
def f4_kernel_L2(
    x_re_ptr, x_im_ptr,    # (B, 256) fp16
    y_re_ptr, y_im_ptr,    # (B, 256) or (B//M, 256, M) fp16
    F_re_ptr, F_im_ptr,    # (16, 16) fp16 -- F_16 DFT matrix
    tw_re_ptr, tw_im_ptr,  # (L=2, 16, 16) fp16 stacked stage twiddles
    B, M,
    BLOCK_B: tl.constexpr,
    STAGE_STOP: tl.constexpr,
    STORE_T: tl.constexpr,
):
    """tcFFT length-256 FFT as two stages of (permute + per-stage twiddle +
    length-16 DFT via four tl.dot). fp16 storage, fp32 matmul accumulators.

    `STAGE_STOP` and `M` are both degenerate in vanilla F4 (`STAGE_STOP=L=2`,
    `M=1`). They exist so the same kernel handles two extra uses:
      - `STAGE_STOP=1`: stop after the s=0 stage, for the sanity_check.py
        stage-1 isolation test (no twiddles, no second matmul).
      - `M>1` with `STORE_T=True`: F7's fused FFT-m_0+T3, writing the
        transposed (rows_outer, 256, M) layout the next level expects.

    STORE_T=False (M=1): natural (B, 256) row-major output.
    STORE_T=True  (M>1): transposed (B//M, 256, M) output for F7 fusion.

    Each stage's four-`tl.dot` is one `_cdot` call; cast its fp32 output to
    fp16 before the next stage.

    Dtype contract:
        Loads:           fp16
        Reshape/permute: fp16 (free)
        tl.dot inputs:   fp16, out_dtype=tl.float32  (use _cdot)
        Twiddle mul:     fp32 * fp16 -> fp32
        Inter-stage:     .to(tl.float16) before next iter's reshape
        Store:           fp16
    Forgetting the inter-stage cast doubles register pressure and passes the
    L=2 tolerance, but fails as soon as F6 stacks more stages.

    Triton 3.6 gotcha -- tl.permute requires LITERAL tuples:
        tl.permute(x, (1, 0, 2))                  # works
        perm = (1, 0, 2); tl.permute(x, perm)     # fails
    Inline each stage's permute tuple at the call site; don't store the
    schedule in a loop variable.

    """
    pid = tl.program_id(0)
    offs_b = pid * BLOCK_B + tl.arange(0, BLOCK_B)       # signals in this program
    offs_n = tl.arange(0, 256)
    mask = (offs_b[:, None] < B) & (offs_n[None, :] < 256)
    x_off = offs_b[:, None] * 256 + offs_n[None, :]
    x_re = tl.load(x_re_ptr + x_off, mask=mask, other=0.0)   # (BLOCK_B, 256) fp16
    x_im = tl.load(x_im_ptr + x_off, mask=mask, other=0.0)

    i16 = tl.arange(0, 16)
    f_off = i16[:, None] * 16 + i16[None, :]
    F_re = tl.load(F_re_ptr + f_off)                     # (16, 16) fp16
    F_im = tl.load(F_im_ptr + f_off)

    # ---- stage 0: tile (b, d0, d1) -> (d0, b, d1); DFT d0 -> e1; no twiddle ----
    t_re = tl.reshape(tl.permute(tl.reshape(x_re, (BLOCK_B, 16, 16)), (1, 0, 2)),
                      (16, BLOCK_B * 16))
    t_im = tl.reshape(tl.permute(tl.reshape(x_im, (BLOCK_B, 16, 16)), (1, 0, 2)),
                      (16, BLOCK_B * 16))
    a_re, a_im = _cdot(F_re, F_im, t_re, t_im)           # fp32, layout (e1, b, d1)
    t_re = a_re.to(tl.float16)
    t_im = a_im.to(tl.float16)

    if STAGE_STOP > 1:
        # ---- stage 1: (e1, b, d1) -> (d1, b, e1); twiddle; DFT d1 -> e0 ----
        t_re = tl.permute(tl.reshape(t_re, (16, BLOCK_B, 16)), (2, 1, 0))
        t_im = tl.permute(tl.reshape(t_im, (16, BLOCK_B, 16)), (2, 1, 0))
        tw_off = 256 + i16[:, None, None] * 16 + i16[None, None, :]   # tw[1, m=d1, c=e1]
        w_re = tl.load(tw_re_ptr + tw_off).to(tl.float32)             # (16, 1, 16)
        w_im = tl.load(tw_im_ptr + tw_off).to(tl.float32)
        m_re = t_re * w_re - t_im * w_im                              # fp32
        m_im = t_re * w_im + t_im * w_re
        t_re = tl.reshape(m_re.to(tl.float16), (16, BLOCK_B * 16))
        t_im = tl.reshape(m_im.to(tl.float16), (16, BLOCK_B * 16))
        a_re, a_im = _cdot(F_re, F_im, t_re, t_im)       # fp32, layout (e0, b, e1)
        t_re = a_re.to(tl.float16)
        t_im = a_im.to(tl.float16)

    # ---- final permute: (hi, b, lo) -> (b, hi, lo) = natural (BLOCK_B, 256) ----
    y_re = tl.reshape(tl.permute(tl.reshape(t_re, (16, BLOCK_B, 16)), (1, 0, 2)),
                      (BLOCK_B, 256))
    y_im = tl.reshape(tl.permute(tl.reshape(t_im, (16, BLOCK_B, 16)), (1, 0, 2)),
                      (BLOCK_B, 256))

    if STORE_T:
        # signal row = (r_outer, kM); write y[r_outer, k, kM]  (fused T3)
        y_off = ((offs_b // M)[:, None] * (256 * M)
                 + offs_n[None, :] * M + (offs_b % M)[:, None])
    else:
        y_off = x_off
    tl.store(y_re_ptr + y_off, y_re, mask=mask)
    tl.store(y_im_ptr + y_off, y_im, mask=mask)


# =============================================================================
# dft_kernel: padded length-R DFT for the small chunks (R in {2, 4, 8, 16})
# =============================================================================

@triton.jit
def dft_kernel(
    x_re_ptr, x_im_ptr,     # (rows, R) fp16
    y_re_ptr, y_im_ptr,     # (rows, R) or (rows//M, R, M) fp16
    M_re_ptr, M_im_ptr,     # (16, 16) fp16 padded-R DFT matrix
    rows, M,
    R: tl.constexpr,
    BLOCK_B: tl.constexpr,
    STORE_T: tl.constexpr,
):
    """Padded length-R DFT via a (16, 16) tl.dot. STORE_T toggles natural
    vs transposed output (same pattern as f4_kernel_L2).

    One `_cdot(x_re, x_im, MT_re, MT_im)` call replaces the four `tl.dot`
    expansions; cast its fp32 result to fp16 on store.

    """
    pid = tl.program_id(0)
    offs_b = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    i16 = tl.arange(0, 16)
    mask = (offs_b[:, None] < rows) & (i16[None, :] < R)
    x_off = offs_b[:, None] * R + i16[None, :]
    x_re = tl.load(x_re_ptr + x_off, mask=mask, other=0.0)   # (BLOCK_B, 16), zero-padded past R
    x_im = tl.load(x_im_ptr + x_off, mask=mask, other=0.0)

    # MT[k, n] = M[n, k] so that y[b, n] = sum_k x[b, k] * M[n, k].
    mt_off = i16[None, :] * 16 + i16[:, None]
    MT_re = tl.load(M_re_ptr + mt_off)
    MT_im = tl.load(M_im_ptr + mt_off)

    a_re, a_im = _cdot(x_re, x_im, MT_re, MT_im)

    if STORE_T:
        y_off = ((offs_b // M)[:, None] * (R * M)
                 + i16[None, :] * M + (offs_b % M)[:, None])
    else:
        y_off = x_off
    tl.store(y_re_ptr + y_off, a_re.to(tl.float16), mask=mask)
    tl.store(y_im_ptr + y_off, a_im.to(tl.float16), mask=mask)


# =============================================================================
# bailey_scale_kernel: elementwise w_N^{n1 kM} multiply with optional fused T2
# =============================================================================

@triton.jit
def bailey_scale_kernel(
    x_re_ptr, x_im_ptr,     # (rows*m0*M,) fp16 input (logical (rows, m0, M))
    y_re_ptr, y_im_ptr,     # (rows*m0*M,) fp16 output ((rows, m0, M) or (rows, M, m0))
    tw_re_ptr, tw_im_ptr,   # (m0, M) fp16
    m0, M,
    BLOCK_M0: tl.constexpr,
    BLOCK_M: tl.constexpr,
    STORE_T: tl.constexpr,
):
    """Elementwise complex multiply by bt[n1, kM] over the (rows, m0, M) view.
    fp32 arithmetic, fp16 result. STORE_T=True fuses with a transpose to
    produce (rows, M, m0).

    Grid: (cdiv(m0, BLOCK_M0), cdiv(M, BLOCK_M), rows).

    """
    n1 = tl.program_id(0) * BLOCK_M0 + tl.arange(0, BLOCK_M0)
    kM = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    base = tl.program_id(2) * m0 * M
    mask = (n1[:, None] < m0) & (kM[None, :] < M)
    tile = n1[:, None] * M + kM[None, :]

    x_re = tl.load(x_re_ptr + base + tile, mask=mask, other=0.0).to(tl.float32)
    x_im = tl.load(x_im_ptr + base + tile, mask=mask, other=0.0).to(tl.float32)
    w_re = tl.load(tw_re_ptr + tile, mask=mask, other=0.0).to(tl.float32)
    w_im = tl.load(tw_im_ptr + tile, mask=mask, other=0.0).to(tl.float32)

    y_re = x_re * w_re - x_im * w_im
    y_im = x_re * w_im + x_im * w_re

    if STORE_T:
        dst = base + kM[None, :] * m0 + n1[:, None]      # y[row, kM, n1]  (fused T2)
    else:
        dst = base + tile
    tl.store(y_re_ptr + dst, y_re.to(tl.float16), mask=mask)
    tl.store(y_im_ptr + dst, y_im.to(tl.float16), mask=mask)


# =============================================================================
# Thin launch wrappers -- GIVEN, do not edit
# =============================================================================

def _transpose(in_re, in_im, out_re, out_im, B, R, C):
    """Logical (B, R, C) -> (B, C, R) transpose, paired re/im."""
    grid = (triton.cdiv(R, TRANSPOSE_BLOCK), triton.cdiv(C, TRANSPOSE_BLOCK), B)
    transpose_kernel[grid](
        in_re, in_im, out_re, out_im, R, C,
        BLOCK_R=TRANSPOSE_BLOCK, BLOCK_C=TRANSPOSE_BLOCK,
    )


def _fft_chunk(in_re, in_im, out_re, out_im, rows, m, plan, M=1, store_t=False):
    """Length-m FFT over `rows` contiguous (rows, m) signals.

    M / store_t control the output layout:
      store_t=False, M=1: natural (rows, m) row-major (F6 leaf path)
      store_t=True,  M>1: transposed (rows//M, m, M) (F7 fused FFT-m0+T3)
    """
    if m == 256:
        f4_plan = plan['f4_plan']
        f4_kernel_L2[(triton.cdiv(rows, F4_L2_BLOCK_B),)](
            in_re.view(rows, 256), in_im.view(rows, 256),
            out_re.view(rows, 256), out_im.view(rows, 256),
            f4_plan['F_re'], f4_plan['F_im'],
            f4_plan['tw_re'], f4_plan['tw_im'],
            rows, M,
            BLOCK_B=F4_L2_BLOCK_B, STAGE_STOP=f4_plan['L'], STORE_T=store_t,
            num_warps=4, num_stages=1,
        )
    else:
        M_re, M_im = plan['dft_mats'][m]
        dft_kernel[(triton.cdiv(rows, DFT_BLOCK_B),)](
            in_re.view(rows, m), in_im.view(rows, m),
            out_re.view(rows, m), out_im.view(rows, m),
            M_re, M_im, rows, M,
            R=m, BLOCK_B=DFT_BLOCK_B, STORE_T=store_t,
        )


def _scale(in_re, in_im, out_re, out_im, rows, m0, M, twr, twi, store_t=False):
    """Bailey scale over logical (rows, m0, M)."""
    grid = (triton.cdiv(m0, SCALE_BLOCK), triton.cdiv(M, SCALE_BLOCK), rows)
    bailey_scale_kernel[grid](
        in_re, in_im, out_re, out_im, twr, twi,
        m0, M, BLOCK_M0=SCALE_BLOCK, BLOCK_M=SCALE_BLOCK, STORE_T=store_t,
    )


def _lookup_tw(plan, m0, M, N_i):
    """Find the precomputed Bailey twiddle table for (m0, M, N_i) in plan['tw']."""
    for (a, b, n, tr, ti) in plan['tw']:
        if a == m0 and b == M and n == N_i:
            return tr, ti
    raise KeyError(f"no twiddle table for (m0={m0}, M={M}, N={N_i})")


# =============================================================================
# F3 pipeline: 4-step Bailey six-step (T1 -> F2-A -> T2 -> F2-B)
# =============================================================================

def f3_launch(in_re, in_im, out_re, out_im, mid_re, mid_im, plan, B):
    """Run the 4-step F3 pipeline. Buffer ping-pong: in -> mid -> out -> mid
    -> out. The Bailey twiddle fuses into F2-A (BAILEY_EPILOGUE=True), and
    the would-be T3 is absorbed by F2-B (STRIDED_STORE=True).

    Steps:
      1. T1 (transpose): x[b, n2, n1] -> A[b, n1, n2]
      2. F2-A:           length-N2 FFT over (B*N1) signals with Bailey epilogue
      3. T2 (transpose): Z[b, n1, k2] -> Z'[b, k2, n1]
      4. F2-B:           length-N1 FFT over (B*N2) signals with strided store

    """
    N1, N2, N = plan['N1'], plan['N2'], plan['N']

    # 1. T1: (B, N2, N1) -> (B, N1, N2)                       in -> mid
    _transpose(in_re, in_im, mid_re, mid_im, B, N2, N1)

    # 2. F2-A: length-N2 FFT per (b, n1) row + Bailey multiply   mid -> out
    f2_kernel[(B * N1,)](
        mid_re, mid_im, out_re, out_im,
        plan['tw_re_n2'], plan['tw_im_n2'], plan['perm_n2'],
        plan['bt_re'], plan['bt_im'],
        N1, N,
        N=N2, LOG2_N=plan['LOG2_N2'],
        BAILEY_EPILOGUE=True, STRIDED_STORE=False,
    )

    # 3. T2: (B, N1, N2) -> (B, N2, N1)                       out -> mid
    _transpose(out_re, out_im, mid_re, mid_im, B, N1, N2)

    # 4. F2-B: length-N1 FFT per (b, k2) row, stored as (B, N1, N2)   mid -> out
    f2_kernel[(B * N2,)](
        mid_re, mid_im, out_re, out_im,
        plan['tw_re_n1'], plan['tw_im_n1'], plan['perm_n1'],
        plan['tw_re_n1'], plan['tw_im_n1'],    # sentinels (never read)
        N2, N,
        N=N1, LOG2_N=plan['LOG2_N1'],
        BAILEY_EPILOGUE=False, STRIDED_STORE=True,
    )


# =============================================================================
# F5 pipeline: 6-step Bailey at N1=N2=256 with F4 as inner FFT
# =============================================================================

def f5_launch(in_re, in_im, b0_re, b0_im, b1_re, b1_im, b2_re, b2_im, plan, B):
    """Run the 6-step F5 pipeline at N = 65536 = 256 * 256.

    Buffer ping-pong: in -> b0 -> b1 -> b0 -> b1 -> b2 -> b0 (final).
    The Bailey twiddle is NOT fused into F4 (F4 stays unmodified), so this is
    6 launches; F7 generalizes the fusion idea recursively.

    Steps:
      1. T1:    x[b, n2, n1] -> A[b, n1, n2]
      2. FFT-A: length-256 FFT along last axis -> Y[b, n1, k2]
      3. Scale: Z[b, n1, k2] = Y[b, n1, k2] * bt[n1, k2]
      4. T2:    Z[b, n1, k2] -> Z'[b, k2, n1]
      5. FFT-B: length-256 FFT along last axis -> V[b, k2, k1]
      6. T3:    V[b, k2, k1] -> X[b, k1, k2]   (final in b0)

    """
    N1, N2 = plan['N1'], plan['N2']
    _transpose(in_re, in_im, b0_re, b0_im, B, N2, N1)                 # 1. T1
    _fft_chunk(b0_re, b0_im, b1_re, b1_im, B * N1, N2, plan)          # 2. FFT-A
    _scale(b1_re, b1_im, b0_re, b0_im, B, N1, N2,
           plan['bt_re'], plan['bt_im'])                              # 3. Scale
    _transpose(b0_re, b0_im, b1_re, b1_im, B, N1, N2)                 # 4. T2
    _fft_chunk(b1_re, b1_im, b2_re, b2_im, B * N2, N1, plan)          # 5. FFT-B
    _transpose(b2_re, b2_im, b0_re, b0_im, B, N2, N1)                 # 6. T3


# =============================================================================
# F6 / F7 recursion
# =============================================================================
# Per level i with chunks = [m_0, m_1, ..., m_{p-1}], M = prod(chunks[1:]):
#   T1 :       (rows, M, m_0) -> (rows, m_0, M)
#   recurse:   length-M FFT over (rows*m_0, M)
#   Scale :    y *= w_{N_i}^{n_1 k_M}            (n_1 = the m_0 digit)
#   T2 :       (rows, m_0, M) -> (rows, M, m_0)
#   FFT-m_0 :  length-m_0 FFT over (rows*M, m_0)
#   T3 :       (rows, M, m_0) -> (rows, m_0, M)   [F6 only; F7 fuses]

def _f6_rec(cur_re, cur_im, rows, chunks, plan, cyc):
    """Recursive 2-factor Bailey split. Leaf (len(chunks)==1) is one
    _fft_chunk call; non-leaf is the 6-step pipeline above.

    Returns the (re, im) cycler-managed buffers holding the (rows, prod(chunks))
    FFT result.

    """
    m0 = chunks[0]
    if len(chunks) == 1:
        out_re, out_im = cyc.next()
        _fft_chunk(cur_re, cur_im, out_re, out_im, rows, m0, plan)
        return out_re, out_im

    M = math.prod(chunks[1:])
    twr, twi = _lookup_tw(plan, m0, M, m0 * M)

    t_re, t_im = cyc.next()                                   # T1
    _transpose(cur_re, cur_im, t_re, t_im, rows, M, m0)
    r_re, r_im = _f6_rec(t_re, t_im, rows * m0, chunks[1:], plan, cyc)   # length-M FFTs
    s_re, s_im = cyc.next()                                   # Scale
    _scale(r_re, r_im, s_re, s_im, rows, m0, M, twr, twi)
    t_re, t_im = cyc.next()                                   # T2
    _transpose(s_re, s_im, t_re, t_im, rows, m0, M)
    f_re, f_im = cyc.next()                                   # FFT-m0
    _fft_chunk(t_re, t_im, f_re, f_im, rows * M, m0, plan)
    o_re, o_im = cyc.next()                                   # T3
    _transpose(f_re, f_im, o_re, o_im, rows, M, m0)
    return o_re, o_im


def _f7_rec(cur_re, cur_im, rows, chunks, plan, cyc):
    """Same recursion as _f6_rec but with Scale+T2 fused (store_t=True on
    bailey_scale_kernel) and FFT-m_0+T3 fused (store_t=True, M=M on the inner
    FFT kernel). Output should be bitwise-equal to _f6_rec.

    """
    m0 = chunks[0]
    if len(chunks) == 1:
        out_re, out_im = cyc.next()
        _fft_chunk(cur_re, cur_im, out_re, out_im, rows, m0, plan)
        return out_re, out_im

    M = math.prod(chunks[1:])
    twr, twi = _lookup_tw(plan, m0, M, m0 * M)

    t_re, t_im = cyc.next()                                   # T1
    _transpose(cur_re, cur_im, t_re, t_im, rows, M, m0)
    r_re, r_im = _f7_rec(t_re, t_im, rows * m0, chunks[1:], plan, cyc)   # length-M FFTs
    s_re, s_im = cyc.next()                                   # Scale + T2 (fused)
    _scale(r_re, r_im, s_re, s_im, rows, m0, M, twr, twi, store_t=True)
    o_re, o_im = cyc.next()                                   # FFT-m0 + T3 (fused)
    _fft_chunk(s_re, s_im, o_re, o_im, rows * M, m0, plan, M=M, store_t=True)
    return o_re, o_im
