"""STUDENT FILE: implement the canonical twiddle helpers.

Three patterns (so seven inconsistently-named lecture helpers collapse to ~3):
  1. radix-2 length-N/2 twiddles   make_radix2_twiddles
  2. per-stage radix-16 twiddles   make_radix16_twiddles
  3. Bailey cross-term twiddles    make_bailey_cross_twiddles

Plus two scaffolding tables (full DFT, padded-R DFT) and the bit-reversal
permutation. Use the forward-FFT sign convention exp(-2*pi*i * ...) and
return (re, im) tuples of separate real-valued tensors everywhere.

When you implement each function, the signature should match the docstring
exactly -- the harness expects (re, im) tuples with specific shapes/dtypes,
and sanity_check.py will FAIL if you return something else.
"""

import math

import torch


def _cis(angle_num: torch.Tensor, denom: int, dtype, device):
    """(cos, sin) of -2*pi * angle_num / denom, computed in fp64 on the host.

    angle_num is an integer tensor; it is reduced mod denom first so the
    angle stays in one period (keeps fp64 trig exact for huge n1*kM products).
    """
    theta = (-2.0 * math.pi / denom) * (angle_num % denom).to(torch.float64)
    return (torch.cos(theta).to(dtype=dtype, device=device),
            torch.sin(theta).to(dtype=dtype, device=device))


# =============================================================================
# Pattern 1: radix-2 length-N/2 twiddles  (F2, F3)
# =============================================================================

def make_radix2_twiddles(
    N: int,
    dtype: torch.dtype = torch.float32,
    device: str = 'cuda',
) -> tuple[torch.Tensor, torch.Tensor]:
    """w_N^k for k in [0, N/2). Returns (tw_re, tw_im), each shape (N//2,).

    Used by the radix-2 butterfly: stage s reads twiddle at index
    (k & (2**s - 1)) * (N >> (s+1)), so the table only needs the lower half
    of one full period."""
    k = torch.arange(N // 2, dtype=torch.int64)
    return _cis(k, N, dtype, device)


# =============================================================================
# Pattern 2: per-stage radix-16 twiddles  (F4; reused by F5/F6/F7 via F4)
# =============================================================================
# The index bookkeeping for this helper is given -- the per-stage permute
# schedule means the column-axis labels at stage s are a mix of already-
# transformed output digits and not-yet-transformed input digits, in an
# order set by the cumulative permutation history. 

def _column_axis_labeling(L: int) -> list[tuple]:
    """Track axis labels through the per-stage permute schedule.

    Convention: input n decomposes as n = sum_i d_i * 16^(L-1-i) with d_0 the
    high digit; output k similarly with e_i. Initial tile has axis i labeled
    ('d', i). At each stage s the kernel applies perm = (s,) + (others in
    original order), bringing axis s to position 0; the four-tl.dot then
    transforms position 0 from ('d', s) to ('e', L-1-s).

    Returns a list of length L; entry s is the tuple of L-1 labels at axis
    positions 1..L-1 of the (16,)*L tile *after* the stage-s permute.
    """
    A = [('d', i) for i in range(L)]
    out = []
    for s in range(L):
        P = [A[s]] + [A[i] for i in range(L) if i != s]
        out.append(tuple(P[1:]))
        A = [('e', L - 1 - s)] + P[1:]
    return out


def make_radix16_twiddles(
    N: int,
    device: str = 'cuda',
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-stage radix-16 Cooley-Tukey twiddles, stacked. Returns
    (tw_re, tw_im), each shape (L, 16, N//16) fp16. L = log_16(N).

    Stage-0 slice is ones (kernel skips the multiply on s == 0). Stage s > 0
    is built from the labeling above via:
        tw[m, c] = exp(-2*pi*i * m * t / 16^(s+1))
        t = sum_{j=0}^{s-1} e_{L-1-j}_value(c) * 16^j
    where e_{L-1-j}_value(c) reads the base-16 digit of c at the position
    given by _column_axis_labeling(L)[s].
    """
    L = round(math.log(N, 16))
    assert 16 ** L == N, f"N must be a power of 16; got {N}"
    cols = N // 16
    labeling = _column_axis_labeling(L)
    m = torch.arange(16, dtype=torch.int64)[:, None]          # (16, 1)
    c = torch.arange(cols, dtype=torch.int64)                 # (cols,)
    tw_re = torch.empty((L, 16, cols), dtype=torch.float16, device=device)
    tw_im = torch.empty((L, 16, cols), dtype=torch.float16, device=device)
    for s in range(L):
        # c flattens axis positions 1..L-1 row-major, so the label at tuple
        # index p owns the base-16 digit of c with weight 16^(L-2-p).
        t = torch.zeros(cols, dtype=torch.int64)
        for p, (kind, idx) in enumerate(labeling[s]):
            if kind != 'e':
                continue                    # not-yet-transformed input digit
            j = L - 1 - idx                 # label is e_{L-1-j}
            digit = (c // 16 ** (L - 2 - p)) % 16
            t += digit * 16 ** j
        re, im = _cis(m * t[None, :], 16 ** (s + 1), torch.float16, device)
        tw_re[s], tw_im[s] = re, im
    return tw_re, tw_im


# =============================================================================
# Pattern 3: Bailey cross-term twiddles  (F3, F5, F6, F7)
# =============================================================================

def make_bailey_cross_twiddles(
    m0: int,
    M: int,
    N: int,
    dtype: torch.dtype = torch.float16,
    device: str = 'cuda',
) -> tuple[torch.Tensor, torch.Tensor]:
    """w_N^{n1 * kM} for n1 in [0, m0), kM in [0, M). Returns (re, im), each
    shape (m0, M).

    F3 calls this with dtype=torch.float32 (the radix-2 tier is fp32);
    F5/F6/F7 call it with dtype=torch.float16 (the tcFFT tier is fp16). The
    Bailey identity holds for any N >= m0 * M; in practice N == m0 * M.
    """
    n1 = torch.arange(m0, dtype=torch.int64)[:, None]
    kM = torch.arange(M, dtype=torch.int64)[None, :]
    return _cis(n1 * kM, N, dtype, device)


# =============================================================================
# Scaffolding tables
# =============================================================================

def make_dft_matrix(
    N: int,
    dtype: torch.dtype = torch.float16,
    device: str = 'cuda',
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full (N, N) DFT matrix. Returns (W_re, W_im).

    W[j, k] = exp(-2*pi*i * j * k / N). Used by F1 (DFT-as-complex-matmul).
    """
    j = torch.arange(N, dtype=torch.int64)
    return _cis(j[:, None] * j[None, :], N, dtype, device)


def make_dft_R_padded(
    R: int,
    device: str = 'cuda',
) -> tuple[torch.Tensor, torch.Tensor]:
    """Length-R DFT padded to (16, 16) fp16. Returns (M_re, M_im).

    Pad the length-R row to 16 with zeros, hit it with a (16, 16) matrix whose
    first R columns are F_R (rows wrap mod R), take the first R output rows.
    This makes the >=16x16 tl.dot requirement hold for all R in {2, 4, 8, 16}.
    """
    assert R in (2, 4, 8, 16), f"R must be in {{2, 4, 8, 16}}; got {R}"
    j = torch.arange(16, dtype=torch.int64)[:, None]    # output index (wraps mod R)
    k = torch.arange(16, dtype=torch.int64)[None, :]    # input index
    re, im = _cis((j % R) * k, R, torch.float16, device)
    live = (k < R).to(device)                            # columns >= R only ever see zero padding
    return re * live, im * live


def bit_reversal_perm(N: int, device: str = 'cuda') -> torch.Tensor:
    """Length-N bit-reversal permutation as a (N,) int32 tensor.

    rev[i] is the integer whose n_bits=log2(N) binary representation is i's
    bits in reversed order.
    """
    n_bits = N.bit_length() - 1
    assert 1 << n_bits == N, f"N must be a power of 2; got {N}"
    i = torch.arange(N, dtype=torch.int64)
    rev = torch.zeros(N, dtype=torch.int64)
    for b in range(n_bits):
        rev |= ((i >> b) & 1) << (n_bits - 1 - b)
    return rev.to(dtype=torch.int32, device=device)
