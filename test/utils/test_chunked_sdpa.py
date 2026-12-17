# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for :mod:`physicsnemo.utils._chunked_sdpa`.

Covers the chunking heuristic, backend selection, log-sum-exp and output
memory-layout helpers, CPU/CUDA numerical parity (forward and backward),
fallback guards, and ``torch.compile`` behavior independently of downstream
models and ``domain_parallel``.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from physicsnemo.utils import _chunked_sdpa
from physicsnemo.utils._chunked_sdpa import (
    _any_sharded,
    _aten_sdpa_fwd,
    _chunked_decode_local,
    _chunked_decode_sdpa,
    _chunked_encode_sdpa,
    _encode_local_bwd,
    _encode_local_fwd,
    _kernel_output_layout,
    _lse_kernel_layout,
    _num_chunks,
    _probe_encode_backend,
    _select_encode_backend,
    _split_kernel_lse,
)

# aten forward op each encode backend emits in a traced graph.
_BACKEND_KERNELS = {
    "cudnn": "_scaled_dot_product_cudnn_attention",
    "flash": "_scaled_dot_product_flash_attention",
    "efficient": "_scaled_dot_product_efficient_attention",
}

# A prime length: no chunk count in [2, N) divides it, so the chunked paths must
# run their exact tail call.
PRIME_N = 16411


def _rel_l2_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Compute relative L2 error in fp32."""
    diff = (actual.float() - expected.float()).norm()
    denom = expected.float().norm().clamp_min(1e-12)
    return (diff / denom).item()


def _assert_sdpa_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    dtype: torch.dtype,
    label: str,
    exact: torch.Tensor | None = None,
) -> None:
    """Assert SDPA output/gradient parity with dtype-appropriate tolerances.

    With an fp32 reference ``exact``, a bf16 ``actual`` may be at most twice as
    far from it as the bf16 ``expected`` is (plus 1e-3). That bound is a few
    1e-3, tight enough to catch a dropped chunk or tail (about 1e-2).
    """
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    elif dtype == torch.float16:
        err = _rel_l2_error(actual, expected)
        assert err <= 5e-3, f"{label} rel L2 error {err:.3e} > 5e-3"
    elif dtype == torch.bfloat16 and exact is not None:
        err = _rel_l2_error(actual, exact)
        plain_err = _rel_l2_error(expected, exact)
        assert err <= 2 * plain_err + 1e-3, (
            f"{label} bf16 rel L2 error {err:.3e} vs plain SDPA bf16 "
            f"{plain_err:.3e} (both against fp32)"
        )
    elif dtype == torch.bfloat16:
        err = _rel_l2_error(actual, expected)
        assert err <= 2e-2, f"{label} rel L2 error {err:.3e} > 2e-2"
    else:
        raise AssertionError(f"Unexpected dtype: {dtype}")


def _sdpa_forward_backward(sdpa_fn, q, k, v, grad_out, **kwargs):
    """Run ``sdpa_fn`` forward and backward on fresh leaf clones."""
    q_in = q.detach().clone().requires_grad_(True)
    k_in = k.detach().clone().requires_grad_(True)
    v_in = v.detach().clone().requires_grad_(True)
    out = sdpa_fn(q_in, k_in, v_in, **kwargs)
    out.backward(grad_out)
    return out.detach(), q_in.grad.detach(), k_in.grad.detach(), v_in.grad.detach()


def _fp32_reference(q, k, v, grad_out, *, scale: float | None = 1.0):
    """Plain SDPA forward and backward on the same inputs in fp32."""
    return _sdpa_forward_backward(
        F.scaled_dot_product_attention,
        q.float(),
        k.float(),
        v.float(),
        grad_out.float(),
        scale=scale,
    )


def _assert_sdpa_parity(got, ref, exact, dtype: torch.dtype, prefix: str = "") -> None:
    """Assert parity of ``(out, dq, dk, dv)`` between ``got`` and ``ref``."""
    for label, g, r, x in zip(("out", "dq", "dk", "dv"), got, ref, exact):
        _assert_sdpa_close(g, r, dtype, prefix + label, exact=x)


def _can_use_flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Return whether PyTorch's flash SDPA backend is enabled and eligible."""
    if not q.is_cuda or not torch.backends.cuda.flash_sdp_enabled():
        return False
    params = torch.backends.cuda.SDPAParams(
        *(t.detach().requires_grad_(True) for t in (q, k, v)),
        None,
        0.0,
        False,
        False,
    )
    return torch.backends.cuda.can_use_flash_attention(params)


def _can_use_cudnn_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Return whether PyTorch's cuDNN SDPA backend is enabled and eligible."""
    if (
        not q.is_cuda
        or not hasattr(torch.backends.cuda, "can_use_cudnn_attention")
        or not torch.backends.cuda.cudnn_sdp_enabled()
    ):
        return False
    params = torch.backends.cuda.SDPAParams(
        *(t.detach().requires_grad_(True) for t in (q, k, v)),
        None,
        0.0,
        False,
        False,
    )
    return torch.backends.cuda.can_use_cudnn_attention(params)


def _assert_chunked_with_tail(
    batch_size: int, heads: int, seq_len: int, n_latents: int
) -> int:
    """Assert the long side is split into chunks that leave a tail; return ``K``."""
    n_chunks = _num_chunks(batch_size, heads, seq_len, n_latents, torch.device("cuda"))
    assert n_chunks > 1, "chunking did not trigger"
    assert seq_len % n_chunks != 0, (
        f"{seq_len} divides evenly into {n_chunks} chunks; the tail path is not run"
    )
    return n_chunks


def _torch_backend_choice(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> str:
    """Backend PyTorch's own SDPA dispatcher would run (``none`` for math)."""
    names = {
        SDPBackend.CUDNN_ATTENTION.value: "cudnn",
        SDPBackend.FLASH_ATTENTION.value: "flash",
        SDPBackend.EFFICIENT_ATTENTION.value: "efficient",
    }
    choice = int(torch._fused_sdp_choice(q, k, v, None, 0.0, False))
    return names.get(choice, "none")


@pytest.fixture
def fresh_probe_cache():
    """Clear the cached backend probe around a test."""
    _probe_encode_backend.cache_clear()
    yield
    _probe_encode_backend.cache_clear()


def _encode_backend(dtype: torch.dtype, head_dim: int) -> str:
    """Backend ``_chunked_encode_sdpa`` picks for CUDA ``dtype`` inputs (or ``none``)."""
    return _select_encode_backend(
        "cuda",
        torch.cuda.current_device(),
        (dtype, dtype, dtype),
        (head_dim, head_dim, head_dim),
        None,
        allow_fallback_none=True,
    )


def _assert_graph_uses_only(graph: str, backend: str) -> None:
    """Assert ``graph`` emits ``backend``'s forward kernel and no other fused one."""
    assert _BACKEND_KERNELS[backend] in graph, f"{backend} kernel missing from graph"
    for other, kernel in _BACKEND_KERNELS.items():
        if other != backend:
            assert kernel not in graph, f"unexpected {other} kernel in graph"


def _record_aot_forward_graphs(fn, *args) -> list[str]:
    """Trace ``fn(*args)`` with ``aot_autograd`` and return forward graph code."""
    from functorch.compile import make_boxed_func
    from torch._dynamo.backends.common import aot_autograd
    from torch._functorch import config as functorch_config

    graphs: list[str] = []

    def fw_compiler(gm, _example_inputs):
        graphs.append(gm.code)
        return make_boxed_func(gm.forward)

    torch._dynamo.reset()
    with functorch_config.patch(enable_autograd_cache=False):
        compiled = torch.compile(
            fn,
            backend=aot_autograd(fw_compiler=fw_compiler),
            fullgraph=True,
            dynamic=False,
        )
        compiled(*args)
    return graphs


# ---------------------------------------------------------------------------
# CPU tests
# ---------------------------------------------------------------------------


class _TensorSubclass(torch.Tensor):
    """A tensor subclass standing in for ``ShardTensor`` / ``DTensor``."""


class _DispatchRecordingTensor(torch.Tensor):
    """Tensor subclass recording whether SDPA was called directly."""

    sdpa_calls: int = 0

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is F.scaled_dot_product_attention:
            cls.sdpa_calls += 1
        with torch._C.DisableTorchFunctionSubclass():
            plain_args = tuple(
                a.as_subclass(torch.Tensor) if isinstance(a, cls) else a for a in args
            )
            return func(*plain_args, **kwargs)


def test_any_sharded():
    """Only tensor subclasses count; plain tensors and parameters do not."""
    plain = torch.randn(4)
    param = torch.nn.Parameter(torch.randn(4))
    subclass = torch.randn(4).as_subclass(_TensorSubclass)

    assert not _any_sharded()
    assert not _any_sharded(plain, param)
    assert _any_sharded(subclass)
    assert _any_sharded(plain, subclass, param)


def test_any_sharded_dispatch_passthrough(monkeypatch):
    """Tensor subclasses go straight to public SDPA without touching ``_num_chunks``."""

    def _fail_num_chunks(*args, **kwargs):
        raise AssertionError("_num_chunks must not be called for sharded subclasses")

    monkeypatch.setattr(_chunked_sdpa, "_num_chunks", _fail_num_chunks)
    _DispatchRecordingTensor.sdpa_calls = 0

    q = torch.randn(1, 2, 8, 16).as_subclass(_DispatchRecordingTensor)
    k = torch.randn(1, 2, 64, 16).as_subclass(_DispatchRecordingTensor)
    v = torch.randn(1, 2, 64, 16).as_subclass(_DispatchRecordingTensor)

    out_enc = _chunked_encode_sdpa(q, k, v, scale=1.0)
    out_dec = _chunked_decode_sdpa(k, q, q, scale=1.0)
    assert _DispatchRecordingTensor.sdpa_calls == 2
    assert out_enc.shape == (1, 2, 8, 16)
    assert out_dec.shape == (1, 2, 64, 16)


@pytest.mark.parametrize(
    "batch_size,heads,long_len,short_len,expected",
    [
        # 132 SMs / 8 heads -> 17 chunks; 16 is the closest divisor of 200000.
        (1, 8, 200_000, 64, 16),
        # Prime N: capped at N // 2048 = 8 chunks, no divisor to snap to.
        (1, 8, PRIME_N, 64, 8),
        # Capped at 9 chunks; 8 is the closest divisor of 20000.
        (1, 8, 20_000, 64, 8),
        # 16 and 18 both divide 36864 and are equally close to 17: the smaller.
        (1, 8, 36_864, 64, 16),
        # The target or the cap already divides N.
        (2, 4, 16_384, 64, 8),
        (4, 8, 200_000, 64, 5),
        (1, 8, 32_768, 256, 16),
        (1, 8, 4096, 64, 2),
        # One head: 132 chunks wanted, capped at 97; 80 is the closest divisor.
        (1, 1, 200_000, 64, 80),
        # No chunking: enough heads, short N, or too many latents.
        (1, 132, 200_000, 64, 1),
        (1, 8, 4095, 64, 1),
        (1, 8, 128, 64, 1),
        (1, 8, 32_768, 257, 1),
        (1, 8, 32_768, 512, 1),
    ],
)
def test_num_chunks_exact_values(
    monkeypatch, batch_size, heads, long_len, short_len, expected
):
    """``_num_chunks`` returns exact chunk counts for a 132-SM GPU (runs on CPU)."""
    monkeypatch.setattr(_chunked_sdpa, "_get_sm_count", lambda _index: 132)
    cuda = torch.device("cuda", 0)
    assert _num_chunks(batch_size, heads, long_len, short_len, cuda) == expected
    assert _num_chunks(batch_size, heads, long_len, short_len, torch.device("cpu")) == 1


def test_chunked_sdpa_cpu_fallback():
    """On CPU both passes are plain SDPA, however long the sequences are."""
    torch.manual_seed(0)
    q = torch.randn(1, 2, 8, 16)
    k = torch.randn(1, 2, 5000, 16)
    v = torch.randn(1, 2, 5000, 16)
    cpu = torch.device("cpu")
    assert _num_chunks(1, 2, 5000, 8, cpu) == 1

    encode = _chunked_encode_sdpa(q, k, v, scale=1.0)
    torch.testing.assert_close(
        encode, F.scaled_dot_product_attention(q, k, v, scale=1.0), atol=0, rtol=0
    )
    latents = torch.randn(1, 2, 8, 16)
    decode = _chunked_decode_sdpa(k, q, latents, scale=1.0)
    torch.testing.assert_close(
        decode, F.scaled_dot_product_attention(k, q, latents, scale=1.0), atol=0, rtol=0
    )


@pytest.mark.parametrize("scale", [0.5, None])
def test_chunked_decode_tail_cpu(monkeypatch, scale):
    """Chunked decode with a tail matches plain SDPA for explicit and default scale."""
    n_chunks = 8
    monkeypatch.setattr(_chunked_sdpa, "_num_chunks", lambda *a, **kw: n_chunks)
    assert PRIME_N % n_chunks != 0
    torch.manual_seed(0)
    batch_size, heads, n_latents, head_dim = 1, 2, 64, 16
    dtype = torch.float64
    q = torch.randn(batch_size, heads, PRIME_N, head_dim, dtype=dtype)
    k = torch.randn(batch_size, heads, n_latents, head_dim, dtype=dtype)
    v = torch.randn(batch_size, heads, n_latents, head_dim, dtype=dtype)
    grad_out = torch.randn_like(q)

    got = _sdpa_forward_backward(_chunked_decode_sdpa, q, k, v, grad_out, scale=scale)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=scale
    )
    assert got[0].shape == ref[0].shape
    for g, r in zip(got, ref):
        torch.testing.assert_close(g, r, atol=1e-10, rtol=1e-10)


def _cpu_flash_sdpa_fwd(q, k, v, backend, *, scale=None):
    """CPU stand-in for ``_aten_sdpa_fwd``: the CPU flash kernel returns its LSE."""
    out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
        q, k, v, 0.0, False, scale=scale
    )
    return out, lse, torch.empty(0), torch.empty(0)


@pytest.mark.parametrize("seq_len", [16384, PRIME_N])
def test_encode_local_fwd_merge_cpu(monkeypatch, seq_len):
    """Chunked encode forward merges chunks and tail accurately (runs on CPU)."""
    monkeypatch.setattr(_chunked_sdpa, "_aten_sdpa_fwd", _cpu_flash_sdpa_fwd)
    torch.manual_seed(0)
    batch_size, heads, n_queries, head_dim, n_chunks = 1, 2, 64, 16, 8
    scale = head_dim**-0.5
    q = torch.randn(batch_size, heads, n_queries, head_dim)
    k = torch.randn(batch_size, heads, seq_len, head_dim)
    v = torch.randn(batch_size, heads, seq_len, head_dim)

    out, lse, _seed, _offset, lse_layout = _encode_local_fwd(
        q, k, v, "flash", n_chunks, scale=scale
    )

    q64, k64, v64 = q.double(), k.double(), v.double()
    ref_out = F.scaled_dot_product_attention(q64, k64, v64, scale=scale)
    ref_lse = torch.logsumexp(q64 @ k64.transpose(-2, -1) * scale, dim=-1)

    assert out.shape == ref_out.shape
    assert out.dtype == torch.float32
    assert lse.shape == (batch_size, heads, n_queries)
    assert lse.dtype == torch.float32
    assert lse_layout == (3, n_queries)
    err = ((out.double() - ref_out).norm() / ref_out.norm()).item()
    assert err <= 1e-4, f"out rel L2 error {err:.3e} > 1e-4"
    torch.testing.assert_close(lse.double(), ref_lse, atol=1e-4, rtol=0)

    out_1, lse_1, _, _, lse_layout_1 = _encode_local_fwd(
        q, k, v, "flash", 1, scale=scale
    )
    assert lse_layout_1 == lse_layout
    torch.testing.assert_close(out, out_1, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse, lse_1, atol=1e-4, rtol=0)


@pytest.mark.parametrize("num_chunks", [1, 4])
def test_encode_local_fwd_out_dtype_preserves_layout_cpu(monkeypatch, num_chunks):
    """``out_dtype=torch.float32`` avoids double rounding and preserves kernel layout."""

    def _bshd_bf16_fwd(q, k, v, backend, *, scale=None):
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
            q.float(), k.float(), v.float(), 0.0, False, scale=scale
        )
        # Mimic efficient attention's (B, S, H, D)-contiguous bf16 output.
        out_bf16 = out.to(torch.bfloat16).transpose(1, 2).contiguous().transpose(1, 2)
        return out_bf16, lse, torch.empty(0), torch.empty(0)

    monkeypatch.setattr(_chunked_sdpa, "_aten_sdpa_fwd", _bshd_bf16_fwd)
    torch.manual_seed(0)
    q = torch.randn(1, 2, 16, 16, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 67, 16, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 67, 16, dtype=torch.bfloat16)

    out, lse, _, _, _ = _encode_local_fwd(
        q, k, v, "efficient", num_chunks, scale=0.25, out_dtype=torch.float32
    )
    assert out.dtype == torch.float32
    assert lse.dtype == torch.float32
    assert not out.is_contiguous()
    assert out.transpose(1, 2).is_contiguous()


def test_kernel_lse_layout_round_trip():
    """``_split_kernel_lse`` / ``_lse_kernel_layout`` invert each kernel layout."""
    torch.manual_seed(0)
    batch_size, heads, n_queries = 2, 3, 40
    plain = torch.randn(batch_size, heads, n_queries)

    # Flash: plain (B, H, S_q).
    lse, layout = _split_kernel_lse(plain, n_queries)
    assert layout == (3, n_queries)
    torch.testing.assert_close(lse, plain, atol=0, rtol=0)
    torch.testing.assert_close(_lse_kernel_layout(lse, layout), plain, atol=0, rtol=0)

    # cuDNN: (B, H, S_q, 1).
    lse, layout = _split_kernel_lse(plain.unsqueeze(-1), n_queries)
    assert layout == (4, n_queries)
    torch.testing.assert_close(lse, plain, atol=0, rtol=0)
    rebuilt = _lse_kernel_layout(lse, layout)
    assert rebuilt.shape == (batch_size, heads, n_queries, 1)
    torch.testing.assert_close(rebuilt.squeeze(-1), plain, atol=0, rtol=0)

    # Efficient attention: sequence dim padded to an alignment multiple.
    padded = torch.full((batch_size, heads, 64), float("inf"))
    padded[..., :n_queries] = plain
    lse, layout = _split_kernel_lse(padded, n_queries)
    assert layout == (3, 64)
    torch.testing.assert_close(lse, plain, atol=0, rtol=0)
    rebuilt = _lse_kernel_layout(lse, layout)
    assert rebuilt.shape == padded.shape
    torch.testing.assert_close(rebuilt[..., :n_queries], plain, atol=0, rtol=0)
    assert torch.count_nonzero(rebuilt[..., n_queries:]) == 0


def test_kernel_output_layout():
    """``_kernel_output_layout`` matches either ``(B,H,S,D)`` or ``(B,S,H,D)`` layout."""
    t = torch.randn(2, 4, 16, 8)
    bhsd_like = torch.empty(2, 4, 16, 8)
    bshd_like = torch.empty(2, 16, 4, 8).transpose(1, 2)

    out_default = _kernel_output_layout(t)
    assert not out_default.is_contiguous()
    assert out_default.transpose(1, 2).is_contiguous()
    torch.testing.assert_close(out_default, t, atol=0, rtol=0)

    out_bshd = _kernel_output_layout(t, like=bshd_like)
    assert not out_bshd.is_contiguous()
    assert out_bshd.transpose(1, 2).is_contiguous()
    torch.testing.assert_close(out_bshd, t, atol=0, rtol=0)

    out_bhsd = _kernel_output_layout(out_bshd, like=bhsd_like)
    assert out_bhsd.is_contiguous()
    torch.testing.assert_close(out_bhsd, t, atol=0, rtol=0)


def test_select_encode_backend_cpu():
    """CPU inputs never get a fused backend."""
    dtypes, head_dims = (torch.float16,) * 3, (16,) * 3
    assert (
        _select_encode_backend(
            "cpu", None, dtypes, head_dims, None, allow_fallback_none=True
        )
        == "none"
    )
    assert _select_encode_backend("cpu", None, dtypes, head_dims, None) == "efficient"


def test_chunked_decode_local_fallbacks_cpu(monkeypatch):
    """Unsupported kwargs or shapes fall back cleanly without calling ``_num_chunks``."""

    def _fail_num_chunks(*args, **kwargs):
        raise AssertionError("_num_chunks must not be called on guarded fallbacks")

    monkeypatch.setattr(_chunked_sdpa, "_num_chunks", _fail_num_chunks)
    torch.manual_seed(0)

    q = torch.randn(1, 2, 32, 16)
    k = torch.randn(1, 2, 8, 16)
    v = torch.randn(1, 2, 8, 16)

    mask = torch.zeros(1, 1, 32, 8)
    torch.testing.assert_close(
        _chunked_decode_local(q, k, v, attn_mask=mask),
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        _chunked_decode_local(q, k, v, is_causal=True),
        F.scaled_dot_product_attention(q, k, v, is_causal=True),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        _chunked_decode_local(q, k, v, enable_gqa=True),
        F.scaled_dot_product_attention(q, k, v, enable_gqa=True),
        atol=0,
        rtol=0,
    )
    # dropout_p > 0 (eval-like deterministic zero-check via shape/dtype only)
    out_drop = _chunked_decode_local(q, k, v, dropout_p=0.1)
    assert out_drop.shape == q.shape

    # Non-4D inputs
    q3, k3, v3 = q.squeeze(0), k.squeeze(0), v.squeeze(0)
    torch.testing.assert_close(
        _chunked_decode_local(q3, k3, v3),
        F.scaled_dot_product_attention(q3, k3, v3),
        atol=0,
        rtol=0,
    )


def test_unsupported_backend_raises():
    """Unknown backend names raise ``ValueError`` in both forward and backward helpers."""
    t = torch.randn(1, 1, 4, 8)
    lse = torch.zeros(1, 1, 4)
    empty = torch.empty(0, dtype=torch.int64)
    with pytest.raises(ValueError, match="Unsupported encode SDPA backend"):
        _aten_sdpa_fwd(t, t, t, "bogus")
    with pytest.raises(ValueError, match="Unsupported encode SDPA backend"):
        _encode_local_bwd(t, t, t, t, t, lse, empty, empty, "bogus")


# ---------------------------------------------------------------------------
# CUDA tests
# ---------------------------------------------------------------------------


def test_num_chunks_heuristic():
    """Chunking heuristic returns 1 on CPU/small N/large M and snaps on CUDA."""
    cpu = torch.device("cpu")
    assert _num_chunks(1, 8, 200_000, 64, cpu) == 1
    assert _num_chunks(1, 8, 128, 64, cpu) == 1
    assert _num_chunks(1, 8, 32_768, 512, cpu) == 1

    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    cuda = torch.device("cuda")
    assert _num_chunks(1, 8, 128, 64, cuda) == 1
    assert _num_chunks(1, 8, 32_768, 512, cuda) == 1

    k_div = _num_chunks(1, 8, 200_000, 64, cuda)
    assert k_div > 1
    assert 200_000 % k_div == 0

    k_prime = _assert_chunked_with_tail(1, 8, PRIME_N, 64)
    assert PRIME_N // k_prime >= 2048

    sm_count = torch.cuda.get_device_properties(cuda).multi_processor_count
    assert _num_chunks(1, sm_count, 200_000, 64, cuda) == 1


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_chunked_encode_sdpa_float64_fallback():
    """``_chunked_encode_sdpa`` falls back to public SDPA for float64."""
    batch_size, heads, n_queries, seq_len, head_dim = 1, 8, 64, 16384, 16
    assert _num_chunks(batch_size, heads, seq_len, n_queries, torch.device("cuda")) > 1

    q = torch.randn(
        batch_size, heads, n_queries, head_dim, device="cuda", dtype=torch.float64
    )
    k = torch.randn(
        batch_size, heads, seq_len, head_dim, device="cuda", dtype=torch.float64
    )
    v = torch.randn(
        batch_size, heads, seq_len, head_dim, device="cuda", dtype=torch.float64
    )
    grad_out = torch.randn_like(q)

    got = _sdpa_forward_backward(_chunked_encode_sdpa, q, k, v, grad_out, scale=1.0)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
    )
    for g, r in zip(got, ref):
        torch.testing.assert_close(g, r, atol=1e-12, rtol=1e-12)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str
)
@pytest.mark.parametrize("seq_len", [16384, PRIME_N])
def test_chunked_encode_sdpa_parity(dtype, seq_len):
    """Chunked ``_chunked_encode_sdpa`` matches unchunked SDPA on every backend."""
    batch_size, heads, n_queries, head_dim = 2, 4, 64, 32
    if seq_len == PRIME_N:
        _assert_chunked_with_tail(batch_size, heads, seq_len, n_queries)
    else:
        assert (
            _num_chunks(batch_size, heads, seq_len, n_queries, torch.device("cuda")) > 1
        )
    inv_scale = head_dim**-0.25
    q = (
        torch.randn(batch_size, heads, n_queries, head_dim, device="cuda", dtype=dtype)
        * inv_scale
    )
    k = (
        torch.randn(batch_size, heads, seq_len, head_dim, device="cuda", dtype=dtype)
        * inv_scale
    )
    v = torch.randn(batch_size, heads, seq_len, head_dim, device="cuda", dtype=dtype)
    grad_out = torch.randn_like(q)

    overrides = [SDPBackend.EFFICIENT_ATTENTION]
    if dtype == torch.bfloat16 and seq_len == PRIME_N:
        if _can_use_cudnn_attention(q, k, v):
            overrides.append(SDPBackend.CUDNN_ATTENTION)
        if _can_use_flash_attention(q, k, v):
            overrides.append(SDPBackend.FLASH_ATTENTION)
        overrides.append(SDPBackend.MATH)

    got = _sdpa_forward_backward(_chunked_encode_sdpa, q, k, v, grad_out, scale=1.0)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
    )
    exact = _fp32_reference(q, k, v, grad_out)
    _assert_sdpa_parity(got, ref, exact, dtype)

    for override in overrides:
        with sdpa_kernel(override):
            got_o = _sdpa_forward_backward(
                _chunked_encode_sdpa, q, k, v, grad_out, scale=1.0
            )
            ref_o = _sdpa_forward_backward(
                F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
            )
        _assert_sdpa_parity(got_o, ref_o, exact, dtype, f"{override.name}/")

    if dtype == torch.bfloat16 and seq_len == 16384:

        def encode(q_, k_, v_):
            return _chunked_encode_sdpa(q_, k_, v_, scale=1.0)

        q_g, k_g, v_g = (t.detach().clone().requires_grad_(True) for t in (q, k, v))

        chosen = _encode_backend(dtype, head_dim)
        if chosen != "none":
            graph = "\n".join(_record_aot_forward_graphs(encode, q_g, k_g, v_g))
            _assert_graph_uses_only(graph, chosen)

        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            assert not torch.backends.cuda.flash_sdp_enabled()
            assert _encode_backend(dtype, head_dim) == "efficient"
            graph = "\n".join(_record_aot_forward_graphs(encode, q_g, k_g, v_g))
            _assert_graph_uses_only(graph, "efficient")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_chunked_encode_sdpa_unequal_head_dims(dtype):
    """``D_k != D_v`` works through the chunked encode, including the tail."""
    batch_size, heads, n_queries, dim_qk, dim_v = 1, 8, 64, 16, 32
    _assert_chunked_with_tail(batch_size, heads, PRIME_N, n_queries)

    inv_scale = dim_qk**-0.25
    q = (
        torch.randn(batch_size, heads, n_queries, dim_qk, device="cuda", dtype=dtype)
        * inv_scale
    )
    k = (
        torch.randn(batch_size, heads, PRIME_N, dim_qk, device="cuda", dtype=dtype)
        * inv_scale
    )
    v = torch.randn(batch_size, heads, PRIME_N, dim_v, device="cuda", dtype=dtype)
    grad_out = torch.randn(
        batch_size, heads, n_queries, dim_v, device="cuda", dtype=dtype
    )

    got = _sdpa_forward_backward(_chunked_encode_sdpa, q, k, v, grad_out, scale=1.0)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
    )
    assert got[0].shape == (batch_size, heads, n_queries, dim_v)
    exact = _fp32_reference(q, k, v, grad_out)
    _assert_sdpa_parity(got, ref, exact, dtype)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_chunked_encode_sdpa_autocast():
    """``_chunked_encode_sdpa`` matches SDPA under ``torch.autocast('cuda', bf16)``."""
    batch_size, heads, n_queries, seq_len, head_dim = 2, 4, 64, 16384, 32
    q = torch.randn(batch_size, heads, n_queries, head_dim, device="cuda")
    k = torch.randn(batch_size, heads, seq_len, head_dim, device="cuda")
    v = torch.randn(batch_size, heads, seq_len, head_dim, device="cuda")
    grad_out = torch.randn_like(q)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        got = _sdpa_forward_backward(_chunked_encode_sdpa, q, k, v, grad_out, scale=1.0)
        ref = _sdpa_forward_backward(
            F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
        )
    for label, g, r in zip(("out", "dq", "dk", "dv"), got, ref):
        _assert_sdpa_close(g, r, torch.bfloat16, f"autocast/{label}")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str
)
@pytest.mark.parametrize("seq_len", [16384, PRIME_N])
def test_chunked_decode_sdpa_parity(dtype, seq_len):
    """``_chunked_decode_sdpa`` matches SDPA for divisible and prime ``N``."""
    batch_size, heads, n_queries, head_dim = 1, 8, 64, 32
    if seq_len == PRIME_N:
        _assert_chunked_with_tail(batch_size, heads, seq_len, n_queries)
    else:
        assert (
            _num_chunks(batch_size, heads, seq_len, n_queries, torch.device("cuda")) > 1
        )

    inv_scale = head_dim**-0.25
    q = (
        torch.randn(batch_size, heads, seq_len, head_dim, device="cuda", dtype=dtype)
        * inv_scale
    )
    k = (
        torch.randn(batch_size, heads, n_queries, head_dim, device="cuda", dtype=dtype)
        * inv_scale
    )
    v = torch.randn(batch_size, heads, n_queries, head_dim, device="cuda", dtype=dtype)
    grad_out = torch.randn_like(q) / (seq_len**0.5)

    got = _sdpa_forward_backward(_chunked_decode_sdpa, q, k, v, grad_out, scale=1.0)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
    )
    exact = _fp32_reference(q, k, v, grad_out)
    _assert_sdpa_parity(got, ref, exact, dtype)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str
)
@pytest.mark.parametrize("seq_len", [16384, PRIME_N])
def test_chunked_decode_sdpa_unequal_head_dims(dtype, seq_len):
    """``_chunked_decode_sdpa`` handles ``D_k != D_v`` across chunked and tail paths."""
    batch_size, heads, n_queries, dim_qk, dim_v = 1, 8, 64, 16, 32
    if seq_len == PRIME_N:
        _assert_chunked_with_tail(batch_size, heads, seq_len, n_queries)
    else:
        assert (
            _num_chunks(batch_size, heads, seq_len, n_queries, torch.device("cuda")) > 1
        )

    inv_scale = dim_qk**-0.25
    q = (
        torch.randn(batch_size, heads, seq_len, dim_qk, device="cuda", dtype=dtype)
        * inv_scale
    )
    k = (
        torch.randn(batch_size, heads, n_queries, dim_qk, device="cuda", dtype=dtype)
        * inv_scale
    )
    v = torch.randn(batch_size, heads, n_queries, dim_v, device="cuda", dtype=dtype)
    grad_out = torch.randn(
        batch_size, heads, seq_len, dim_v, device="cuda", dtype=dtype
    ) / (seq_len**0.5)

    got = _sdpa_forward_backward(_chunked_decode_sdpa, q, k, v, grad_out, scale=1.0)
    ref = _sdpa_forward_backward(
        F.scaled_dot_product_attention, q, k, v, grad_out, scale=1.0
    )
    assert got[0].shape == (batch_size, heads, seq_len, dim_v)
    exact = _fp32_reference(q, k, v, grad_out)
    _assert_sdpa_parity(got, ref, exact, dtype)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_chunked_decode_sdpa_batch_broadcast_fallback():
    """``_chunked_decode_sdpa`` falls back cleanly when batch sizes broadcast."""
    q = torch.randn(1, 8, 16384, 16, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 8, 64, 16, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 8, 64, 16, device="cuda", dtype=torch.bfloat16)
    out = _chunked_decode_sdpa(q, k, v, scale=1.0)
    ref = F.scaled_dot_product_attention(q, k, v, scale=1.0)
    assert out.shape == ref.shape == (2, 8, 16384, 16)
    _assert_sdpa_close(out, ref, torch.bfloat16, "broadcast_batch")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_chunked_decode_sdpa_tail_autocast_and_default_scale():
    """Decode tail with ``scale=None`` matches SDPA under ``torch.autocast``."""
    batch_size, heads, n_queries, head_dim = 1, 8, 64, 32
    _assert_chunked_with_tail(batch_size, heads, PRIME_N, n_queries)

    q = torch.randn(batch_size, heads, PRIME_N, head_dim, device="cuda")
    k = torch.randn(batch_size, heads, n_queries, head_dim, device="cuda")
    v = torch.randn(batch_size, heads, n_queries, head_dim, device="cuda")
    grad_out = torch.randn_like(q) / (PRIME_N**0.5)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        got = _sdpa_forward_backward(_chunked_decode_sdpa, q, k, v, grad_out)
        ref = _sdpa_forward_backward(F.scaled_dot_product_attention, q, k, v, grad_out)
    exact = _fp32_reference(q, k, v, grad_out, scale=None)
    _assert_sdpa_parity(got, ref, exact, torch.bfloat16, "decode_autocast/")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_select_encode_backend_unsupported_dtype(fresh_probe_cache):
    """No fused backend runs float64 or mixed dtypes, so encode keeps plain SDPA."""
    index = torch.cuda.current_device()
    dtypes, head_dims = (torch.float64,) * 3, (16,) * 3
    assert (
        _select_encode_backend(
            "cuda", index, dtypes, head_dims, None, allow_fallback_none=True
        )
        == "none"
    )
    mixed = (torch.bfloat16, torch.float32, torch.bfloat16)
    assert (
        _select_encode_backend(
            "cuda", index, mixed, head_dims, None, allow_fallback_none=True
        )
        == "none"
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_select_encode_backend_autocast_keeps_float64(fresh_probe_cache):
    """CUDA autocast only downcasts float32, so float64 inputs stay unfused."""
    index = torch.cuda.current_device()
    assert (
        _select_encode_backend(
            "cuda",
            index,
            (torch.float64,) * 3,
            (16,) * 3,
            torch.bfloat16,
            allow_fallback_none=True,
        )
        == "none"
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_select_encode_backend_unequal_head_dims_deterministic(fresh_probe_cache):
    """Unequal ``D_k`` / ``D_v`` under deterministic mode matches PyTorch's dispatcher."""
    index = torch.cuda.current_device()
    device = torch.device("cuda", index)
    dtypes = (torch.bfloat16,) * 3
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        q = torch.zeros(
            1, 1, 8, 16, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        k = torch.zeros(
            1, 1, 16, 16, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        v = torch.zeros(
            1, 1, 16, 32, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        choice = int(torch._fused_sdp_choice(q, k, v, None, 0.0, False))
        expected = {
            int(SDPBackend.CUDNN_ATTENTION): "none",
            int(SDPBackend.FLASH_ATTENTION): "none",
            int(SDPBackend.EFFICIENT_ATTENTION): "efficient",
        }.get(choice, "none")
        assert (
            _select_encode_backend(
                "cuda", index, dtypes, (16, 16, 32), None, allow_fallback_none=True
            )
            == expected
        )
    finally:
        torch.use_deterministic_algorithms(prev)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_chunked_encode_backend_matches_pytorch_dispatcher(fresh_probe_cache):
    """Encode picks the backend plain SDPA would, in every dispatcher setting."""
    dtype, head_dim = torch.bfloat16, 16

    def make(length: int) -> torch.Tensor:
        return torch.randn(
            1, 8, length, head_dim, device="cuda", dtype=dtype, requires_grad=True
        )

    q, k, v = make(64), make(PRIME_N), make(PRIME_N)

    def selected() -> str:
        return _select_encode_backend(
            "cuda",
            torch.cuda.current_device(),
            (dtype,) * 3,
            (head_dim,) * 3,
            None,
            allow_fallback_none=True,
        )

    default = _torch_backend_choice(q, k, v)
    assert selected() == default

    order = [
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.FLASH_ATTENTION,
    ]
    with sdpa_kernel(order, set_priority=True):
        assert _torch_backend_choice(q, k, v) == "efficient"
        assert selected() == "efficient"
    assert selected() == default, "choice leaked out of the sdpa_kernel context"

    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        assert selected() == _torch_backend_choice(q, k, v)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)
    assert selected() == default, "choice leaked out of deterministic mode"


# ---------------------------------------------------------------------------
# Standalone torch.compile and inference-mode tests (CUDA)
# ---------------------------------------------------------------------------


def _encode_decode_pair(
    q_lat: torch.Tensor, k_pts: torch.Tensor, v_pts: torch.Tensor
) -> torch.Tensor:
    """Minimal encode -> decode pair exercising both chunked helpers."""
    z = _chunked_encode_sdpa(q_lat, k_pts, v_pts, scale=1.0)
    return _chunked_decode_sdpa(k_pts, q_lat, z, scale=1.0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_chunked_sdpa_compile_fullgraph(batch_size, dtype):
    """Both helpers compile with ``fullgraph=True`` for B=1,2 on a prime ``N``."""
    seq_len, heads, head_dim, n_queries = PRIME_N, 8, 32, 64
    _assert_chunked_with_tail(batch_size, heads, seq_len, n_queries)

    torch.manual_seed(42)
    inv_scale = head_dim**-0.25
    q = (
        torch.randn(batch_size, heads, n_queries, head_dim, device="cuda", dtype=dtype)
        * inv_scale
    )
    k = (
        torch.randn(batch_size, heads, seq_len, head_dim, device="cuda", dtype=dtype)
        * inv_scale
    )
    v = torch.randn(batch_size, heads, seq_len, head_dim, device="cuda", dtype=dtype)
    grad_out = torch.randn_like(v) / (seq_len**0.5)

    eager = _sdpa_forward_backward(_encode_decode_pair, q, k, v, grad_out)

    torch._dynamo.reset()
    compiled = torch.compile(_encode_decode_pair, fullgraph=True, dynamic=False)
    got = _sdpa_forward_backward(compiled, q, k, v, grad_out)

    for label, g, e in zip(("out", "dq", "dk", "dv"), got, eager):
        if dtype == torch.float32:
            torch.testing.assert_close(g, e, atol=1e-4, rtol=1e-4)
        else:
            err = _rel_l2_error(g, e)
            assert err <= 2e-2, f"{label} rel L2 error {err:.3e} > 2e-2"

    if dtype == torch.bfloat16:
        chosen = _encode_backend(dtype, head_dim)
        if chosen != "none":
            q_g, k_g, v_g = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
            graph_enc = "\n".join(
                _record_aot_forward_graphs(
                    lambda q_, k_, v_: _chunked_encode_sdpa(q_, k_, v_, scale=1.0),
                    q_g,
                    k_g,
                    v_g,
                )
            )
            _assert_graph_uses_only(graph_enc, chosen)


def _pair_step(fn, n_points: int, dtype: torch.dtype = torch.bfloat16):
    """Run forward + backward of ``fn`` on fixed inputs of length ``n_points``."""
    gen = torch.Generator(device="cuda").manual_seed(n_points)
    heads, head_dim, n_queries = 8, 16, 64
    inv_scale = head_dim**-0.25
    q = (
        torch.randn(
            1,
            heads,
            n_queries,
            head_dim,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        )
        * inv_scale
    ).to(dtype)
    k = (
        torch.randn(
            1,
            heads,
            n_points,
            head_dim,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        )
        * inv_scale
    ).to(dtype)
    v = torch.randn(
        1,
        heads,
        n_points,
        head_dim,
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen,
    ).to(dtype)
    grad_out = (
        torch.randn(
            1,
            heads,
            n_points,
            head_dim,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        )
        / (n_points**0.5)
    ).to(dtype)
    return _sdpa_forward_backward(fn, q, k, v, grad_out)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.timeout(600)
def test_chunked_sdpa_compile_dynamic_shapes(monkeypatch):
    """``torch.compile(fullgraph=True, dynamic=True)`` compiles once for varying N."""
    sizes = (16384, 20480)
    with monkeypatch.context() as mp:
        mp.setattr(_chunked_sdpa, "_num_chunks", lambda *a, **kw: 1)
        eager = {n: _pair_step(_encode_decode_pair, n) for n in sizes}
    ref = {n: _pair_step(_encode_decode_pair, n, dtype=torch.float32) for n in sizes}

    torch._dynamo.reset()
    compiled = torch.compile(_encode_decode_pair, fullgraph=True, dynamic=True)
    for n in sizes:
        got = _pair_step(compiled, n)
        _assert_sdpa_parity(got, eager[n], ref[n], torch.bfloat16, f"dynamic N={n}/")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.timeout(600)
def test_chunked_sdpa_compile_default_varying_point_counts(monkeypatch):
    """Default ``torch.compile`` handles varying N with zero graph breaks."""
    from torch._dynamo.utils import counters

    sizes = (16384, 20480, 24576, 28672)
    eager = {sizes[0]: _pair_step(_encode_decode_pair, sizes[0])}
    with monkeypatch.context() as mp:
        mp.setattr(_chunked_sdpa, "_num_chunks", lambda *a, **kw: 1)
        for n in sizes[1:]:
            eager[n] = _pair_step(_encode_decode_pair, n)
    ref = {n: _pair_step(_encode_decode_pair, n, dtype=torch.float32) for n in sizes}

    torch._dynamo.reset()
    counters.clear()
    compiled = torch.compile(_encode_decode_pair)
    for n in sizes:
        got = _pair_step(compiled, n)
        _assert_sdpa_parity(got, eager[n], ref[n], torch.bfloat16, f"default N={n}/")

    assert not counters["graph_break"], dict(counters["graph_break"])
    assert counters["stats"]["unique_graphs"] <= 2, counters["stats"]["unique_graphs"]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_chunked_sdpa_no_grad_and_inference_mode():
    """Both helpers match under ``no_grad`` and ``inference_mode`` on a prime ``N``."""
    _assert_chunked_with_tail(1, 8, PRIME_N, 64)
    q = torch.randn(1, 8, 64, 16, device="cuda", dtype=torch.bfloat16) * 0.5
    k = torch.randn(1, 8, PRIME_N, 16, device="cuda", dtype=torch.bfloat16) * 0.5
    v = torch.randn(1, 8, PRIME_N, 16, device="cuda", dtype=torch.bfloat16)

    ref = _encode_decode_pair(q, k, v).detach()
    with torch.no_grad():
        out_no_grad = _encode_decode_pair(q, k, v)
    with torch.inference_mode():
        out_inference = _encode_decode_pair(q, k, v)

    assert not out_no_grad.requires_grad
    assert out_inference.is_inference()
    _assert_sdpa_close(out_no_grad, ref, torch.bfloat16, "no_grad")
    _assert_sdpa_close(out_inference, ref, torch.bfloat16, "inference_mode")
