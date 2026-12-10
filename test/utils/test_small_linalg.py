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
"""Closed-form small-matrix kernels agree with batched ``torch.linalg``.

The determinant, inverse and normalization tests come from the mesh tests of
the physicsnemo repository (``test/mesh/geometry/test_closed_form_kernels.py``);
they only exercise :mod:`physicsnemo.utils._small_linalg`, which lives in core.
"""

import itertools

import pytest
import torch

from physicsnemo.utils._small_linalg import (
    _lstsq_solver,
    _segment_lstsq_solver,
    batched_lstsq,
    best_base_first,
    normalized_gram_inverse,
    normalized_inverse,
    small_det,
    small_inverse,
    small_lstsq,
    undo_base_rotation,
)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("batch_shape", [(64,), (3, 5)])
def test_small_det_and_inverse_match_linalg(n, batch_shape, device):
    generator = torch.Generator().manual_seed(n)
    matrices = torch.randn(*batch_shape, n, n, generator=generator, dtype=torch.float64)
    matrices = (matrices + 3.0 * torch.eye(n, dtype=torch.float64)).to(device)

    torch.testing.assert_close(small_det(matrices), torch.linalg.det(matrices))
    torch.testing.assert_close(small_inverse(matrices), torch.linalg.inv(matrices))


def test_best_base_first_avoids_the_tip_of_a_needle(device):
    """The base vertex is one of the three at the short edges, never the tip,
    and undo_base_rotation restores the input order."""
    vertices = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2000.0]],
        device=device,
    )
    orders = torch.tensor(list(itertools.permutations(range(4))), device=device)

    rotated, base = best_base_first(vertices[orders])

    assert not (rotated[:, 0, 2] == 2000.0).any()
    order = (torch.arange(4, device=device) + base[:, None]) % 4
    torch.testing.assert_close(
        rotated, vertices[orders].gather(1, order[:, :, None].expand(-1, -1, 3))
    )
    torch.testing.assert_close(
        undo_base_rotation(rotated[..., 2], base), vertices[orders][..., 2]
    )


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_normalized_inverse_ignores_row_lengths(n, device):
    """Rows of very different lengths (a stretched cell) are not singular."""
    generator = torch.Generator().manual_seed(n)
    directions = torch.randn(64, n, n, generator=generator, dtype=torch.float64)
    directions = directions + 3.0 * torch.eye(n, dtype=torch.float64)
    lengths = 10.0 ** (
        16 * torch.rand(64, n, generator=generator, dtype=torch.float64) - 8
    )
    matrices = (lengths[..., None] * directions).to(device)

    inverse, row_lengths, is_singular = normalized_inverse(matrices)

    assert not is_singular.any()
    # inv(M) = inv(M_hat) D^-1
    identity = (inverse / row_lengths[..., None, :]) @ matrices
    torch.testing.assert_close(
        identity, torch.eye(n, dtype=torch.float64, device=device).expand_as(identity)
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_normalized_inverse_flags_singular_matrices(dtype, device):
    """Zero rows and rows dependent up to rounding are singular; gradients are finite."""
    e1 = torch.tensor([0.3, -0.7, 0.2], dtype=dtype)
    e2 = torch.tensor([0.9, 0.4, -0.1], dtype=dtype)
    matrices = torch.stack(
        [
            torch.stack([e1, e2, torch.zeros(3, dtype=dtype)]),  # zero row
            torch.stack([e1, e2, 2 * e1]),  # repeated direction
            torch.stack([e1, e2, e1 + e2]),  # dependent up to rounding
            torch.stack([e1, e2, torch.tensor([0.0, 0.0, 1e4], dtype=dtype)]),  # fine
        ]
    ).to(device)
    matrices.requires_grad_(True)

    inverse, _, is_singular = normalized_inverse(matrices)

    assert is_singular.tolist() == [True, True, True, False]
    inverse.sum().backward()
    assert torch.isfinite(matrices.grad).all()


@pytest.mark.parametrize("n", [1, 2, 3])
def test_normalized_gram_inverse_matches_gram_inverse(n, device):
    """inv(G) = D^-1 inv(G_hat) D^-1 for rows of very different lengths."""
    generator = torch.Generator().manual_seed(n)
    rows = torch.randn(64, n, n + 1, generator=generator, dtype=torch.float64)
    lengths = 10.0 ** (
        8 * torch.rand(64, n, generator=generator, dtype=torch.float64) - 4
    )
    rows = (lengths[..., None] * rows / rows.norm(dim=-1, keepdim=True)).to(device)

    inverse, row_lengths, is_singular = normalized_gram_inverse(rows)

    assert not is_singular.any()
    gram = rows @ rows.transpose(-1, -2)
    torch.testing.assert_close(
        inverse / (row_lengths[..., :, None] * row_lengths[..., None, :]),
        torch.linalg.inv(gram),
    )


def _reference_lstsq(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Minimum-norm least squares on the CPU in float64 (driver ``gelsd``)."""
    return torch.linalg.lstsq(A.double().cpu(), B.double().cpu(), driver="gelsd")[0]


@pytest.mark.parametrize("solver", [small_lstsq, batched_lstsq])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("k, d", [(6, 2), (6, 3), (8, 4), (3, 3)])
def test_lstsq_matches_linalg_for_full_rank_systems(solver, dtype, k, d, device):
    """Full-rank systems, square and overdetermined, match ``torch.linalg.lstsq``."""
    generator = torch.Generator().manual_seed(10 * k + d)
    A = torch.randn(32, k, d, generator=generator, dtype=dtype).to(device)
    B = torch.randn(32, k, 2, generator=generator, dtype=dtype).to(device)

    X = solver(A, B)

    assert X.shape == (32, d, 2)
    assert X.dtype == dtype
    tolerance = 1e-3 if dtype == torch.float32 else 1e-9
    torch.testing.assert_close(
        X.double().cpu(), _reference_lstsq(A, B), rtol=tolerance, atol=tolerance
    )


@pytest.mark.parametrize("solver", [small_lstsq, batched_lstsq])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lstsq_returns_minimum_norm_solution_for_flat_stencils(solver, dtype, device):
    """A zero column (a flat stencil) gives the minimum-norm solution, not NaN."""
    generator = torch.Generator().manual_seed(0)
    A = torch.randn(16, 6, 3, generator=generator, dtype=dtype)
    A[:, :, 2] = 0.0
    B = torch.randn(16, 6, 2, generator=generator, dtype=dtype)
    A, B = A.to(device), B.to(device)

    X = solver(A, B)

    assert torch.isfinite(X).all()
    # The unknown of the zero column is zero in the minimum-norm solution
    assert (X[:, 2] == 0).all()
    tolerance = 1e-3 if dtype == torch.float32 else 1e-9
    torch.testing.assert_close(
        X.double().cpu(), _reference_lstsq(A, B), rtol=tolerance, atol=tolerance
    )


def test_small_lstsq_solves_underdetermined_systems(device):
    """With fewer equations than unknowns the solution has minimum norm."""
    generator = torch.Generator().manual_seed(1)
    A = torch.randn(16, 2, 4, generator=generator, dtype=torch.float64).to(device)
    B = torch.randn(16, 2, 1, generator=generator, dtype=torch.float64).to(device)

    X = small_lstsq(A, B)

    torch.testing.assert_close(A @ X, B)
    torch.testing.assert_close(X.cpu(), _reference_lstsq(A, B))


@pytest.mark.parametrize("solver", [small_lstsq, batched_lstsq])
def test_lstsq_of_half_precision_keeps_dtype(solver, device):
    """Half-precision systems are solved in float32 and returned in float16."""
    generator = torch.Generator().manual_seed(2)
    A = torch.randn(8, 6, 2, generator=generator).to(device)
    B = torch.randn(8, 6, 1, generator=generator).to(device)

    X = solver(A.half(), B.half())

    assert X.dtype == torch.float16
    torch.testing.assert_close(
        X.float(), solver(A.half().float(), B.half().float()), rtol=1e-2, atol=1e-2
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("d", [2, 3, 4])
def test_lstsq_solver_matches_batched_lstsq(dtype, d, device):
    """``_lstsq_solver(A)(B)`` is ``batched_lstsq(A, B)`` for each right-hand side."""
    generator = torch.Generator().manual_seed(d)
    A = torch.randn(16, 6, d, generator=generator).to(device=device, dtype=dtype)
    solve = _lstsq_solver(A)

    for n_rhs in (1, 3):
        B = torch.randn(16, 6, n_rhs, generator=generator).to(
            device=device, dtype=dtype
        )
        assert torch.equal(solve(B), batched_lstsq(A, B))


def test_lstsq_supports_autograd(device):
    """Gradients flow to both the matrices and the right-hand sides."""
    generator = torch.Generator().manual_seed(3)
    A = torch.randn(4, 6, 3, generator=generator, dtype=torch.float64).to(device)
    B = torch.randn(4, 6, 2, generator=generator, dtype=torch.float64).to(device)
    A.requires_grad_(True)
    B.requires_grad_(True)

    small_lstsq(A, B).sum().backward()

    assert torch.isfinite(A.grad).all()
    assert torch.isfinite(B.grad).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("d", [1, 2, 3])
def test_segment_lstsq_solver_matches_batched_lstsq(dtype, d, device):
    """Systems stored as consecutive row segments solve like the batched ones."""
    generator = torch.Generator().manual_seed(d)
    counts = [6, 4, 0, 9]  # rows per system; an empty system gives zero
    offsets = torch.tensor([0, 6, 10, 10, 19], device=device)
    A = torch.randn(sum(counts), d, generator=generator).to(device=device, dtype=dtype)
    B = torch.randn(sum(counts), 2, generator=generator).to(device=device, dtype=dtype)

    X = _segment_lstsq_solver(A, offsets)(B)

    assert X.shape == (len(counts), d, 2)
    assert X.dtype == dtype
    tolerance = 2e-2 if dtype == torch.float16 else 1e-4
    for s, count in enumerate(counts):
        rows = slice(int(offsets[s]), int(offsets[s + 1]))
        if count == 0:
            assert (X[s] == 0).all()
            continue
        torch.testing.assert_close(
            X[s].float(),
            batched_lstsq(A[rows].float(), B[rows].float()),
            rtol=tolerance,
            atol=tolerance,
        )


def test_segment_lstsq_solver_supports_autograd(device):
    """Gradients flow through the segment sums to the right-hand sides."""
    generator = torch.Generator().manual_seed(4)
    offsets = torch.tensor([0, 5, 12], device=device)
    A = torch.randn(12, 2, generator=generator).to(device)
    B = torch.randn(12, 1, generator=generator).to(device).requires_grad_(True)

    _segment_lstsq_solver(A, offsets)(B).sum().backward()

    assert torch.isfinite(B.grad).all()
    assert (B.grad != 0).any()


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_best_base_first_of_edges_and_triangles(dtype, device):
    """Edges are returned as they are; a triangle starts opposite its longest edge."""
    edges = torch.tensor([[[0.0, 0.0], [3.0, 4.0]]], dtype=dtype, device=device)
    rotated, base = best_base_first(edges)
    assert torch.equal(rotated, edges)
    assert base.tolist() == [0]

    # The longest edge joins vertices 1 and 2, so vertex 0 is the base
    triangle = torch.tensor(
        [[[0.0, 0.0], [1.0, 0.0], [-1.0, 0.5]]], dtype=dtype, device=device
    )
    for shift in range(3):
        rotated, base = best_base_first(triangle.roll(shift, dims=1))
        assert torch.equal(rotated[0, 0], triangle[0, 0])
        assert base.tolist() == [shift]
