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
"""Tests for the tensor splitting and padding helpers of ``physicsnemo.distributed.utils``."""

import pytest
import torch

from physicsnemo.distributed.utils import (
    compute_split_shapes,
    get_memory_format,
    pad_helper,
    split_tensor_along_dim,
    truncate_helper,
)


@pytest.mark.parametrize(
    "size, num_chunks, expected",
    [
        (10, 1, [10]),
        (10, 2, [5, 5]),
        (10, 3, [4, 4, 2]),
        (10, 4, [3, 3, 3, 1]),
        # Rounding up would leave the last chunk empty, so it rounds down
        (9, 4, [2, 2, 2, 3]),
        (5, 4, [1, 1, 1, 2]),
    ],
)
def test_compute_split_shapes(size, num_chunks, expected):
    """The chunks are balanced, none is empty, and they add up to the size."""
    sections = compute_split_shapes(size, num_chunks)

    assert sections == expected
    assert sum(sections) == size


def test_get_memory_format():
    """A channels-last tensor is reported as such; others as contiguous."""
    x = torch.zeros(2, 3, 4, 5)

    assert get_memory_format(x) == torch.contiguous_format
    assert (
        get_memory_format(x.to(memory_format=torch.channels_last))
        == torch.channels_last
    )


@pytest.mark.parametrize("dim", [1, -1])
def test_pad_helper_zero_pads_at_the_end(dim):
    """Zero mode appends zeros along the last dimension and keeps the entries."""
    x = torch.arange(1.0, 13.0).reshape(3, 4)

    padded = pad_helper(x, dim, x.shape[dim] + 2)

    expected_shape = list(x.shape)
    expected_shape[dim] += 2
    assert list(padded.shape) == expected_shape
    kept = padded.narrow(dim, 0, x.shape[dim])
    added = padded.narrow(dim, x.shape[dim], 2)
    torch.testing.assert_close(kept, x)
    assert (added == 0).all()


def test_pad_helper_conjugate_mode_mirrors_the_spectrum():
    """Conj mode fills the padding with the mirrored complex conjugate."""
    x = torch.tensor([[1 + 1j, 2 + 2j, 3 + 3j, 4 + 4j]])

    padded = pad_helper(x, 1, 6, mode="conj")

    expected = torch.tensor([[1 + 1j, 2 + 2j, 3 + 3j, 4 + 4j, 3 - 3j, 2 - 2j]])
    torch.testing.assert_close(padded, expected)


def test_truncate_helper_keeps_the_memory_format():
    """Truncation keeps the leading entries and the memory format of the input."""
    x = torch.randn(2, 3, 4, 6).to(memory_format=torch.channels_last)

    truncated = truncate_helper(x, -1, 4)

    assert truncated.shape == (2, 3, 4, 4)
    torch.testing.assert_close(truncated, x[..., :4])
    assert truncated.is_contiguous(memory_format=torch.channels_last)


def test_split_tensor_along_dim():
    """The chunks follow ``compute_split_shapes`` and concatenate to the input."""
    x = torch.arange(20.0).reshape(2, 10)

    chunks = split_tensor_along_dim(x, 1, 3)

    assert [c.shape[1] for c in chunks] == [4, 4, 2]
    torch.testing.assert_close(torch.cat(chunks, dim=1), x)


def test_split_tensor_along_dim_rejects_bad_arguments():
    """A missing dimension or more chunks than entries raises ``ValueError``."""
    x = torch.zeros(2, 3)

    with pytest.raises(ValueError, match="cannot be split along"):
        split_tensor_along_dim(x, 2, 2)
    with pytest.raises(ValueError, match="Empty slices"):
        split_tensor_along_dim(x, 1, 4)
