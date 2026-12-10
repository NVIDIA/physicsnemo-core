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
"""Tests for the console loggers of ``physicsnemo.utils.logging.console``."""

import logging
from types import SimpleNamespace

import pytest

from physicsnemo.utils.logging.console import PythonLogger, RankZeroLoggingWrapper


@pytest.fixture
def logger(request):
    """A ``PythonLogger`` with its own name, cleaned up after the test."""
    python_logger = PythonLogger(f"test_console_logger.{request.node.name}")
    python_logger.logger.setLevel(logging.DEBUG)
    yield python_logger
    for handler in list(python_logger.logger.handlers):
        handler.close()
        python_logger.logger.removeHandler(handler)


def test_python_logger_levels(logger, caplog):
    """Each method logs its message at the matching level."""
    with caplog.at_level(logging.DEBUG, logger=logger.logger.name):
        logger.log("plain")
        logger.info("information")
        logger.success("done")
        logger.warning("careful")
        logger.error("broken")

    levels = [record.levelno for record in caplog.records]
    assert levels == [
        logging.INFO,
        logging.INFO,
        logging.INFO,
        logging.WARNING,
        logging.ERROR,
    ]
    for record, text in zip(
        caplog.records, ["plain", "information", "done", "careful", "broken"]
    ):
        assert text in record.getMessage()


def test_python_logger_forwards_to_the_standard_logger(logger):
    """Attributes that ``PythonLogger`` lacks come from ``logging.Logger``."""
    assert logger.name == logger.logger.name
    assert logger.isEnabledFor(logging.DEBUG)


def test_python_logger_file_logging_replaces_the_file(logger, tmp_path):
    """File logging starts from an empty file and writes formatted records."""
    log_file = tmp_path / "launch.log"
    log_file.write_text("stale contents\n")

    logger.file_logging(str(log_file))
    logger.log("to the file")
    for handler in logger.logger.handlers:
        handler.flush()

    contents = log_file.read_text()
    assert "stale contents" not in contents
    assert "to the file" in contents
    assert logger.logger.name in contents


@pytest.mark.parametrize("rank, expected", [(0, ["hello"]), (1, [])])
def test_rank_zero_wrapper_only_calls_on_rank_zero(rank, expected):
    """Methods run on rank 0 only; other attributes pass through on every rank."""
    calls = []
    target = SimpleNamespace(record=calls.append, label="wrapped")
    wrapper = RankZeroLoggingWrapper(target, SimpleNamespace(rank=rank))

    result = wrapper.record("hello")

    assert result is None
    assert calls == expected
    assert wrapper.label == "wrapped"
