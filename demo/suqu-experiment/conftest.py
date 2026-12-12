"""Root pytest configuration: `--slow` opts into the notebook tests."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--slow",
        action="store_true",
        default=False,
        help="also run the slow tests (deliverable notebooks)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--slow"):
        return
    skip = pytest.mark.skip(reason="slow test; pass --slow to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
