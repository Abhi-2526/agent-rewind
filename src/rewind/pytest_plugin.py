"""pytest plugin: golden-trace tests for agents.

    @pytest.mark.rewind_trace("traces/flight.rewind")
    def test_flight(rewind_session):
        result = run_agent("find me a flight")
        assert "SFO" in result["final"]

Default run: the trace replays offline -- strict matching, no API key, $0.
`pytest --rewind-record`: marked tests run LIVE and (re-)record their
golden traces. The cassette workflow, one flag.

Relative trace paths resolve against the test file's directory, so golden
traces live next to the tests that own them.

This module is loaded by pytest via the `pytest11` entry point and is the
only place rewind imports pytest -- the core package stays zero-dependency.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest

from .session import Session, record, replay


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("rewind")
    group.addoption(
        "--rewind-record",
        action="store_true",
        default=False,
        help="run rewind_trace-marked tests live and (re-)record their golden traces",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "rewind_trace(path, match='strict'): replay this recorded trace during "
        "the test, or record it live under --rewind-record",
    )


@pytest.fixture
def rewind_session(request: pytest.FixtureRequest) -> Iterator[Session]:
    """The active record/replay session for a rewind_trace-marked test."""
    marker = request.node.get_closest_marker("rewind_trace")
    if marker is None or not marker.args:
        pytest.fail(
            "rewind_session requires @pytest.mark.rewind_trace('<trace path>')"
        )
    path = Path(marker.args[0])
    if not path.is_absolute():
        path = Path(request.node.path).parent / path

    if request.config.getoption("--rewind-record"):
        with record(path, meta={"pytest": request.node.nodeid}) as session:
            yield session
    else:
        with replay(path, match=marker.kwargs.get("match", "strict")) as session:
            yield session
