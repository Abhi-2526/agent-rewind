"""The committed end-to-end battery: real frameworks + real SDKs over
in-process mock transports, driven as subprocesses.

Each scenario under scenarios/ is a standalone script that records a live run
(against a scripted/poisonable local transport -- no network, no API key),
replays it offline, and asserts the outcome, exiting non-zero and omitting
"RESULT: PASS" on any regression. This runner parametrizes over them and
skips each one whose frameworks aren't installed -- so the file is a no-op on
a minimal install, a partial battery wherever some SDKs exist, and the full
18-scenario suite under a frameworks venv (openai-agents, langgraph,
pydantic-ai, litellm, mcp, langchain-groq, langchain-fireworks -- Mistral/
Cohere/Gemini are driven via pydantic-ai rather than LangChain: their
LangChain integrations either bypass the native SDK entirely
(langchain-mistralai) or weren't worth a second harness alongside
pydantic-ai's, which already constructs the real mistralai/cohere/
google-genai clients directly). The weekly sdk-canary workflow runs whatever
the latest SDKs support.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCEN_DIR = Path(__file__).parent / "scenarios"

# scenario -> modules that must be importable for it to run.
SCENARIOS = {
    "scen_agents_sdk": ("openai", "agents"),
    "scen_agents_streaming": ("openai", "agents"),
    "scen_claude": ("anthropic", "pydantic_ai"),
    "scen_cohere": ("cohere", "pydantic_ai"),
    "scen_complex": ("openai", "agents"),
    "scen_error_recovery": ("openai",),
    "scen_errors": ("anthropic", "langchain_openai", "pydantic_ai"),
    "scen_fireworks": ("fireworks", "langchain_fireworks", "langgraph"),
    "scen_gemini": ("google.genai", "pydantic_ai"),
    "scen_groq": ("groq", "langchain_groq", "langgraph"),
    "scen_langgraph": ("langgraph", "langchain_openai"),
    "scen_langgraph_structured": ("langchain_openai",),
    "scen_litellm": ("litellm", "openai"),
    "scen_mcp": ("mcp",),
    "scen_mistral": ("mistralai", "pydantic_ai"),
    "scen_pydantic_ai": ("openai", "pydantic_ai"),
    "scen_threadpool": ("openai",),
    "scen_volatile": ("openai",),
}


def _run_scenario(name: str, args: list[str], env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        [sys.executable, str(SCEN_DIR / f"{name}.py"), *args],
        cwd=SCEN_DIR,  # scenarios import their sibling mockllm/complex_agent
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    assert proc.returncode == 0, (
        f"{name} exited {proc.returncode}\n--- stdout ---\n{proc.stdout}"
        f"\n--- stderr ---\n{proc.stderr}"
    )
    assert "RESULT: PASS" in proc.stdout, (
        f"{name} did not report RESULT: PASS\n--- stdout ---\n{proc.stdout}"
        f"\n--- stderr ---\n{proc.stderr}"
    )
    return proc.stdout


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenario(name: str, tmp_path: Path) -> None:
    for mod in SCENARIOS[name]:
        pytest.importorskip(mod)
    _run_scenario(name, [str(tmp_path / f"{name}.rewind")])


def test_scenario_streaming_plus_pydantic_ai_surface(tmp_path: Path) -> None:
    """scen_streaming takes a second arg: a pydantic-ai trace for its
    accounting/fork surface check -- produce it first with scen_pydantic_ai."""
    for mod in ("openai", "pydantic_ai", "langchain_openai"):
        pytest.importorskip(mod)
    pydai = tmp_path / "pydai.rewind"
    _run_scenario("scen_pydantic_ai", [str(pydai)])
    _run_scenario("scen_streaming", [str(tmp_path / "stream.rewind"), str(pydai)])


def test_cross_process_record_then_replay_real_agents_sdk(tmp_path: Path) -> None:
    """The human-in-the-loop shape at full fidelity: process A records the
    complex Agents-SDK run; process B -- a fresh interpreter with a DIFFERENT
    hash seed -- replays it strictly against a poisoned server. Exercises
    cross-process fingerprint stability through a real framework, not a toy."""
    for mod in ("openai", "agents"):
        pytest.importorskip(mod)
    path = tmp_path / "xproc.rewind"

    def _xproc(mode: str, seed: str) -> str:
        env = {**os.environ, "PYTHONHASHSEED": seed}
        proc = subprocess.run(
            [sys.executable, str(SCEN_DIR / "xproc_complex.py"), mode, str(path)],
            cwd=SCEN_DIR, capture_output=True, text=True, timeout=180, env=env,
        )
        assert proc.returncode == 0, (
            f"xproc {mode} (seed {seed}) failed\n{proc.stdout}\n{proc.stderr}"
        )
        return proc.stdout

    out_record = _xproc("record", "1")
    assert "record OK" in out_record
    out_replay = _xproc("replay", "42")  # different process, different hashing
    assert "replay OK" in out_replay
    assert "livecalls=0" in out_replay
