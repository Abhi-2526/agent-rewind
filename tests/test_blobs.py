"""Blob externalization (trace format v2): large payloads live as
content-addressed files next to the trace, replay identity is unchanged, and
every failure mode is loud.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

import rewind
from rewind.trace import BLOB_KEY, Trace, blob_dir_for, from_jsonable, to_jsonable

BIG = "x" * 100_000  # one "image": far above the test threshold
PNGISH = b"\x89PNG\r\n\x1a\n" + os.urandom(64) * 1_000  # non-UTF8 binary blob


def _blob_files(path):
    d = blob_dir_for(path)
    return sorted(p.name for p in d.iterdir() if not p.name.startswith(".")) if d.is_dir() else []


def test_round_trip_identity_and_strict_replay(trace_path):
    """Externalized payloads replay byte/char-identical, under STRICT matching:
    the fingerprint is computed over full content on both sides."""

    @rewind.llm(name="vision")
    def vision(prompt, image):
        return {"answer": "a cat", "thumbnail": PNGISH}

    with rewind.record(trace_path, externalize=1_000):
        recorded = vision(prompt="what is this?", image=BIG)

    # On disk: the big leaves are markers, not content.
    raw = trace_path.read_text()
    assert BIG not in raw
    assert BLOB_KEY in raw
    assert len(raw) < 20_000

    with rewind.replay(trace_path):  # strict
        replayed = vision(prompt="what is this?", image=BIG)
    assert replayed == recorded
    assert replayed["thumbnail"] == PNGISH  # bytes revive byte-exact
    assert isinstance(replayed["thumbnail"], bytes)


def test_repeated_image_is_stored_once(trace_path):
    """The content-addressed point: N turns re-sending one image = ONE blob."""

    @rewind.llm(name="chat")
    def chat(turn, image):
        return f"answer-{turn}"

    with rewind.record(trace_path, externalize=1_000):
        for turn in range(10):
            chat(turn=turn, image=BIG)

    blobs = _blob_files(trace_path)
    assert len(blobs) == 1, f"expected 1 deduped blob, got {len(blobs)}"
    assert trace_path.stat().st_size < 20_000  # 10 events of markers, not 1 MB
    assert (blob_dir_for(trace_path) / blobs[0]).read_bytes() == BIG.encode()

    with rewind.replay(trace_path, require_full_consumption=True):
        for turn in range(10):
            assert chat(turn=turn, image=BIG) == f"answer-{turn}"


def test_plain_recordings_stay_v1_and_externalized_are_v2(trace_path, tmp_path):
    @rewind.tool(name="t")
    def t():
        return "ok"

    with rewind.record(trace_path):
        t()
    assert json.loads(trace_path.read_text().splitlines()[0])["rewind_format"] == 1

    p2 = tmp_path / "v2.rewind"
    with rewind.record(p2, externalize=1_000):
        t()
    header = json.loads(p2.read_text().splitlines()[0])
    assert header["rewind_format"] == 2
    assert header["blobs"] == {"threshold": 1_000}
    # a v2 trace loads fine in THIS rewind
    assert len(Trace.load(p2)) == 1


def test_redactor_sees_full_content_before_externalization(trace_path):
    """Redaction runs on the real payload; only the scrubbed result is
    externalized -- the secret must appear in NO blob and NO event line."""
    seen = {}

    def scrub(payload):
        if isinstance(payload, dict):
            return {k: scrub(v) for k, v in payload.items()}
        if isinstance(payload, list):
            return [scrub(v) for v in payload]
        if isinstance(payload, str) and "SECRET" in payload:
            seen["full"] = len(payload)
            return payload.replace("SECRET", "<redacted>")
        return payload

    big_with_secret = ("data " * 5_000) + "SECRET" + ("data " * 5_000)

    @rewind.llm(name="m")
    def m(doc):
        return "ok"

    with rewind.record(trace_path, redact=scrub, externalize=1_000):
        m(doc=big_with_secret)

    assert seen["full"] == len(big_with_secret)  # redactor saw the real thing
    assert "SECRET" not in trace_path.read_text()
    for name in _blob_files(trace_path):
        assert b"SECRET" not in (blob_dir_for(trace_path) / name).read_bytes()


def test_user_dict_shaped_like_blob_marker_round_trips(trace_path):
    """Sentinel-collision guarantee extends to the new marker: a USER value of
    exactly {'__rewind_blob__': {...}} must come back verbatim, not be
    'revived' from a nonexistent blob."""
    payload = {BLOB_KEY: {"sha256": "deadbeef", "kind": "str", "bytes": 4}}

    @rewind.tool(name="t")
    def t():
        return payload

    with rewind.record(trace_path, externalize=1_000):
        recorded = t()
    with rewind.replay(trace_path):
        replayed = t()
    assert replayed == recorded == payload


def test_missing_blob_dir_is_a_loud_error(trace_path, tmp_path):
    @rewind.llm(name="m")
    def m(image):
        return {"big": BIG}

    with rewind.record(trace_path, externalize=1_000):
        m(image="small")

    # Simulate the classic mistake: the .rewind file was copied, the .blobs
    # directory was not.
    moved = tmp_path / "moved.rewind"
    moved.write_text(trace_path.read_text())
    with pytest.raises(rewind.TraceFormatError, match="missing blob"):
        with rewind.replay(moved):
            m(image="small")


def test_fork_save_as_copies_blobs_and_is_self_contained(trace_path, tmp_path):
    @rewind.llm(name="m")
    def m(turn, image):
        return f"live-answer-{turn}"

    with rewind.record(trace_path, externalize=1_000):
        m(turn=0, image=BIG)
        m(turn=1, image=BIG)

    forked = tmp_path / "sub" / "forked.rewind"
    with rewind.fork(trace_path, at=1, save_as=forked) as session:
        assert m(turn=0, image=BIG) == "live-answer-0"  # served from prefix
        out = m(turn=99, image=BIG)  # live suffix, externalized into new dir
    assert out == "live-answer-99"
    assert len(session.new_events) == 1

    # Fork header stays v2; its blob dir contains the (single, deduped) blob.
    header = json.loads(forked.read_text().splitlines()[0])
    assert header["rewind_format"] == 2 and header["blobs"]["threshold"] == 1_000
    assert len(_blob_files(forked)) == 1

    # Self-contained: replay the fork with the PARENT (and its blobs) deleted.
    os.remove(trace_path)
    import shutil

    shutil.rmtree(blob_dir_for(trace_path))
    with rewind.replay(forked, require_full_consumption=True):
        assert m(turn=0, image=BIG) == "live-answer-0"
        assert m(turn=99, image=BIG) == "live-answer-99"


def test_dump_copies_referenced_blobs(trace_path, tmp_path):
    @rewind.tool(name="t")
    def t(image):
        return "ok"

    with rewind.record(trace_path, externalize=1_000):
        t(image=BIG)

    dest = tmp_path / "copy" / "copy.rewind"
    dest.parent.mkdir()
    Trace.load(trace_path).dump(dest)
    assert _blob_files(dest) == _blob_files(trace_path)
    with rewind.replay(dest):
        t(image=BIG)


def test_streamed_chunks_externalize_and_replay(trace_path):
    """Big streamed payloads (audio deltas) go through the same pass."""
    from rewind.integrations import RecordingStream, ReplayStream, _stream_step
    from rewind.session import stream_intercept
    from rewind.trace import STREAM_KEY

    big_chunk = "audio-" + ("y" * 50_000)

    with rewind.record(trace_path, externalize=1_000):
        tag, rec = stream_intercept("llm", "prov.stream", {"kwargs": {"model": "m"}})
        for _ in RecordingStream(iter([big_chunk, "tiny"]), rec, lambda c: c):
            pass
    assert big_chunk not in trace_path.read_text()

    with rewind.replay(trace_path):
        tag, payload = stream_intercept("llm", "prov.stream", {"kwargs": {"model": "m"}})
        assert tag == "replay"
        chunks = list(ReplayStream(payload[STREAM_KEY], step=_stream_step(payload)))
    assert chunks == [big_chunk, "tiny"]  # blob revived before serving


def test_externalize_rejects_non_positive_threshold(trace_path):
    with pytest.raises(ValueError, match="positive"):
        with rewind.record(trace_path, externalize=0):
            pass


def test_externalized_fingerprints_stable_across_processes(tmp_path):
    """Record in one process, strict-replay in another with a different hash
    seed: externalization must not perturb the fingerprint (it is computed
    over the full content before blobs leave the line)."""
    driver = tmp_path / "driver.py"
    driver.write_text(textwrap.dedent(
        """
        import sys
        import rewind

        mode, path = sys.argv[1], sys.argv[2]
        BIG = "z" * 50_000

        @rewind.llm(name="m")
        def m(image, tags):
            assert mode == "record", "live call during replay!"
            return {"echo": BIG}

        if mode == "record":
            with rewind.record(path, externalize=1_000):
                m(image=BIG, tags={"vision", "urgent"})
            print("record OK")
        else:
            with rewind.replay(path, require_full_consumption=True):
                out = m(image=BIG, tags={"vision", "urgent"})
            assert out["echo"] == BIG
            print("replay OK")
        """
    ))
    path = tmp_path / "x.rewind"

    def run(mode, seed):
        proc = subprocess.run(
            [sys.executable, str(driver), mode, str(path)],
            capture_output=True, text=True, timeout=120,
            env={**os.environ, "PYTHONHASHSEED": seed},
        )
        assert proc.returncode == 0, f"{mode}: {proc.stdout}\n{proc.stderr}"
        return proc.stdout

    assert "record OK" in run("record", "1")
    assert "replay OK" in run("replay", "42")


def test_externalize_walk_preserves_escaped_user_markers():
    """Unit guard for the subtle case: inside an _ESCAPE_KEY wrapper, the user
    dict's own marker shape must never be reinterpreted as a rewind marker --
    but big string VALUES inside it still externalize and revive correctly."""
    from rewind.trace import externalize_blobs

    user_value = {"__bytes_utf8__": BIG}  # a USER dict, not a rewind marker
    canonical = to_jsonable({"payload": user_value})
    import pathlib
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        blob_dir = pathlib.Path(d)
        ext = externalize_blobs(canonical, blob_dir, threshold=1_000)
        revived = from_jsonable(
            ext, blobs=lambda sha: (blob_dir / sha).read_bytes()
        )
    assert revived == {"payload": {"__bytes_utf8__": BIG}}
    assert isinstance(revived["payload"]["__bytes_utf8__"], str)  # NOT bytes
