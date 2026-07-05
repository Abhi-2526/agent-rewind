"""Time-travel debugging: change an input mid-run and watch the cascade.

A 12-step pipeline agent (memory read, planning, 3 fetches, 3 analyses,
aggregation, drafting, spellcheck, final report) is recorded once. Then:

1. replay          -- byte-identical, zero live calls
2. fork at step 5  -- swap the analyst's tone; steps 0-4 come from the
                      trace (fetches do NOT re-run), 5+ recompute live;
                      `diff` pinpoints the cascade
3. fork at step 11 -- change only the report header; 11 of 12 steps reused
4. tamper a replay -- how rewind *checks* each call: strict matching
                      raises DivergenceError on a changed input; fuzzy
                      matching absorbs small edits with a warning

Everything is deterministic and offline ($0).
"""

from __future__ import annotations

import os
import warnings
from collections import Counter

import rewind

LIVE = Counter()  # which functions actually executed (vs served from trace)

# ----------------------------------------------------------------------------
# The agent: 12 steps across all three event kinds.
# ----------------------------------------------------------------------------

SALES = {
    "north": [40, 55, 62],
    "south": [21, 18, 25],
    "east": [70, 66, 90],
}


@rewind.memory
def load_profile(user: str) -> dict:
    LIVE["load_profile"] += 1
    return {"user": user, "regions": ["north", "south", "east"], "quarter": "Q2"}


@rewind.llm
def plan(task: str, regions: list[str]) -> str:
    LIVE["plan"] += 1
    return f"1) fetch {', '.join(regions)} 2) analyze each 3) aggregate 4) report"


@rewind.tool
def fetch_sales(region: str) -> list[int]:
    LIVE["fetch_sales"] += 1
    return SALES[region]


@rewind.llm
def analyze(region: str, numbers: list[int], tone: str) -> str:
    LIVE["analyze"] += 1
    total, trend = sum(numbers), ("up" if numbers[-1] > numbers[0] else "down")
    if tone == "optimistic":
        verdict = "strong momentum" if trend == "up" else "poised to recover"
    else:
        verdict = "gains may not hold" if trend == "up" else "in decline"
    return f"{region}: total={total}, trend={trend} -- {verdict}"


@rewind.tool
def aggregate(analyses: list[str]) -> dict:
    LIVE["aggregate"] += 1
    totals = [int(a.split("total=")[1].split(",")[0]) for a in analyses]
    return {"grand_total": sum(totals), "regions": len(totals)}


@rewind.llm
def draft(agg: dict, analyses: list[str], tone: str) -> str:
    LIVE["draft"] += 1
    mood = "Outlook is positive." if tone == "optimistic" else "Caution is advised."
    return f"Grand total {agg['grand_total']} across {agg['regions']} regions. " + " ".join(
        analyses
    ) + f" {mood}"


@rewind.tool
def spellcheck(text: str) -> str:
    LIVE["spellcheck"] += 1
    return text.replace("  ", " ")


@rewind.llm
def finalize(body: str, header: str) -> str:
    LIVE["finalize"] += 1
    return f"[{header}] {body} ({len(body.split())} words)"


def run_pipeline(task: str, tone: str = "optimistic", header: str = "Q2 REPORT") -> str:
    profile = load_profile("abhinav")  # step 0   memory
    plan(task, profile["regions"])  # step 1   llm
    data = {r: fetch_sales(r) for r in profile["regions"]}  # steps 2-4 tool
    analyses = [analyze(r, n, tone) for r, n in data.items()]  # steps 5-7 llm
    agg = aggregate(analyses)  # step 8   tool
    body = draft(agg, analyses, tone)  # step 9   llm
    body = spellcheck(body)  # step 10  tool
    return finalize(body, header)  # step 11  llm


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    base = os.path.join(here, "pipeline_base.rewind")
    fork5 = os.path.join(here, "pipeline_fork5.rewind")
    task = "Summarize Q2 sales across all regions for the exec team"

    print("== 1. record: 12-step pipeline, live ==")
    with rewind.record(base, meta={"task": task}):
        baseline = run_pipeline(task)
    print("  ", baseline)
    print(f"   events recorded: {len(rewind.Trace.load(base).events)}")

    LIVE.clear()
    print("\n== 2. replay: same code, zero live calls ==")
    with rewind.replay(base):
        replayed = run_pipeline(task)
    assert replayed == baseline and sum(LIVE.values()) == 0
    print(f"   identical output, live executions: {dict(LIVE) or 'none'}")

    LIVE.clear()
    print("\n== 3. fork at step 5: what if the analyst were pessimistic? ==")
    with rewind.fork(base, at=5, save_as=fork5):
        whatif = run_pipeline(task, tone="pessimistic")
    print("  ", whatif)
    print(f"   live executions: {dict(LIVE)}  (fetches served from history)")
    assert LIVE["fetch_sales"] == 0 and LIVE["analyze"] == 3
    assert whatif != baseline

    print("\n   diff baseline vs fork (first divergence + cascade):")
    d = rewind.diff_traces(rewind.Trace.load(base), rewind.Trace.load(fork5))
    for line in rewind.render_text(d).splitlines():
        print("   " + line)

    LIVE.clear()
    print("\n== 4. fork at step 11: change ONLY the header ==")
    with rewind.fork(base, at=11):
        retitled = run_pipeline(task, header="URGENT: EXEC BRIEFING")
    print("  ", retitled)
    print(f"   live executions: {dict(LIVE)}  (11 of 12 steps reused)")
    assert sum(LIVE.values()) == 1 and LIVE["finalize"] == 1

    print("\n== 5. how each call is checked: tamper with a replayed input ==")
    try:
        with warnings.catch_warnings():
            # the aborted run leaves events unconsumed; that warning is expected
            warnings.simplefilter("ignore", rewind.UnconsumedEventsWarning)
            with rewind.replay(base):  # strict: fingerprint must match exactly
                run_pipeline(task + " ASAP")
    except rewind.DivergenceError as e:
        print(f"   strict: DivergenceError at step {e.step} -- input change caught")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with rewind.replay(base, match="fuzzy"):  # fuzzy: similarity >= 0.6
            fuzzy_out = run_pipeline(task + " ASAP")
    n_fuzzy = sum(1 for w in caught if issubclass(w.category, rewind.FuzzyMatchWarning))
    print(f"   fuzzy: replay completed, {n_fuzzy} near-match warning(s)")
    assert fuzzy_out == baseline

    print("\ntime travel verified: history reused, interventions cascade, drift caught.")


if __name__ == "__main__":
    main()
