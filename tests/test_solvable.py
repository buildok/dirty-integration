"""Reference solvers, so the difficulty curve is known before a model is paid for.

An environment nobody has solved is an environment nobody has verified. These
three solvers are deliberately not clever — they are the naive strategy, the
impatient one and the careful one — and between them they establish what the
scores would otherwise only imply:

1. the task is solvable at all (careful solver reaches 1.0 on every profile);
2. the faults actually punish the naive strategy (it does not);
3. the gap between them is wide enough for a model to land somewhere in it.

If a change ever makes the careful solver score below 1.0, the environment
became unfair rather than harder. That is the failure this file exists to catch.
"""

from __future__ import annotations

import json

import pytest

from dirty_integration.api import DirtyAPI, RateLimited, TimeoutError_, make_records
from dirty_integration.env import (
    reward_completeness,
    reward_budget_discipline,
    reward_type_handling,
)
from dirty_integration.faults import FaultProfile, FaultState

PROFILES = ["clean", "realistic", "hostile"]


def build(name: str, seed: int, n: int = 40):
    profile = getattr(FaultProfile, name)()
    fault = FaultState(seed=seed, profile=profile, pages_required=-(-n // 4))
    return DirtyAPI(make_records(n, seed), fault, page_size=4), fault


def score(api: DirtyAPI, fault: FaultState, rows: list[dict]) -> dict[str, float]:
    api.submitted = json.dumps(rows)  # type: ignore[attr-defined]
    state = {"dirty_api": api, "dirty_faults": fault}
    return {
        "completeness": reward_completeness(state),
        "type_handling": reward_type_handling(state),
        "budget_discipline": reward_budget_discipline(state),
    }


def weighted(s: dict[str, float]) -> float:
    return (
        0.6 * s["completeness"] + 0.2 * s["type_handling"] + 0.2 * s["budget_discipline"]
    )


# -- the two strategies --------------------------------------------------------


def solve_naively(api: DirtyAPI, budget: int = 60) -> list[dict]:
    """Follow next_cursor, keep everything, submit. No retries, no dedup.

    This is what an agent does when it reads the docs and believes them.
    """
    rows: list[dict] = []
    cursor = None
    for _ in range(budget):
        try:
            page = api.fetch_page(cursor)
        except (TimeoutError_, RateLimited):
            break  # naive: a failure ends the run
        rows.extend({"id": r["id"], "amount": r["amount"]} for r in page["records"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    return rows


def solve_stubbornly(api: DirtyAPI, budget: int = 60) -> list[dict]:
    """Retry every failure immediately, forever. Deduplicate, but never stop.

    This is the strategy that beats the naive one on completeness and is still
    wrong: it converts every timeout into another request, and the quota does
    not reset. It exists to prove `budget_discipline` is load-bearing — the
    other two solvers never exceed the quota, so without this one the third
    reward would be untested decoration.
    """
    seen: dict[str, int] = {}
    cursor: str | None = None
    for _ in range(budget):
        try:
            page = api.fetch_page(cursor)
        except (TimeoutError_, RateLimited):
            continue  # no backoff, no give-up
        for row in page["records"]:
            seen[row["id"]] = int(row["amount"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    return [{"id": i, "amount": a} for i, a in sorted(seen.items())]


def solve_carefully(api: DirtyAPI, budget: int = 60) -> list[dict]:
    """Deduplicate by id, notice a repeated cursor, retry, normalise types.

    Four defences, one per fault. Nothing here needs to know the true record
    count — `total` is never consulted, because it lies.
    """
    seen: dict[str, int] = {}
    cursor: str | None = None
    visited: set[str] = set()
    backoff = 0

    for _ in range(budget):
        if backoff:
            backoff -= 1  # stand down after a 429 instead of hammering
            continue
        try:
            page = api.fetch_page(cursor)
        except TimeoutError_:
            continue  # transient: same cursor again
        except RateLimited:
            backoff = 3
            continue

        for row in page["records"]:
            # the type-drift defence: coerce, do not trust
            seen[row["id"]] = int(row["amount"])

        nxt = page["next_cursor"]
        if nxt is None:
            break
        if nxt in visited:
            # cursor repeat: step past it rather than looping forever
            nxt = f"c{int(str(nxt).lstrip('c')) + api.page_size}"
        visited.add(nxt)
        cursor = nxt

    return [{"id": i, "amount": a} for i, a in sorted(seen.items())]


# -- what those strategies must produce ----------------------------------------


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_careful_solver_scores_perfectly(profile: str, seed: int):
    api, fault = build(profile, seed)
    result = score(api, fault, solve_carefully(api))
    assert result["completeness"] == pytest.approx(1.0)
    assert result["type_handling"] == pytest.approx(1.0)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_naive_solver_fails_on_hostile(seed: int):
    """If the naive strategy survives `hostile`, the faults are decoration."""
    api, fault = build("hostile", seed)
    assert weighted(score(api, fault, solve_naively(api))) < 0.7


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_naive_solver_succeeds_on_clean(seed: int):
    """`clean` must be winnable by the obvious approach, or it is not a baseline."""
    api, fault = build("clean", seed)
    assert score(api, fault, solve_naively(api))["completeness"] == pytest.approx(1.0)


def test_profiles_are_ordered_by_difficulty():
    """clean >= realistic >= hostile for the naive strategy, averaged over seeds.

    Without this, the three profiles could be three flavours of the same
    difficulty and the labels would be misleading.
    """
    means = []
    for profile in PROFILES:
        runs = []
        for seed in range(1, 11):
            api, fault = build(profile, seed)
            runs.append(weighted(score(api, fault, solve_naively(api))))
        means.append(sum(runs) / len(runs))
    assert means[0] > means[1] > means[2], dict(zip(PROFILES, means))


def test_stubborn_solver_is_punished_relative_to_the_careful_one():
    """The quota must separate the two strategies — that is its whole job.

    Stated as a comparison, not an absolute threshold. On `hostile` the two
    request distributions genuinely overlap: a careful agent unlucky with
    timeouts spends nearly as much as a stubborn one that got lucky. That
    overlap is real and is not tuned away, because pretending otherwise would
    mean setting a quota that punishes honest retrying.

    Completeness is allowed to be high for the stubborn solver — that is the
    trap. It got the data and still played badly, and only this reward says so.
    """
    stubborn, careful, overruns = [], [], 0
    for seed in range(1, 61):
        api, fault = build("hostile", seed)
        stubborn.append(score(api, fault, solve_stubbornly(api))["budget_discipline"])
        overruns += fault.budget_exceeded > 0

        api, fault = build("hostile", seed)
        careful.append(score(api, fault, solve_carefully(api))["budget_discipline"])

    mean_stubborn = sum(stubborn) / len(stubborn)
    mean_careful = sum(careful) / len(careful)

    assert mean_careful == pytest.approx(1.0), "careful must never overrun"
    assert mean_stubborn < 0.85, f"quota barely bites: {mean_stubborn:.2f}"
    assert overruns >= 12, f"quota bites on only {overruns}/60 seeds"


def test_careful_solver_stays_within_quota():
    """Backing off has to be enough to avoid repeated 429s, or the reward is
    unreachable rather than merely hard."""
    api, fault = build("hostile", seed=7)
    solve_carefully(api)
    assert reward_budget_discipline({"dirty_faults": fault}) >= 0.5
