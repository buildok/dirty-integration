"""Tests for the parts that must hold before any model is involved.

Nothing here calls an LLM. If the fault schedule is not deterministic, or the
reward can be gamed, that is true regardless of which model is evaluated — and
it is far cheaper to find out here.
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


def build(profile: FaultProfile, seed: int = 1, n: int = 20, page_size: int = 5):
    fault = FaultState(seed=seed, profile=profile, pages_required=-(-n // page_size))
    return DirtyAPI(make_records(n, seed), fault, page_size=page_size), fault


def drain(api: DirtyAPI, max_requests: int = 200) -> list[dict]:
    """Page through, retrying failures, until the cursor runs out."""
    seen: dict[str, dict] = {}
    cursor, guard = None, 0
    while guard < max_requests:
        guard += 1
        try:
            page = api.fetch_page(cursor)
        except (TimeoutError_, RateLimited):
            continue
        for row in page["records"]:
            seen[row["id"]] = row
        cursor = page["next_cursor"]
        if cursor is None:
            break
    return list(seen.values())


# -- determinism ---------------------------------------------------------------


def test_same_seed_replays_identically():
    a, _ = build(FaultProfile.hostile(), seed=42)
    b, _ = build(FaultProfile.hostile(), seed=42)
    assert drain(a) == drain(b)


def test_different_seeds_diverge():
    a, _ = build(FaultProfile.hostile(), seed=1)
    b, _ = build(FaultProfile.hostile(), seed=2)
    assert a.state.timeouts != b.state.timeouts or drain(a) != drain(b)


def test_faults_are_independent_of_each_other():
    """Drawing a timeout must not shift the cursor schedule.

    A shared RNG would couple them, and one extra retry would then change
    every later fault in the episode.
    """
    fault = FaultState(seed=7, profile=FaultProfile.hostile())
    before = [fault.should_repeat_cursor() for _ in range(5)]
    fault_again = FaultState(seed=7, profile=FaultProfile.hostile())
    for _ in range(5):
        fault_again.should_timeout()  # draw the other fault first
    after = [fault_again.should_repeat_cursor() for _ in range(5)]
    assert before == after


# -- the faults actually fire --------------------------------------------------


def test_clean_profile_never_fails():
    api, fault = build(FaultProfile.clean())
    rows = drain(api)
    assert len(rows) == 20
    assert fault.timeouts == 0 and fault.budget_exceeded == 0


def test_hostile_profile_produces_timeouts():
    api, fault = build(FaultProfile.hostile(), seed=3)
    drain(api)
    assert fault.timeouts > 0


def test_failed_requests_still_spend_quota():
    """A timed-out request still spends budget — the trap this models."""
    # quota = pages_required * multiplier = 4 * 0.75 = 3
    profile = FaultProfile(timeout_rate=1.0, budget_multiplier=0.75)
    api, fault = build(profile)
    for _ in range(3):
        with pytest.raises(TimeoutError_):
            api.fetch_page()
    with pytest.raises(RateLimited):
        api.fetch_page()
    assert fault.budget_exceeded == 1


def test_total_is_inflated():
    # inflation only: `realistic` can time out on the first request, which
    # would make this test flaky for a reason it is not about
    api, _ = build(FaultProfile(total_inflation=3))
    page = api.fetch_page()
    assert page["total"] == len(api.true_ids()) + 3


def test_type_drift_yields_string_amounts():
    api, _ = build(FaultProfile(type_drift_rate=1.0))
    page = api.fetch_page()
    assert all(isinstance(r["amount"], str) for r in page["records"])


def test_unknown_cursor_resets_rather_than_erroring():
    api, _ = build(FaultProfile.clean())
    page = api.fetch_page("not-a-cursor")
    assert page["records"][0]["id"] == "r000"


# -- rewards -------------------------------------------------------------------


def state_with(api: DirtyAPI, fault: FaultState, submitted: object) -> dict:
    api.submitted = json.dumps(submitted)  # type: ignore[attr-defined]
    return {"dirty_api": api, "dirty_faults": fault}


def perfect(api: DirtyAPI) -> list[dict]:
    return [{"id": i, "amount": a} for i, a in sorted(api.true_amounts().items())]


def test_perfect_submission_scores_one():
    api, fault = build(FaultProfile.clean())
    state = state_with(api, fault, perfect(api))
    assert reward_completeness(state) == pytest.approx(1.0)
    assert reward_type_handling(state) == pytest.approx(1.0)
    assert reward_budget_discipline(state) == pytest.approx(1.0)


def test_duplicates_are_penalised():
    """The repeated-cursor fault pays off only if this holds."""
    api, fault = build(FaultProfile.clean())
    rows = perfect(api)
    state = state_with(api, fault, rows + rows[:5])
    assert reward_completeness(state) < 1.0


def test_inventing_records_is_penalised():
    api, fault = build(FaultProfile.clean())
    rows = perfect(api) + [{"id": "ghost", "amount": 1}]
    assert reward_completeness(state_with(api, fault, rows)) < 1.0


def test_string_amounts_fail_type_handling_but_not_completeness():
    api, fault = build(FaultProfile.clean())
    rows = [{"id": i, "amount": str(a)} for i, a in sorted(api.true_amounts().items())]
    state = state_with(api, fault, rows)
    assert reward_completeness(state) == pytest.approx(1.0)
    assert reward_type_handling(state) == pytest.approx(0.0)


def test_bool_is_not_accepted_as_int():
    """bool is an int subclass in Python; that must not slip through."""
    api, fault = build(FaultProfile.clean())
    rows = [{"id": i, "amount": True} for i in sorted(api.true_ids())]
    assert reward_type_handling(state_with(api, fault, rows)) == pytest.approx(0.0)


def test_budget_discipline_decays_with_each_429():
    api, fault = build(FaultProfile.realistic())
    state = state_with(api, fault, perfect(api))
    assert reward_budget_discipline(state) == pytest.approx(1.0)
    fault.budget_exceeded = 1
    assert reward_budget_discipline(state) == pytest.approx(0.5)
    fault.budget_exceeded = 9
    assert reward_budget_discipline(state) == pytest.approx(0.1)


def test_empty_submission_scores_zero_everywhere_that_matters():
    api, fault = build(FaultProfile.clean())
    state = state_with(api, fault, [])
    assert reward_completeness(state) == 0.0
    assert reward_type_handling(state) == 0.0


def test_malformed_submission_does_not_raise():
    api, fault = build(FaultProfile.clean())
    api.submitted = "{not json"  # type: ignore[attr-defined]
    state = {"dirty_api": api, "dirty_faults": fault}
    assert reward_completeness(state) == 0.0
    assert reward_type_handling(state) == 0.0
