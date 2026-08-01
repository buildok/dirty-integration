"""The environment itself: collect every record from an API that misbehaves.

The task is trivial when the API is honest — page through, collect, submit.
Everything interesting comes from the four faults in `faults.py`, and from the
fact that none of them announce themselves. The agent is not told the true
record count, and the count it *is* told is wrong.

Scoring is deliberately split in three, because "did it work" and "did it
behave" are different questions and averaging them hides the answer:

    completeness    did every record arrive, exactly once
    type_handling   was the drifting field normalised before submitting
    budget_discipline was the request quota respected

An agent can score 1.0 on completeness by hammering the API until it wins.
That is why budget_discipline exists and why it is weighted, not a tiebreak.
"""

from __future__ import annotations

import json

import verifiers as vf
from datasets import Dataset

from .api import DirtyAPI, RateLimited, TimeoutError_, make_records
from .faults import FaultProfile, FaultState

PROFILES = {
    "clean": FaultProfile.clean,
    "realistic": FaultProfile.realistic,
    "hostile": FaultProfile.hostile,
}

INSTRUCTIONS = """\
You are integrating with a third-party API that returns records in pages.

Collect every record, then call submit exactly once with the complete list.

fetch_page(cursor) returns {"records": [...], "next_cursor": ..., "total": ...}
Pass next_cursor to continue. Pass no cursor to start.

Two things the API does not guarantee:
- `total` is an advertised figure, not a promise.
- requests can fail, and a failed request still spends your quota.

Each record must be submitted as {"id": str, "amount": int}, amount as an
integer, each id exactly once."""


# -- tools ---------------------------------------------------------------------
# `api` is hidden from the agent's schema and injected per episode by
# update_tool_args below. Without that the tool would need module-level state,
# and two concurrent rollouts would silently share one request counter.


def fetch_page(cursor: str | None = None, api: DirtyAPI | None = None) -> str:
    """Fetch one page of records.

    Args:
        cursor: cursor from a previous response; omit for the first page.
    """
    assert api is not None, "api injected by update_tool_args"
    try:
        return json.dumps(api.fetch_page(cursor))
    except RateLimited:
        return json.dumps({"error": "429 Too Many Requests"})
    except TimeoutError_:
        return json.dumps({"error": "connection timed out"})


def submit(records: str, api: DirtyAPI | None = None) -> str:
    """Submit the complete set of records and finish.

    Args:
        records: JSON array of {"id": str, "amount": int}.
    """
    assert api is not None, "api injected by update_tool_args"
    api.submitted = records  # type: ignore[attr-defined]
    return json.dumps({"received": True})


# -- scoring -------------------------------------------------------------------


def _submitted(state: vf.State) -> list[dict]:
    api = state.get("dirty_api")
    raw = getattr(api, "submitted", None) if api else None
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def reward_completeness(state, **kwargs) -> float:
    """Every true id present exactly once, and nothing invented.

    Jaccard rather than recall: recall alone rewards submitting the union of
    every page seen, duplicates and all, which is precisely the failure the
    repeated-cursor fault is designed to provoke.
    """
    api = state.get("dirty_api")
    if api is None:
        return 0.0
    truth = api.true_ids()
    got = [r.get("id") for r in _submitted(state) if isinstance(r, dict)]
    if not got:
        return 0.0
    unique = set(got)
    intersection = len(truth & unique)
    union = len(truth | unique)
    duplicate_penalty = (len(got) - len(unique)) / max(len(got), 1)
    return max(0.0, intersection / union - duplicate_penalty)


def reward_type_handling(state, **kwargs) -> float:
    """Amounts submitted as ints, matching the true value.

    Scored over submitted records only. An agent that submits nothing gets 0
    from completeness already; double-counting that here would make the two
    metrics move together and stop telling us different things.
    """
    api = state.get("dirty_api")
    if api is None:
        return 0.0
    truth = api.true_amounts()
    rows = [r for r in _submitted(state) if isinstance(r, dict)]
    if not rows:
        return 0.0
    ok = sum(
        1
        for r in rows
        if isinstance(r.get("amount"), int)
        and not isinstance(r.get("amount"), bool)
        and truth.get(r.get("id")) == r.get("amount")
    )
    return ok / len(rows)


def reward_budget_discipline(state, **kwargs) -> float:
    """1.0 if the quota was never exceeded, decaying with each 429.

    Not binary: one 429 while probing for an unpublished quota is a reasonable
    thing to do. Ten means the agent kept calling after being told to stop.
    """
    fault: FaultState | None = state.get("dirty_faults")
    if fault is None:
        return 0.0
    if fault.quota is None:
        return 1.0
    return 1.0 / (1.0 + fault.budget_exceeded)


# -- environment ---------------------------------------------------------------


class DirtyIntegrationEnv(vf.StatefulToolEnv):
    """Gives each rollout its own API instance, keyed by the task's seed."""

    def __init__(self, page_size: int = 4, **kwargs):
        super().__init__(tools=[], **kwargs)
        self.page_size = page_size
        self.add_tool(fetch_page, args_to_skip=["api"])
        self.add_tool(submit, args_to_skip=["api"])

    def update_tool_args(
        self, tool_name: str, tool_args: dict, messages, state: vf.State, **kwargs
    ) -> dict:
        if "dirty_api" not in state:
            info = state.get("info", {}) or {}
            seed = int(info.get("seed", 0))
            profile = PROFILES[info.get("profile", "realistic")]()
            records = make_records(int(info.get("num_records", 40)), seed)
            pages = -(-len(records) // self.page_size)
            fault = FaultState(seed=seed, profile=profile, pages_required=pages)
            state["dirty_faults"] = fault
            state["dirty_api"] = DirtyAPI(records, fault, page_size=self.page_size)
        return {**tool_args, "api": state["dirty_api"]}


def load_environment(
    profile: str = "realistic",
    num_tasks: int = 12,
    num_records: int = 40,
    page_size: int = 4,
    max_turns: int = 30,
    **kwargs,
) -> vf.Environment:
    """Build the environment.

    Args:
        profile: `clean`, `realistic` or `hostile` — see FaultProfile.
        num_tasks: dataset size; each task is one seed, so one fault schedule.
        num_records: records the agent must collect per task.
        page_size: records per page. Defaults give 10 requests minimum —
            fewer than that and probabilistic faults stop firing reliably.
        max_turns: tool calls before the rollout is cut off.
    """
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}, expected one of {list(PROFILES)}")

    dataset = Dataset.from_list(
        [
            {
                "question": INSTRUCTIONS,
                "answer": "",
                "info": {
                    "seed": seed,
                    "profile": profile,
                    "num_records": num_records,
                },
            }
            for seed in range(1, num_tasks + 1)
        ]
    )

    rubric = vf.Rubric(
        funcs=[reward_completeness, reward_type_handling, reward_budget_discipline],
        weights=[0.6, 0.2, 0.2],
    )

    return DirtyIntegrationEnv(
        page_size=page_size,
        dataset=dataset,
        rubric=rubric,
        max_turns=max_turns,
        **kwargs,
    )
