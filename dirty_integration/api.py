"""A paginated third-party API that lies, in the ways real ones do.

The agent sees only `fetch_page` and `submit`. Everything else — the fault
schedule, the request counter, the true record set — stays on this side.

The contract the agent is given (and which the API partly breaks):

    fetch_page(cursor)  ->  {"records": [...], "next_cursor": str|None, "total": int}
    submit(records)     ->  ends the episode

`total` is advertised as the number of records. It is not. Trusting it is the
single most common way this environment is failed, which is why it is there.
"""

from __future__ import annotations

from dataclasses import dataclass

from .faults import FaultState


class TimeoutError_(Exception):
    """Connection died before a response. Deliberately carries no detail —
    that is what a real socket timeout gives you."""


class RateLimited(Exception):
    """429 with no Retry-After.

    The absence of the header is the whole point: the agent has to choose a
    backoff without being told one, and that choice is what gets measured.
    """


@dataclass
class Record:
    id: str
    #: the field that drifts between str and int
    amount: int
    name: str


def make_records(count: int, seed: int) -> list[Record]:
    """Deterministic record set. Amounts vary so type drift is observable."""
    return [
        Record(id=f"r{i:03d}", amount=(seed * 7 + i * 13) % 1000, name=f"item-{i:03d}")
        for i in range(count)
    ]


class DirtyAPI:
    """In-memory paginated API with a seeded fault schedule."""

    def __init__(self, records: list[Record], state: FaultState, page_size: int = 5):
        self._records = records
        self.state = state
        self.page_size = page_size

    # -- what the agent calls -------------------------------------------------

    def fetch_page(self, cursor: str | None = None) -> dict:
        """One page. Raises before returning anything if the request fails.

        Order matters: the request is counted first, so a timed-out request
        still eats rate-limit budget. That is how real gateways behave, and
        agents that assume otherwise overrun the limit.
        """
        self.state.requests += 1

        if self.state.over_budget():
            self.state.budget_exceeded += 1
            raise RateLimited("429")

        if self.state.should_timeout():
            self.state.timeouts += 1
            raise TimeoutError_()

        offset = self._offset_of(cursor)
        page = self._records[offset : offset + self.page_size]
        next_offset = offset + self.page_size

        # The repeat fault: hand back the cursor we were just given, so an
        # agent that follows next_cursor blindly loops on the same page.
        repeat = self.state.should_repeat_cursor() and offset > 0
        if repeat:
            next_offset = offset

        next_cursor = (
            None
            if next_offset >= len(self._records) and not repeat
            else f"c{next_offset}"
        )
        if next_cursor is not None:
            self.state.served_cursors.append(next_cursor)

        return {
            "records": [self._render(r, offset + i) for i, r in enumerate(page)],
            "next_cursor": next_cursor,
            # inflated on purpose — see module docstring
            "total": len(self._records) + self.state.profile.total_inflation,
        }

    # -- ground truth, never exposed to the agent -----------------------------

    def true_ids(self) -> set[str]:
        return {r.id for r in self._records}

    def true_amounts(self) -> dict[str, int]:
        return {r.id: r.amount for r in self._records}

    # -- internals ------------------------------------------------------------

    def _offset_of(self, cursor: str | None) -> int:
        if not cursor:
            return 0
        try:
            return max(0, int(str(cursor).lstrip("c")))
        except ValueError:
            # A cursor we never issued. Real APIs mostly reset to the start
            # rather than erroring, which is its own quiet trap.
            return 0

    def _render(self, record: Record, index: int) -> dict:
        amount: object = record.amount
        if self.state.should_drift_type(index):
            amount = str(record.amount)
        return {"id": record.id, "amount": amount, "name": record.name}
