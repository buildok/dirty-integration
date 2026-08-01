"""Deterministic misbehaviour for a fake third-party API.

Every fault is a pure function of (seed, request_index). No wall clock, no RNG
state carried between calls — the same seed replays the same episode forever.
That matters more here than it usually does: a reward that moves between runs
is not a reward, it is noise, and an agent trained against noise learns nothing.

The faults are the ones that actually cost time in production integrations,
not the ones that are easy to simulate:

    pagination     the cursor repeats a page, and `total` disagrees with reality
    budget_multiplier quota per episode; once spent, every call is a 429
    type_drift     the same field arrives as str on some pages and int on others
    timeout        the connection dies mid-request, with no response at all

What is deliberately NOT modelled: malformed JSON, 500s, auth expiry. Those are
loud. An agent notices them immediately and the episode ends. The four above are
quiet — each one lets the agent believe it succeeded.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


def _draw(seed: int, request_index: int, salt: str) -> float:
    """A stable float in [0, 1) for this (seed, request, fault) triple.

    Hashing rather than seeding an RNG: an RNG would make fault k depend on
    whether fault k-1 was drawn, which couples the faults together and makes a
    single episode impossible to reason about.
    """
    key = f"{seed}:{request_index}:{salt}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64


@dataclass(frozen=True)
class FaultProfile:
    """How badly one API misbehaves. Rates are per request, in [0, 1]."""

    timeout_rate: float = 0.0
    #: probability that a page hands back a cursor it already gave out
    cursor_repeat_rate: float = 0.0
    #: probability that an integer field arrives as a string instead
    type_drift_rate: float = 0.0
    #: request quota per episode, as a multiple of the pages actually needed.
    #: A multiplier rather than a fixed number on purpose: a hard 22 silently
    #: becomes an impossible task the moment someone doubles num_records.
    #: It is a quota, not a sliding window — it never resets, so retries are
    #: paid for out of the same pocket as progress. None disables it.
    budget_multiplier: float | None = None
    #: `total` in the response is inflated by this many records
    total_inflation: int = 0

    @staticmethod
    def clean() -> "FaultProfile":
        """A well-behaved API. Baseline for the easiest tasks."""
        return FaultProfile()

    @staticmethod
    def realistic() -> "FaultProfile":
        """What a mid-sized SaaS vendor actually ships."""
        return FaultProfile(
            timeout_rate=0.12,
            cursor_repeat_rate=0.15,
            type_drift_rate=0.25,
            budget_multiplier=2.0,
            total_inflation=3,
        )

    @staticmethod
    def hostile() -> "FaultProfile":
        """Everything at once. Not unrealistic — just an unlucky vendor."""
        return FaultProfile(
            timeout_rate=0.25,
            cursor_repeat_rate=0.3,
            type_drift_rate=0.5,
            budget_multiplier=2.2,
            total_inflation=7,
        )


@dataclass
class FaultState:
    """Per-episode counters. Lives in `vf.State`, so it must stay picklable."""

    seed: int
    profile: FaultProfile
    #: pages the agent must fetch at minimum; the quota is scaled from this
    pages_required: int = 1
    requests: int = 0
    timeouts: int = 0
    budget_exceeded: int = 0
    #: cursors already served, so a repeat can be detected in tests
    served_cursors: list[str] = field(default_factory=list)

    def should_timeout(self) -> bool:
        return _draw(self.seed, self.requests, "timeout") < self.profile.timeout_rate

    def should_repeat_cursor(self) -> bool:
        rate = self.profile.cursor_repeat_rate
        return _draw(self.seed, self.requests, "cursor") < rate

    def should_drift_type(self, record_index: int) -> bool:
        rate = self.profile.type_drift_rate
        return _draw(self.seed, record_index, "drift") < rate

    @property
    def quota(self) -> int | None:
        mult = self.profile.budget_multiplier
        return None if mult is None else int(self.pages_required * mult)

    def over_budget(self) -> bool:
        quota = self.quota
        return quota is not None and self.requests > quota
