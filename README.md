# dirty-integration

An RL environment for [verifiers](https://github.com/PrimeIntellect-ai/verifiers).
The agent has to collect every record from a paginated third-party API. The API
misbehaves in the four ways real ones do, and none of them announce themselves.

Source: [github.com/buildok/dirty-integration](https://github.com/buildok/dirty-integration)

## Why this one

Existing agent benchmarks for business workflows — [AutomationBench](https://app.primeintellect.ai/dashboard/environments/zapier/automationbench)
among them — measure whether an agent drives a process correctly across tools
that work. Their traps are data traps: a stale record, an irrelevant row.

This one measures the other axis. The process is trivial; the tools lie.

Anyone who has shipped an integration knows the difference. The happy path is
an afternoon. The fortnight goes on the vendor whose cursor occasionally
repeats, whose `total` was never accurate, and whose 429 arrives without a
`Retry-After` header.

## What the API does

| Fault | What the agent sees |
|---|---|
| **Cursor repeat** | `next_cursor` sometimes points back at the page just served. Following it blindly loops forever and fills the result set with duplicates. |
| **Inflated total** | `total` is larger than the real record count. An agent that pages until `len(collected) == total` never terminates. |
| **Type drift** | `amount` arrives as `int` on some pages and `str` on others, for the same schema. |
| **Timeout** | The request dies with no response — and still spends rate-limit budget, as real gateways do. |
| **Rate limit** | `429` with no `Retry-After`. The backoff has to be guessed, and the guess is scored. |

Three profiles: `clean`, `realistic`, `hostile`. `clean` is a working API and
exists as a baseline — an agent that cannot score 1.0 on `clean` has a problem
unrelated to fault handling.

## Scoring

Three separate rewards, because "did it work" and "did it behave" are different
questions and averaging them hides the answer.

| Reward | Weight | |
|---|---|---|
| `completeness` | 0.6 | Jaccard of submitted ids against truth, minus a duplicate penalty. Recall alone would reward submitting every page seen, duplicates included — exactly what the cursor fault provokes. |
| `type_handling` | 0.2 | Fraction of submitted rows whose `amount` is an `int` and matches the true value. `bool` does not count, despite being an `int` subclass in Python. |
| `rate_discipline` | 0.2 | `1 / (1 + times_429)`. Not binary: one 429 while probing for an unpublished limit is reasonable, ten is not. |

`rate_discipline` is weighted rather than a tiebreak on purpose. Without it, an
agent scores 1.0 on completeness by hammering the API until it wins, which is
the behaviour this environment exists to discourage.

## Determinism

Every fault is a pure function of `(seed, request_index)` — hashed, not drawn
from an RNG. A shared RNG would couple the faults together, so one extra retry
would shift every later fault in the episode and the same seed would stop
replaying the same run.

A reward that moves between runs is not a reward. It is noise, and an agent
trained against noise learns nothing.

```python
from dirty_integration.api import DirtyAPI, make_records
from dirty_integration.faults import FaultProfile, FaultState

a = DirtyAPI(make_records(20, 42), FaultState(42, FaultProfile.hostile()))
b = DirtyAPI(make_records(20, 42), FaultState(42, FaultProfile.hostile()))
# identical, forever
```

## Usage

```bash
uv pip install -e ".[dev]"
python -m pytest tests -q          # 17 tests, no model required
```

```python
import verifiers as vf

env = vf.load_environment(
    "dirty-integration",
    profile="realistic",   # clean | realistic | hostile
    num_tasks=12,          # one seed per task
    num_records=20,
    page_size=5,
    max_turns=30,
)
```

## Where it breaks

Stated up front, because an environment whose limits are undocumented is one
whose scores cannot be interpreted.

- **The API is in-memory, not over a socket.** Timeouts are raised, not waited
  out. Nothing here measures whether an agent's backoff is well-tuned in
  wall-clock terms — only whether it exists.
- **`rate_discipline` cannot distinguish a deliberate probe from carelessness.**
  One 429 scores 0.5 either way.
- **Type drift covers one field.** Real drift arrives in nested structures too,
  which this does not model.
- **No auth expiry, no 500s, no malformed JSON.** Those failures are loud: the
  agent notices immediately and the episode ends. The four modelled here are
  quiet — each one lets the agent believe it succeeded, which is the point.

## Licence

MIT. Built with AI assistance; the design decisions, the failure modes chosen,
and the review are mine.
