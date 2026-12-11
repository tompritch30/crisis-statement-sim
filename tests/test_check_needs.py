"""The needs model pass at the backend seam: what it asks, what it stores, and that it resumes."""

import json
from pathlib import Path

import numpy as np

from scripts.check_needs import HOLDOUT_RUN, RUN, code_holdout, code_sample
from statement_sim.needs import NEEDS, load_codings
from statement_sim.runner import Record
from tests.fakes import FakeBackend
from tests.test_analysis import FAILED, record

REPLY = json.dumps(dict.fromkeys(NEEDS, False) | {"refund_replacement": True})


def _main() -> dict[str, Record]:
    records = [record(a, p, 70, still_want=f"answer {a} {p}") for a in ("S1", "S4") for p in range(20)]
    records.append(record("C0", 0, FAILED))
    return {r.key: r for r in records}


def test_the_pass_codes_a_seeded_sample_once_each_and_stores_every_reply(tmp_path: Path) -> None:
    out = tmp_path / "needs-check.jsonl"
    fake = FakeBackend(REPLY)
    codings = code_sample(_main(), fake, out, 10, np.random.default_rng(3))

    keys = [c.key for c in codings]
    assert len(set(keys)) == len(keys) == 10
    assert "C0/0/0" not in keys  # a failed cell has no answer to code
    assert all(c.labels is not None and c.labels.needs == {"refund_replacement"} for c in codings)
    assert all(c.still_want == f"answer {c.key.split('/')[0]} {c.key.split('/')[1]}" for c in codings)
    assert {(r.run, r.effort) for r in fake.requests} == {(RUN, "low")}
    assert set(load_codings(out)) == set(keys)

    again = code_sample(_main(), fake, out, 10, np.random.default_rng(3))
    assert len(fake.requests) == 10  # the rerun found every key stored and asked nothing
    assert [c.key for c in again] == keys


def test_a_reply_from_another_model_is_stored_without_labels(tmp_path: Path) -> None:
    out = tmp_path / "needs-check.jsonl"
    fake = FakeBackend(REPLY, served_model="claude-haiku-5-5")
    codings = code_sample(_main(), fake, out, 3, np.random.default_rng(3))
    assert [c.labels for c in codings] == [None, None, None]


def test_the_holdout_pass_codes_the_same_number_from_s4_and_s5_under_its_own_run_name(tmp_path: Path) -> None:
    records = [record(a, p, 70, still_want=f"answer {a} {p}") for a in ("S1", "S4", "S5") for p in range(30)]
    fake = FakeBackend(REPLY)
    codings = code_holdout(
        {r.key: r for r in records}, fake, tmp_path / "h.jsonl", 5, np.random.default_rng(3)
    )
    arms = sorted(c.key.split("/")[0] for c in codings)
    assert arms == ["S4"] * 5 + ["S5"] * 5
    assert {r.run for r in fake.requests} == {HOLDOUT_RUN}
