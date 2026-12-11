"""Sample the study's 100 personas from the RECS 2024 public CSV and record how to reproduce them.

Usage: uv run python scripts/make_personas.py data/raw/recs2024_public_v1.csv
Writes data/personas.jsonl, data/personas_meta.json and data/sample_vs_recs.csv;
prints the sample-vs-RECS table.
"""

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from statement_sim.personas import (
    RECS_COLUMNS,
    RecsColumn,
    load_air_fryer_households,
    sample_personas,
    sample_vs_frame,
)

SEED = 71904
N_PERSONAS = 100
RECS_URL = "https://www.eia.gov/consumption/residential/data/2024/csv/recs2024_public_v1.csv"
OUT = Path("data")


class PersonasMeta(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_url: str
    csv_sha256: str
    seed: int
    frame_rows: int
    sampled: int
    columns: dict[str, RecsColumn]


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: make_personas.py <recs2024_public_v1.csv>", file=sys.stderr)
        return 2
    csv_path = Path(sys.argv[1])
    households = load_air_fryer_households(csv_path)
    personas = sample_personas(households, N_PERSONAS, np.random.default_rng(SEED))

    with (OUT / "personas.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(p.model_dump_json() + "\n" for p in personas)
    meta = PersonasMeta(
        source_url=RECS_URL,
        csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        seed=SEED,
        frame_rows=len(households),
        sampled=len(personas),
        columns=RECS_COLUMNS,
    )
    (OUT / "personas_meta.json").write_text(meta.model_dump_json(indent=2) + "\n", encoding="utf-8")

    rows = sample_vs_frame(households, [p.household for p in personas])
    with (OUT / "sample_vs_recs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["variable", "value", "sample_share", "recs_weighted_share"])
        writer.writerows([r.variable, r.value, f"{r.sample_share:.3f}", f"{r.frame_share:.3f}"] for r in rows)
    print(f"{'variable':<16}{'value':<24}{'sample':>8}{'RECS':>8}")
    for r in rows:
        print(f"{r.variable:<16}{r.value:<24}{r.sample_share:>8.0%}{r.frame_share:>8.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
