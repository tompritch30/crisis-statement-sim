from pathlib import Path

import pandas as pd
import pytest

from statement_sim import config
from statement_sim.config import Config
from statement_sim.personas import Persona, build, gss_levels, load_air_fryer_households

ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def real_cfg() -> Config:
    return config.load(ROOT / "study.toml")


def small(cfg: Config, tmp: Path, size: int) -> Config:
    """The real study.toml, shrunk: `size` personas, fewer resamples, outputs under `tmp`."""
    runs = {k: r.model_copy(update={"personas": min(r.personas, size)}) for k, r in cfg.runs.items()}
    paths = {"results": tmp / "results", "personas": tmp / "personas.jsonl", "bootstrap": 200}
    study, analysis = (
        cfg.study.model_copy(update=paths),
        cfg.analysis.model_copy(update={"shuffles": 20, "earlier": None}),
    )
    personas = cfg.personas.model_copy(update={"size": size})
    return cfg.model_copy(update={"study": study, "personas": personas, "runs": runs, "analysis": analysis})


@pytest.fixture
def study(real_cfg: Config, tmp_path: Path) -> tuple[Config, list[Persona]]:
    """Personas built from real RECS and GSS rows (tests/fixtures), with a shrunk config."""
    households = load_air_fryer_households(FIXTURES / "recs2024_rows.csv")
    cfg = small(real_cfg, tmp_path, len(households))
    gss = gss_levels(pd.read_csv(FIXTURES / "gss2024_rows.csv"), list(cfg.personas.attitudes))
    personas, _ = build(cfg, households, gss)
    return cfg, personas
