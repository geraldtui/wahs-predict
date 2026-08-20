"""Where the pipeline's input CSVs live, and how to load them safely.

Data source: a local sparse clone of the uselessnrlstats repo, set up with:
    git clone --filter=blob:none --no-checkout --depth 1 \\
        https://github.com/uselessnrlstats/uselessnrlstats.git uselessnrlstats
    cd uselessnrlstats && git sparse-checkout init --cone \\
        && git sparse-checkout set cleaned_data && git checkout main
Re-run `git -C uselessnrlstats pull` to refresh the data.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parent / "uselessnrlstats"
MATCH_DATA_PATH = REPO_DIR / "cleaned_data" / "nrl" / "match_data.csv"
TEAM_DATA_PATH = REPO_DIR / "cleaned_data" / "nrl" / "team_data.csv"
LADDER_DATA_PATH = REPO_DIR / "cleaned_data" / "nrl" / "ladder_round_data.csv"


def load_csv(path: Path, description: str) -> pd.DataFrame:
    """Load a CSV from the local repo clone into a DataFrame, with clear failure modes."""
    if not path.exists():
        raise RuntimeError(
            f"{description} not found at {path}. Clone the data repo first:\n"
            f"  git clone --filter=blob:none --no-checkout --depth 1 "
            f"https://github.com/uselessnrlstats/uselessnrlstats.git {REPO_DIR.name}\n"
            f"  cd {REPO_DIR.name} && git sparse-checkout init --cone "
            f"&& git sparse-checkout set cleaned_data && git checkout main"
        )

    try:
        df = pd.read_csv(path)
    except pd.errors.ParserError as exc:
        raise RuntimeError(f"Could not parse {description} as CSV") from exc
    except OSError as exc:
        raise RuntimeError(f"Could not read {description} from {path}") from exc

    if df.empty:
        raise RuntimeError(f"{description} loaded but contains no rows")

    logger.info("Loaded %s: %d rows, %d columns", description, len(df), len(df.columns))
    return df


def require_columns(df: pd.DataFrame, columns: list[str], description: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise RuntimeError(f"{description} is missing expected columns: {missing}")
