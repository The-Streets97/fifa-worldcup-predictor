"""Project paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"

RESULTS_CSV = DATA_RAW / "results.csv"
RANKINGS_CSV = DATA_RAW / "fifa_ranking.csv"
PLAYERS_CSV = DATA_RAW / "ea_fc26_players.csv"