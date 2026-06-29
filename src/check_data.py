import pandas as pd
from pathlib import Path

path = Path(__file__).resolve().parent.parent / "data" / "raw" / "results.csv"
df = pd.read_csv(path, parse_dates=["date"])

print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"Unique teams: {len(set(df['home_team']) | set(df['away_team']))}")
print("\nFirst 5 rows:")
print(df.head())

