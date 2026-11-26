"""
Cleaning of the Speed Dating dataset -> data/speed_dating_clean.csv

Every date appears twice (A->B and B->A), so we keep only the women's rows
(gender == 0): each row is one date seen from her side.
Wave 12 is excluded because participants could say yes to at most half of their dates.

Features (all ratings are 1-10, given during the date):
    w_attr, w_sinc, w_intel, w_fun, w_amb, w_shar
        -> rating SHE gives HIM (attractive, sincere, intelligent, fun,
           ambitious, shared interests)
    m_attr, m_sinc, m_intel, m_fun, m_amb, m_shar
        -> rating HE gives HER
    age_diff  -> his age - her age (positive = he is older)
    samerace  -> 1 if they are of the same race
    int_corr  -> correlation between their declared interests (hobbies)

Targets:
    w_dec  -> she says yes (dec)
    m_dec  -> he says yes (dec_o)
(match = w_dec * m_dec, computed when needed; not stored)

`like` and `prob` are dropped (they are almost the decision itself), and so are the ids.
Rows with any missing value are dropped.
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
RATINGS = ["attr", "sinc", "intel", "fun", "amb", "shar"]

df = pd.read_csv(DATA / "Speed Dating Data.csv", encoding="latin1")
women = df.loc[df["gender"].eq(0)]
wave_12 = women["wave"].eq(12)
print(f"Wave 12 excluded: {wave_12.sum()} dates before dropping missing values")
women = women.loc[~wave_12]

clean = pd.DataFrame(index=women.index)
for r in RATINGS:
    clean[f"w_{r}"] = women[r]
    clean[f"m_{r}"] = women[f"{r}_o"]
clean["age_diff"] = women["age_o"] - women["age"]
clean["samerace"] = women["samerace"]
clean["int_corr"] = women["int_corr"]
clean["w_dec"] = women["dec"]
clean["m_dec"] = women["dec_o"]

print(f"Women rows: {len(clean)}")
print("Missing values per column (%):")
print((clean.isna().mean() * 100).round(1).to_string())

assert (women["match"] == women["dec"] * women["dec_o"]).all()
clean = clean.dropna().reset_index(drop=True)

print(f"\nRows after dropping missing values: {len(clean)}")
print(clean[["w_dec", "m_dec"]].mean().round(3).rename("'yes' rate").to_string())

out = DATA / "speed_dating_clean.csv"
clean.to_csv(out, index=False)
print(f"\nSaved to {out}")
