"""
Overview of the Speed Dating Experiment dataset (Fisman & Iyengar, Columbia, 2002-2004).
Source: https://www.kaggle.com/datasets/annavictoria/speed-dating-experiment

Prints a structured summary to the console and saves basic plots in ./figures/.

KEY FACTS (from "Speed Dating Data Key.doc"):
- One row = one 4-minute speed date seen from ONE participant's side
  (iid = participant, pid = partner). Each date appears twice (A->B and B->A).
- 551 participants, 21 "waves" (events), ~8.4k rows, 195 columns.
- Targets:
    dec    = did the participant say "yes" to the partner (1/0)
    dec_o  = did the partner say "yes" to the participant
    match  = dec AND dec_o  (mutual yes)
- Column suffixes tell WHEN the question was asked:
    _1  -> sign-up survey, before the event (Time 1)
    _s  -> halfway through the event night
    _2  -> day after the event (Time 2)
    _3  -> 3-4 weeks later (Time 3)
    _o  -> the same info but about / from the PARTNER
- Attribute families (attr, sinc, intel, fun, amb, shar = attractive, sincere,
  intelligent, fun, ambitious, shared interests). The digit after the name says
  what is being asked:
    X1 = what I look for in a partner          (100-pt allocation; 1-10 in waves 6-9)
    X2 = what I think the opposite sex wants   (same scale)
    X3 = how I rate myself                     (1-10)
    X4 = what I think my same-sex peers want   (same scale as X1)
    X5 = how I think others perceive me        (1-10)
    X7 = actual importance in my decisions     (100-pt allocation, Time 2/3 only)
  Without digit (attr, sinc, ...): rating I gave THIS partner after the date (1-10).

WARNING for modelling: anything from _2 / _3 (and match, dec_o when predicting dec)
is information from AFTER the date -> data leakage if used to predict the decision.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data" / "Speed Dating Data.csv"
FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)

# Colors (validated categorical palette; female/male are fixed identities)
C_F, C_M = "#257de0", "#f47230"
C_NEU = "#8a8a8a"
TEXT = "#191919"
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 140,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb",
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.titleweight": "bold",
    "axes.titlesize": 11,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
})

ATTRS = ["attr", "sinc", "intel", "fun", "amb", "shar"]
ATTR_NAMES = ["Attractive", "Sincere", "Intelligent", "Fun", "Ambitious", "Shared int."]
INTERESTS = ["sports", "tvsports", "exercise", "dining", "museums", "art", "hiking",
             "gaming", "clubbing", "reading", "tv", "theater", "movies", "concerts",
             "music", "shopping", "yoga"]

RACE = {1: "Black", 2: "European/Cauc.", 3: "Latino", 4: "Asian/Pac.Isl.", 5: "Native Am.", 6: "Other"}
GOAL = {1: "Fun night out", 2: "Meet new people", 3: "Get a date",
        4: "Serious relationship", 5: "To say I did it", 6: "Other"}
FREQ = {1: "Several/week", 2: "Twice/week", 3: "Once/week", 4: "Twice/month",
        5: "Once/month", 6: "Several/year", 7: "Almost never"}
FIELD = {1: "Law", 2: "Math", 3: "Social Sci./Psych", 4: "Medical/Pharma/Bio", 5: "Engineering",
         6: "English/Writing/Journ.", 7: "History/Relig./Phil.", 8: "Business/Econ/Fin.",
         9: "Education/Academia", 10: "Bio/Chem/Physics", 11: "Social Work",
         12: "Undergrad/undecided", 13: "Pol.Sci./Int. Affairs", 14: "Film", 15: "Fine Arts",
         16: "Languages", 17: "Architecture", 18: "Other"}

# ---------------------------------------------------------------------------
# Column blocks: what each group of columns means
# ---------------------------------------------------------------------------
BLOCKS = {
    "ID / event design": "who, which event (wave), station, order of the date, condition",
    "Targets": "dec (my yes), dec_o (partner's yes), match (mutual yes)",
    "Pair features": "int_corr (interest correlation), samerace",
    "Partner (_o)": "partner's age/race, stated preferences (pf_o_*) and ratings OF me",
    "Scorecard (night)": "my 1-10 ratings of this partner, like, prob (they'll say yes), met",
    "Time 1 (sign-up)": "demographics, field, career, interests, preferences X1..X5_1",
    "Halfway (_s)": "preferences & self-ratings asked halfway through the night",
    "Time 2 (day after)": "satisfaction, preferences X1..X7_2 (post-event -> leakage)",
    "Time 3 (3-4 weeks)": "follow-up: calls, dates, preferences X1..X7_3 (leakage)",
}


def column_block(c: str) -> str:
    if c in {"iid", "id", "gender", "idg", "condtn", "wave", "round", "position",
             "positin1", "order", "partner", "pid"}:
        return "ID / event design"
    if c in {"match", "dec", "dec_o"}:
        return "Targets"
    if c in {"int_corr", "samerace"}:
        return "Pair features"
    if c.endswith("_o") or c.startswith("pf_o_"):
        return "Partner (_o)"
    if c in ATTRS + ["like", "prob", "met", "match_es"]:
        return "Scorecard (night)"
    if c.endswith("_s"):
        return "Halfway (_s)"
    if c.endswith("_2") or c in {"length"}:
        return "Time 2 (day after)"
    if c.endswith("_3") or c in {"you_call", "them_cal"}:
        return "Time 3 (3-4 weeks)"
    return "Time 1 (sign-up)"


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> saved figures/{name}")


# ---------------------------------------------------------------------------
# Load & basic cleaning
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA, encoding="latin-1")

# Some numeric columns are stored as strings with thousands separators ("69,487.00")
for c in ["income", "tuition", "mn_sat", "zipcode"]:
    df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")

# One row per participant (person-level info repeats on every date)
people = df.drop_duplicates("iid").copy()
people["gender_lbl"] = people["gender"].map({0: "Female", 1: "Male"})
df["gender_lbl"] = df["gender"].map({0: "Female", 1: "Male"})

blocks = pd.Series({c: column_block(c) for c in df.columns if c != "gender_lbl"})

# ---------------------------------------------------------------------------
# 1. General info
# ---------------------------------------------------------------------------
section("1. GENERAL")
print(f"Rows (dates seen from one side): {len(df):,}")
print(f"Columns: {df.shape[1] - 1}")
print(f"Participants (iid): {df.iid.nunique()}  |  Waves: {df.wave.nunique()}")
print(f"Participants by gender: {people.gender_lbl.value_counts().to_dict()}")
print(f"Dates per participant: median {df.groupby('iid').size().median():.0f}, "
      f"min {df.groupby('iid').size().min()}, max {df.groupby('iid').size().max()}")
print("Text columns:", df.select_dtypes("object").columns.drop("gender_lbl").tolist())

section("2. COLUMN BLOCKS (what the columns mean)")
for b, desc in BLOCKS.items():
    cols = blocks[blocks == b].index.tolist()
    preview = ", ".join(cols[:10]) + (" ..." if len(cols) > 10 else "")
    print(f"\n[{b}] {len(cols)} cols - {desc}\n    {preview}")

# ---------------------------------------------------------------------------
# 2. Missing values
# ---------------------------------------------------------------------------
section("3. MISSING VALUES")
na = df.drop(columns="gender_lbl").isna().mean()
print(f"Columns with no nulls: {(na == 0).sum()}  |  >50% nulls: {(na > .5).sum()}")
by_block = na.groupby(blocks).agg(["mean", "min", "max", "size"]).loc[list(BLOCKS)]
print("\nNull % by block:\n", (by_block[["mean", "min", "max"]] * 100).round(1)
      .assign(n_cols=by_block["size"]).to_string())
print("\nTop 15 columns by null %:\n", (na.sort_values(ascending=False).head(15) * 100).round(1).to_string())

# Fig 1: mean % nulls per block
fig, ax = plt.subplots(figsize=(8, 4.2))
vals = by_block["mean"][::-1] * 100
ax.barh(vals.index, vals.values, color=C_F, height=0.6)
for y, (v, n) in enumerate(zip(vals.values, by_block["size"][::-1])):
    ax.text(v + 1, y, f"{v:.0f}%  ({n} cols)", va="center", fontsize=9)
ax.set_xlim(0, 100)
ax.set_xlabel("Mean % of missing values in the block")
ax.set_title("Missing values by column block")
ax.grid(axis="y", visible=False)
save(fig, "01_missing_by_block.png")

# Fig 2: missing-value matrix (rows ordered by wave, columns in file order)
cols = [c for c in df.columns if c != "gender_lbl"]
mat = df.sort_values(["wave", "iid"])[cols].isna().to_numpy()
fig, ax = plt.subplots(figsize=(14, 6))
ax.imshow(mat, aspect="auto", cmap=matplotlib.colors.ListedColormap(["#eef4fc", "#1757ac"]),
          interpolation="nearest")
# block separators + labels
blk = [column_block(c) for c in cols]
starts = [0] + [i for i in range(1, len(blk)) if blk[i] != blk[i - 1]]
for s in starts[1:]:
    ax.axvline(s - 0.5, color="#ec4647", lw=0.8)
for i, s in enumerate(starts):
    e = starts[i + 1] if i + 1 < len(starts) else len(cols)
    if e - s >= 4:
        ax.text((s + e) / 2, -60, blk[s], ha="center", va="bottom", fontsize=7, rotation=30)
wave_sorted = df.sort_values(["wave", "iid"]).wave.to_numpy()
wave_starts = np.r_[0, np.flatnonzero(np.diff(wave_sorted)) + 1]
ax.set_yticks(wave_starts[::2], [f"wave {w}" for w in wave_sorted[wave_starts][::2]], fontsize=7)
ax.set_xlabel("Columns (file order)  -  dark = missing")
ax.set_title("Missing-value matrix (rows sorted by wave)", pad=55)
ax.grid(False)
save(fig, "02_missing_matrix.png")

# ---------------------------------------------------------------------------
# 3. Targets
# ---------------------------------------------------------------------------
section("4. TARGETS")
print(f"dec  (I say yes):      {df.dec.mean():.1%}")
print(f"dec_o (partner yes):  {df.dec_o.mean():.1%}")
print(f"match (mutual yes):   {df.match.mean():.1%}   <- imbalanced")
print("Check match == dec & dec_o:", bool(((df.dec & df.dec_o) == df.match).all()))
print("\n'Yes' rate by gender:\n", df.groupby("gender_lbl").dec.mean().round(3).to_string())

fig, axes = plt.subplots(1, 3, figsize=(14, 4), gridspec_kw={"width_ratios": [1, 1, 2.4]})
ax = axes[0]
rates = [df.dec.mean(), df.match.mean()]
ax.bar(["dec\n(says yes)", "match\n(mutual yes)"], np.array(rates) * 100, color=[C_F, C_F], width=0.55)
for i, r in enumerate(rates):
    ax.text(i, r * 100 + 1, f"{r:.1%}", ha="center", fontsize=9)
ax.set_ylabel("% of dates")
ax.set_ylim(0, 60)
ax.set_title("Target balance")

ax = axes[1]
g = df.groupby("gender_lbl").dec.mean() * 100
ax.bar(g.index, g.values, color=[C_F, C_M], width=0.55)
for i, v in enumerate(g.values):
    ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
ax.set_ylim(0, 60)
ax.set_ylabel("% 'yes' decisions")
ax.set_title("'Yes' rate by gender of decider")

ax = axes[2]
w = df.groupby("wave").agg(match=("match", "mean"), n=("iid", "nunique"))
ax.bar(w.index, w["match"] * 100, color=C_F, width=0.7)
ax.axhline(df.match.mean() * 100, color=C_NEU, ls="--", lw=1)
ax.text(0.2, df.match.mean() * 100 + 0.5, f"overall {df.match.mean():.1%}", fontsize=8, color=C_NEU)
ax.set_xticks(w.index)
ax.set_xlabel("Wave (number above bar = participants)")
ax.set_ylabel("% matches")
ax.set_title("Match rate per wave")
for x, (m, n) in w.iterrows():
    ax.text(x, m * 100 + 0.6, str(int(n)), ha="center", fontsize=7, color="#666666")
save(fig, "03_targets.png")

# ---------------------------------------------------------------------------
# 4. Participant profile (one row per person)
# ---------------------------------------------------------------------------
section("5. PARTICIPANTS (one row per iid)")
print(people.groupby("gender_lbl").age.describe().round(1).to_string())
print("\nRace:\n", people.race.map(RACE).value_counts().to_string())
print("\nGoal:\n", people.goal.map(GOAL).value_counts().to_string())


def gender_bars(ax, col, mapping, title, horizontal=True):
    ct = (people.groupby("gender_lbl")[col].value_counts().unstack(0).fillna(0)
          .reindex(sorted(mapping)).rename(index=mapping).fillna(0))
    pos = np.arange(len(ct))
    h = 0.38
    plot = ax.barh if horizontal else ax.bar
    plot(pos - h / 2, ct["Female"], h, color=C_F, label="Female")
    plot(pos + h / 2, ct["Male"], h, color=C_M, label="Male")
    if horizontal:
        ax.set_yticks(pos, ct.index, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("participants")
        ax.grid(axis="y", visible=False)
    else:
        ax.set_xticks(pos, ct.index, fontsize=8, rotation=30, ha="right")
        ax.set_ylabel("participants")
    ax.set_title(title)


fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
ax = axes[0, 0]
bins = np.arange(17.5, 56, 1)
ax.hist(people.loc[people.gender == 0, "age"].dropna(), bins=bins, color=C_F, alpha=.75, label="Female")
ax.hist(people.loc[people.gender == 1, "age"].dropna(), bins=bins, color=C_M, alpha=.6, label="Male")
ax.set_xlabel("age")
ax.set_ylabel("participants")
ax.set_title("Age")
ax.legend(frameon=False)
gender_bars(axes[0, 1], "race", RACE, "Race")
gender_bars(axes[0, 2], "goal", GOAL, "Goal for attending")
axes[0, 2].legend(frameon=False, loc="lower right")
gender_bars(axes[1, 0], "date", FREQ, "How often they go on dates")
gender_bars(axes[1, 1], "go_out", FREQ, "How often they go out")
gender_bars(axes[1, 2], "field_cd", FIELD, "Field of study")
axes[1, 2].tick_params(axis="y", labelsize=7)
save(fig, "04_participants.png")

# ---------------------------------------------------------------------------
# 5. Stated preferences (Time 1) vs revealed behavior (night)
# ---------------------------------------------------------------------------
section("6. STATED PREFERENCES (attrX1_1, 100-point allocation)")
pref_cols = [f"{a}1_1" for a in ATTRS]
print("Sum of the 6 preference points per person (should be ~100):")
print(people[pref_cols].sum(axis=1, min_count=6).describe().round(1).to_string())
print("\nMean points by gender:\n",
      people.groupby("gender_lbl")[pref_cols].mean().round(1).set_axis(ATTR_NAMES, axis=1).to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
ax = axes[0]
pref = people.groupby("gender_lbl")[pref_cols].mean()
other = people.groupby("gender_lbl")[[f"{a}2_1" for a in ATTRS]].mean()
x = np.arange(len(ATTRS))
h = 0.38
ax.bar(x - h / 2, pref.loc["Female"], h, color=C_F, label="Female: what I look for")
ax.bar(x + h / 2, pref.loc["Male"], h, color=C_M, label="Male: what I look for")
ax.scatter(x - h / 2, other.loc["Male"], marker="D", s=34, color=TEXT, zorder=3,
           label="what the opposite sex THINKS they look for")
ax.scatter(x + h / 2, other.loc["Female"], marker="D", s=34, color=TEXT, zorder=3)
ax.set_xticks(x, ATTR_NAMES)
ax.set_ylabel("mean points (of 100)")
ax.set_title("Stated preferences at sign-up (attrX1_1 / attrX2_1)")
ax.legend(frameon=False, fontsize=8)

# Revealed: mean rating given to partner, split by my decision
ax = axes[1]
rate_cols = ATTRS + ["like", "prob"]
r = df.groupby("dec")[rate_cols].mean()
x = np.arange(len(rate_cols))
ax.bar(x - h / 2, r.loc[0], h, color=C_NEU, label="I said NO")
ax.bar(x + h / 2, r.loc[1], h, color=C_F, label="I said YES")
ax.set_xticks(x, ATTR_NAMES + ["Like", "Prob. yes"], fontsize=9)
ax.set_ylabel("mean rating given to partner (1-10)")
ax.set_ylim(0, 10)
ax.set_title("Scorecard ratings by my decision (dec)")
ax.legend(frameon=False, fontsize=8)
save(fig, "05_preferences_vs_ratings.png")

# ---------------------------------------------------------------------------
# 6. Correlations among night-of-event features and targets
# ---------------------------------------------------------------------------
section("7. CORRELATION WITH dec (night-of-event features)")
corr_cols = ["dec", "match"] + ATTRS + ["like", "prob", "met"] + \
            [f"{a}_o" for a in ATTRS] + ["like_o", "prob_o", "int_corr", "samerace", "age", "age_o"]
corr = df[corr_cols].corr()
print(corr["dec"].drop("dec").sort_values(ascending=False).round(2).to_string())

fig, ax = plt.subplots(figsize=(11, 9.5))
div = matplotlib.colors.LinearSegmentedColormap.from_list(
    "div", ["#1757ac", "#6aabf1", "#efefef", "#f08a8b", "#c22a2b"])
im = ax.imshow(corr, cmap=div, vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_cols)), corr_cols, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(corr_cols)), corr_cols, fontsize=8)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        v = corr.iloc[i, j]
        if abs(v) >= 0.3 and i != j:
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 0.6 else TEXT)
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.7, label="Pearson r")
ax.set_title("Correlations: my ratings, partner's ratings (_o) and targets\n(values shown when |r| >= 0.3)")
save(fig, "06_correlations.png")

# ---------------------------------------------------------------------------
# 7. Interests (Time 1, 1-10)
# ---------------------------------------------------------------------------
section("8. INTERESTS (1-10)")
it = people.groupby("gender_lbl")[INTERESTS].mean().T
it = it.loc[it.mean(axis=1).sort_values().index]
print(it.round(1).to_string())
fig, ax = plt.subplots(figsize=(8, 6))
y = np.arange(len(it))
ax.hlines(y, it.min(axis=1), it.max(axis=1), color="#cccccc", lw=2)
ax.scatter(it["Female"], y, color=C_F, s=50, label="Female", zorder=3)
ax.scatter(it["Male"], y, color=C_M, s=50, label="Male", zorder=3)
ax.set_yticks(y, it.index)
ax.set_xlabel("mean interest (1-10)")
ax.set_title("Interest in activities by gender")
ax.legend(frameon=False, loc="lower right")
ax.grid(axis="y", visible=False)
save(fig, "07_interests.png")

# ---------------------------------------------------------------------------
# 8. Notes for modelling
# ---------------------------------------------------------------------------
section("9. NOTES FOR MODELLING")
print("""- Unit = (participant, partner) date. Rows of the same iid are NOT independent
  -> split train/test by iid or by wave, never randomly by row.
- Each date appears twice (iid->pid and pid->iid): 'match' is duplicated.
- Leakage: match and dec_o when predicting dec; every _2 / _3 column (post-event).
- Preferences X1_1 / X2_1 / X4_1 use 100-pt allocation except waves 6-9 (1-10 scale
  in the original survey; check sums per wave before using raw values).
- Waves 6-9 and 12 had special conditions (scale change / 50% yes budget).
- income, tuition, mn_sat, zipcode are numbers stored as text with commas (fixed here).
- Ratings use 1-10 but some 0 values appear (out of the documented range).""")
print(f"\nFigures saved in: {FIG.resolve()}")
