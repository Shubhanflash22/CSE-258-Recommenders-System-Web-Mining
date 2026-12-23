"""02 - Exploratory analysis (rubric Section 2). Reads Input/data, writes Output/figures and Output/tables.

Run:  python 02_eda.py
Needs: pip install pandas matplotlib
"""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *

races = pd.read_csv(DATA_DIR / "races.csv")
res   = pd.read_csv(DATA_DIR / "results.csv")
qual  = pd.read_csv(DATA_DIR / "qualifying.csv")
cons  = pd.read_csv(DATA_DIR / "constructors.csv")

df = res.merge(qual[["race_id", "driver_id", "quali_pos"]], on=["race_id", "driver_id"], how="left") \
        .merge(races[["race_id", "date", "circuit_id"]], on="race_id")
df["date"] = pd.to_datetime(df["date"])
df["quali_pos"] = pd.to_numeric(df["quali_pos"], errors="coerce")   # non-numeric codes (no time, DSQ) become NaN
df = df.sort_values(["date", "position_order"]).reset_index(drop=True)
df["dnf"] = ~df.finished
df["podium"] = df.position_order <= 3
df["top10"] = df.position_order <= 10

full = df.copy()                       # 2000-2025, used for the era comparison only
df = df[df.season >= MODEL_START].reset_index(drop=True)      # everything below describes the model era 2014-2025

def save_fig(name):
    plt.tight_layout(); plt.savefig(FIG_DIR / name, dpi=160); plt.close()
    print("saved figure", name)

def save_table(t, name):
    t.to_csv(TABLE_DIR / name); print("saved table", name)

def rho(a, b):
    return a.rank().corr(b.rank())

# ---------- 0. why the model era starts in 2014 ----------
era = full.groupby("season").agg(dnf_rate=("dnf", "mean"), grid_mae=("grid", lambda g: 0.0))
era["grid_mae"] = full.assign(e=(full.grid - full.position_order).abs()).groupby("season").e.mean()
save_table(era.round(3), "eda_eras_dnf_and_grid_mae.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, c, t in ((axes[0], "dnf_rate", "DNF rate"), (axes[1], "grid_mae", "MAE of 'finish = grid'")):
    ax.plot(era.index, era[c], marker="o", color="tab:gray"); ax.axvline(MODEL_START - 0.5, color="tab:red", ls="--")
    ax.set_title(t + " by season"); ax.set_xlabel("Season")
axes[0].text(MODEL_START - 0.3, axes[0].get_ylim()[1] * 0.9, "model era\n(2014+)", color="tab:red", va="top")
save_fig("eda_eras.png")

# ---------- 1. overview ----------
overview = df.groupby("season").agg(
    races=("race_id", "nunique"), rows=("driver_id", "size"), drivers=("driver_id", "nunique"),
    teams=("team_key", "nunique"), dnf_rate=("dnf", "mean"), pit_lane_starts=("pit_lane_start", "sum"),
    missing_quali=("quali_pos", lambda s: int(s.isna().sum()))).round(3)
overview.loc["all"] = [df.race_id.nunique(), len(df), df.driver_id.nunique(), df.team_key.nunique(),
                       round(df.dnf.mean(), 3), df.pit_lane_start.sum(), int(df.quali_pos.isna().sum())]
for c in ["races", "rows", "drivers", "teams", "pit_lane_starts", "missing_quali"]:
    overview[c] = overview[c].astype(int)
save_table(overview, "eda_overview.csv"); print(overview, "\n")

# ---------- 2. motivating plot: constructor average finish by season ----------
team_season = df.groupby(["team_key", "season"]).position_order.mean().unstack()
save_table(team_season.round(2), "eda_team_avg_finish_by_season.csv")
fig, ax = plt.subplots(figsize=(8, 5))
highlight = {"mclaren": "tab:orange", "williams": "tab:blue", "ferrari": "tab:red"}
for t, row in team_season.iterrows():
    if t in highlight:
        ax.plot(row.index, row.values, marker="o", lw=2.6, color=highlight[t], label=t, zorder=3)
    else:
        ax.plot(row.index, row.values, marker=".", lw=1, color="0.75", zorder=1)
ax.set_xticks(list(team_season.columns)); ax.invert_yaxis()
ax.set_xlabel("Season"); ax.set_ylabel("Average finishing position (lower is better)")
ax.set_title("Team strength moves a lot between seasons (grey = other teams)")
ax.legend(); save_fig("eda_team_avg_finish_by_season.png")

# ---------- 3. grid vs finish ----------
g = df.groupby("grid").position_order.agg(["mean", "median", "count"]).round(2)
save_table(g, "eda_finish_by_grid_slot.csv")
fig, ax = plt.subplots(figsize=(7, 5))
hb = ax.hexbin(df.grid, df.position_order, gridsize=20, cmap="viridis", mincnt=1)
ax.plot([1, 20], [1, 20], "r--", lw=1, label="finish = grid")
ax.set_xlabel("Grid position"); ax.set_ylabel("Finishing position")
ax.set_title("Grid position vs finishing position (2014-2025)"); ax.legend()
fig.colorbar(hb, label="driver-races"); save_fig("eda_grid_vs_finish.png")

base = df.groupby("season").apply(lambda d: pd.Series({
    "spearman_grid_vs_finish": rho(d.grid, d.position_order),
    "mae_finish_equals_grid": (d.grid - d.position_order).abs().mean(),
    "mae_finishers_only": (d[d.finished].grid - d[d.finished].position_order).abs().mean()}), include_groups=False).round(3)
save_table(base, "eda_grid_baseline_by_season.csv"); print(base, "\n")

# ---------- 4. DNFs ----------
dnf_season = df.groupby("season").dnf.mean().round(3)
dnf_team = df.groupby("team_key").dnf.mean().sort_values(ascending=False).round(3)
reasons = df[df.dnf].reason_retired.fillna("Unknown").value_counts()
save_table(dnf_team.to_frame("dnf_rate"), "eda_dnf_rate_by_team.csv")
save_table(reasons.to_frame("count"), "eda_dnf_reasons.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
dnf_team.sort_values().plot.barh(ax=axes[0], color="tab:gray"); axes[0].set_xlabel("DNF rate"); axes[0].set_title("DNF rate by team")
reasons.head(8)[::-1].plot.barh(ax=axes[1], color="tab:gray"); axes[1].set_xlabel("Count"); axes[1].set_title("Top retirement reasons")
save_fig("eda_dnfs.png")

# ---------- 5. teammate gaps (the car-neutral driver signal) ----------
pairs = []
for (rid, tk), d in df.groupby(["race_id", "team_key"]):
    if len(d) == 2:
        a, b = d.sort_values("driver_id").itertuples()
        pairs.append(dict(race_id=rid, team_key=tk, season=a.season,
                          fin_gap=a.position_order - b.position_order,
                          quali_gap=(a.quali_pos - b.quali_pos) if pd.notna(a.quali_pos) and pd.notna(b.quali_pos) else np.nan))
pairs = pd.DataFrame(pairs)
pairs["abs_fin_gap"] = pairs.fin_gap.abs(); pairs["abs_quali_gap"] = pairs.quali_gap.abs()
tm = pairs.groupby("season")[["abs_fin_gap", "abs_quali_gap"]].mean().round(2)
save_table(tm, "eda_teammate_gap_by_season.csv"); print(tm, "\n")
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(pairs.abs_fin_gap.dropna(), bins=range(0, 20), color="tab:blue", alpha=.8)
ax.set_xlabel("|finish gap| between teammates"); ax.set_ylabel("Races")
ax.set_title("Same car, different results: teammate finish gaps"); save_fig("eda_teammate_gap.png")

# ---------- 6. does form persist? (motivates the weighting / season discount c) ----------
def season_rank_stability(key):
    m = df.groupby([key, "season"]).position_order.mean().unstack()
    out = {}
    for s in MODEL_SEASONS[:-1]:
        both = m[[s, s + 1]].dropna()
        out[f"{s}->{s+1}"] = round(rho(both[s], both[s + 1]), 3) if len(both) > 3 else np.nan
    return out
stab = pd.DataFrame({"team": season_rank_stability("team_key"), "driver": season_rank_stability("driver_id")})
save_table(stab, "eda_season_to_season_rank_correlation.csv"); print(stab, "\n")

# within-season: does form over the last k races predict the next race?
df = df.sort_values(["team_key", "date"])
team_race = df.groupby(["team_key", "date"]).position_order.mean().reset_index()
rows = []
for k in (1, 3, 5, 10):
    team_race[f"prev{k}"] = team_race.groupby("team_key").position_order.transform(lambda s: s.shift(1).rolling(k, min_periods=k).mean())
    ok = team_race.dropna(subset=[f"prev{k}"])
    rows.append(dict(window=k, spearman_with_next_race=round(rho(ok[f"prev{k}"], ok.position_order), 3), n=len(ok)))
win = pd.DataFrame(rows).set_index("window")
save_table(win, "eda_team_form_window_vs_next_race.csv"); print(win, "\n")

# ---------- 7. driver movement (links driver and car effects) ----------
dt = df.groupby("driver_id").team_key.nunique()
movers = dt[dt > 1]
save_table(movers.to_frame("n_teams"), "eda_drivers_who_changed_team.csv")
rookies = full.groupby("driver_id").season.min().value_counts().sort_index()
print(f"drivers: {df.driver_id.nunique()}, changed team: {len(movers)}")
print("first season in data (counts; 2000 = already on grid when the data starts):", rookies.to_dict(), "\n")

# ---------- 8. missing data ----------
miss = df[["quali_pos", "laps", "reason_retired"]].isna().sum().to_frame("missing")
miss["note"] = ["NC or DSQ in qualifying, or no entry","retired before lap 1 or unrecorded", "expected: only DNFs have a reason"]
save_table(miss, "eda_missing_values.csv"); print(miss)
print("\nEDA done. Figures:", FIG_DIR, "| Tables:", TABLE_DIR)
