from __future__ import annotations

import json
import os
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/piterfm/fifa-football-world-cup"
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
ZIP_PATH = DATA_DIR / "piterfm_fifa_football_world_cup.zip"
CSV_NAME = "matches_1930_2022.csv"
RNG_SEED = 20260705


def download_dataset() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists():
        return
    token = os.environ.get("KAGGLE_API_TOKEN")
    if not token:
        raise RuntimeError("KAGGLE_API_TOKEN is required to download the Kaggle dataset")
    req = urllib.request.Request(DATASET_URL, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=60) as response:
        ZIP_PATH.write_bytes(response.read())


def host_names(year: int, host_field: str) -> set[str]:
    names = {part.strip() for part in str(host_field).split(",")}
    # The source labels the 1974 host as Germany but the team as West Germany.
    if year == 1974 and "Germany" in names:
        names.add("West Germany")
    return names


def team_appearances(matches: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for side, other in [("home", "away"), ("away", "home")]:
        frames.append(
            matches[
                [
                    "Year",
                    "Host",
                    f"{side}_team",
                    f"{other}_team",
                    f"{side}_score",
                    f"{other}_score",
                    "Round",
                ]
            ].rename(
                columns={
                    f"{side}_team": "team",
                    f"{other}_team": "opponent",
                    f"{side}_score": "goals_for",
                    f"{other}_score": "goals_against",
                }
            )
        )
    out = pd.concat(frames, ignore_index=True)
    out["is_host"] = out.apply(lambda r: r["team"] in host_names(int(r["Year"]), r["Host"]), axis=1)
    out["win"] = (out["goals_for"] > out["goals_against"]).astype(int)
    out["draw"] = (out["goals_for"] == out["goals_against"]).astype(int)
    out["loss"] = (out["goals_for"] < out["goals_against"]).astype(int)
    out["goal_diff"] = out["goals_for"] - out["goals_against"]
    return out


def campaign_gaps(appearances: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, group in appearances.groupby("Year", sort=True):
        hosts = group[group["is_host"]]
        field = group[~group["is_host"]]
        rows.append(
            {
                "year": int(year),
                "host_teams": ", ".join(sorted(hosts["team"].unique())),
                "host_matches": int(len(hosts)),
                "field_team_appearances": int(len(field)),
                "host_win_rate": float(hosts["win"].mean()),
                "field_win_rate": float(field["win"].mean()),
                "win_rate_gap": float(hosts["win"].mean() - field["win"].mean()),
                "host_goal_diff_per_match": float(hosts["goal_diff"].mean()),
                "field_goal_diff_per_match": float(field["goal_diff"].mean()),
                "goal_diff_gap": float(hosts["goal_diff"].mean() - field["goal_diff"].mean()),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, reps: int = 20000) -> tuple[float, float]:
    draws = rng.choice(values, size=(reps, len(values)), replace=True)
    means = draws.mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def summarize(gaps: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for label, mask in [
        ("1930-1998", gaps["year"] < 2002),
        ("2002-2022", gaps["year"] >= 2002),
        ("2010-2022 sensitivity", gaps["year"] >= 2010),
    ]:
        sample = gaps.loc[mask, "win_rate_gap"].to_numpy()
        lo, hi = bootstrap_mean_ci(sample, rng)
        rows.append(
            {
                "era": label,
                "tournaments": int(mask.sum()),
                "host_matches": int(gaps.loc[mask, "host_matches"].sum()),
                "mean_host_minus_field_win_rate": float(sample.mean()),
                "bootstrap_ci_low": float(lo),
                "bootstrap_ci_high": float(hi),
                "mean_goal_diff_gap": float(gaps.loc[mask, "goal_diff_gap"].mean()),
            }
        )
    return pd.DataFrame(rows)


def style_hero() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 120,
            "savefig.dpi": 200,
        }
    )


def make_chart(gaps: pd.DataFrame, metrics: pd.DataFrame) -> None:
    style_hero()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    eras = metrics.iloc[:2].copy()
    x = np.arange(len(eras))
    y = eras["mean_host_minus_field_win_rate"].to_numpy() * 100
    yerr = np.vstack(
        [
            y - eras["bootstrap_ci_low"].to_numpy() * 100,
            eras["bootstrap_ci_high"].to_numpy() * 100 - y,
        ]
    )

    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    colors = ["#D62728", "#9AA0A6"]
    ax.bar(x, y, color=colors, width=0.62, edgecolor="#333333", linewidth=0.8)
    ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor="#333333", elinewidth=1.2, capsize=5)
    ax.axhline(0, color="#333333", linewidth=1.0)

    jitter = np.linspace(-0.18, 0.18, 9)
    for i, (_, row) in enumerate(eras.iterrows()):
        years = gaps[gaps["year"].lt(2002) if i == 0 else gaps["year"].ge(2002)]
        offsets = np.resize(jitter, len(years))
        ax.scatter(
            np.full(len(years), x[i]) + offsets,
            years["win_rate_gap"] * 100,
            s=28,
            color="#FFFFFF",
            edgecolor="#555555",
            linewidth=0.7,
            zorder=3,
        )

    for i, row in eras.iterrows():
        ax.text(
            x[i],
            y[i] + (4 if y[i] >= 0 else -6),
            f"{y[i]:+.1f} pp",
            ha="center",
            va="bottom" if y[i] >= 0 else "top",
            fontsize=12,
            fontweight="bold",
            color="#222222",
        )

    sens = metrics.loc[metrics["era"] == "2010-2022 sensitivity"].iloc[0]
    ax.annotate(
        f"2010-2022 sensitivity: {sens['mean_host_minus_field_win_rate'] * 100:+.1f} pp",
        xy=(1, y[1]),
        xytext=(0.92, -24),
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1},
        fontsize=10,
        color="#333333",
        ha="right",
    )

    ax.set_xticks(x, [f"{r.era}\n{r.tournaments} tournaments, {r.host_matches} host matches" for r in eras.itertuples()])
    ax.set_ylabel("Host win-rate gap vs same-tournament field (percentage points)")
    ax.set_ylim(-32, 48)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    fig.suptitle("World Cup host advantage faded after 2002: +27 pp became +1 pp", fontsize=16, y=0.965)
    fig.text(
        0.11,
        0.075,
        "Mean per-tournament host win-rate gap fell from +27.5 pp before 2002 to +0.6 pp from 2002-2022;\n"
        "the later bootstrap CI crosses zero, so the modern 'host boost' is not distinguishable from noise.",
        fontsize=10,
        style="italic",
        color="#333333",
    )
    fig.text(
        0.985,
        0.025,
        "Source: Kaggle piterfm/fifa-football-world-cup, matches_1930_2022.csv · n=22 tournaments, 121 host team-matches · Hosts-Geography/campaign",
        ha="right",
        fontsize=7,
        color="#6B7280",
    )
    fig.subplots_adjust(left=0.11, right=0.985, top=0.88, bottom=0.25)
    fig.savefig(ARTIFACT_DIR / "hero_host_edge_faded.png")
    fig.savefig(ARTIFACT_DIR / "hero_host_edge_faded.svg")
    plt.close(fig)


def main() -> None:
    download_dataset()
    with zipfile.ZipFile(ZIP_PATH) as archive:
        matches = pd.read_csv(archive.open(CSV_NAME))
    appearances = team_appearances(matches)
    gaps = campaign_gaps(appearances)
    metrics = summarize(gaps)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    gaps.to_csv(ARTIFACT_DIR / "host_campaign_gaps.csv", index=False)
    metrics.to_csv(ARTIFACT_DIR / "host_era_metrics.csv", index=False)
    make_chart(gaps, metrics)

    summary = {
        "hypothesis": "World Cup host advantage is mostly a pre-2002 pattern; from 2002-2022 the average host win-rate gap versus the same-tournament field is near zero.",
        "decision_rule": "GREEN if the 2002-2022 per-tournament host win-rate gap is below +10 percentage points and the 2010-2022 sensitivity is not positive.",
        "result": metrics.to_dict(orient="records"),
        "n_tournaments": int(gaps["year"].nunique()),
        "n_host_team_matches": int(gaps["host_matches"].sum()),
        "multiple_comparisons_family_size": 1,
        "seed": RNG_SEED,
        "dataset": "piterfm/fifa-football-world-cup",
        "source_file": CSV_NAME,
    }
    (ARTIFACT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
