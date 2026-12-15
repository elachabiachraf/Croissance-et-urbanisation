"""
Economic growth and urbanisation: correlation, timing and the French case
=========================================================================

Data: World Bank, World Development Indicators (WDI), read from the
open-numbers mirror of the WDI on GitHub (data/raw/, see download_data.py).

Analyses
--------
1. Levels   : urban share vs log GDP per capita, cross-section of the latest year.
2. Rates    : change in urban share vs average growth, 1990 to the latest year.
3. Timing   : five-year panel with country and period fixed effects. Does past
              growth predict later urbanisation (H1), or the reverse (H2)?
4. France   : Granger causality tests on annual data, with stationarity checks.

Usage:  python src/analysis.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.tsa.stattools import adfuller, grangercausalitytests

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"

SERIES = {
    "sp_urb_totl_in_zs": "urban",     # urban population, % of total
    "ny_gdp_pcap_kd": "gdppc",        # GDP per capita, constant 2015 US$
    "ny_gdp_pcap_pp_kd": "gdppc_ppp", # GDP per capita, PPP constant international $
    "sp_pop_totl": "pop",             # total population
}
MIN_POP = 1_000_000                   # drop micro-states (urban by construction)
LAST_YEAR = 2023                      # latest year with complete WDI coverage
REGION_NAMES = {
    "east_asia_pacific": "East Asia & Pacific",
    "europe_central_asia": "Europe & Central Asia",
    "america": "Americas",
    "middle_east_north_africa": "Middle East & N. Africa",
    "south_asia": "South Asia",
    "sub_saharan_africa": "Sub-Saharan Africa",
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_panel() -> pd.DataFrame:
    frames = []
    for code, name in SERIES.items():
        s = pd.read_csv(RAW / f"ddf--datapoints--{code}--by--geo--time.csv")
        frames.append(s.rename(columns={code: name}).set_index(["geo", "time"]))
    panel = pd.concat(frames, axis=1).reset_index()

    countries = pd.read_csv(RAW / "ddf--entities--geo--country.csv")
    countries = countries[countries["un_state"]][["country", "name", "world_6region"]]
    panel = panel.merge(countries, left_on="geo", right_on="country", how="inner").drop(columns="country")
    return panel


def large_countries(panel: pd.DataFrame, year: int) -> pd.Index:
    pop = panel.loc[panel["time"] == year].set_index("geo")["pop"]
    return pop[pop >= MIN_POP].index


# ---------------------------------------------------------------------------
# 1. Levels: urbanisation vs income
# ---------------------------------------------------------------------------
def levels(panel: pd.DataFrame, year: int) -> tuple[pd.DataFrame, float]:
    cs = panel[(panel["time"] == year) & panel["geo"].isin(large_countries(panel, year))]
    cs = cs.dropna(subset=["urban", "gdppc_ppp"]).copy()
    cs["log_gdppc"] = np.log(cs["gdppc_ppp"])
    return cs, cs["urban"].corr(cs["log_gdppc"])


def plot_levels(cs: pd.DataFrame, r: float, year: int) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for reg, g in cs.groupby("world_6region"):
        ax.scatter(g["gdppc_ppp"], g["urban"], s=np.sqrt(g["pop"]) / 120, alpha=0.6, label=REGION_NAMES.get(reg, reg))
    for iso in ["fra", "usa", "chn", "ind", "bra", "mar", "jpn"]:
        row = cs[cs["geo"] == iso]
        if not row.empty:
            ax.annotate(row["name"].iloc[0], (row["gdppc_ppp"].iloc[0], row["urban"].iloc[0]), fontsize=8, xytext=(4, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("GDP per capita, PPP (constant international $, log scale)")
    ax.set_ylabel("Urban population (% of total)")
    ax.set_title(f"Richer countries are more urban ({year}, r = {r:.2f})")
    ax.legend(fontsize=8, loc="lower right", markerscale=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "1_levels_urban_vs_income.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Rates: pace of urbanisation vs growth
# ---------------------------------------------------------------------------
def rates(panel: pd.DataFrame, start: int, end: int) -> tuple[pd.DataFrame, float]:
    keep = large_countries(panel, end)
    a = panel[panel["time"] == start].set_index("geo")
    b = panel[panel["time"] == end].set_index("geo")
    out = pd.DataFrame(
        {
            "d_urban": b["urban"] - a["urban"],
            "growth": (np.log(b["gdppc"]) - np.log(a["gdppc"])) / (end - start) * 100,
            "region": b["world_6region"],
            "name": b["name"],
        }
    ).loc[lambda d: d.index.isin(keep)].dropna()
    return out, out["d_urban"].corr(out["growth"])


def plot_rates(rt: pd.DataFrame, r: float, start: int, end: int) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for reg, g in rt.groupby("region"):
        ax.scatter(g["d_urban"], g["growth"], alpha=0.6, label=REGION_NAMES.get(reg, reg))
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel(f"Change in urban share, {start}-{end} (percentage points)")
    ax.set_ylabel("Average annual growth of GDP per capita (%)")
    ax.set_title(f"Urbanising faster does not mean growing faster (r = {r:.2f})")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "2_rates_urbanisation_vs_growth.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Timing test on a five-year panel
# ---------------------------------------------------------------------------
def timing_test(panel: pd.DataFrame, years: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Granger-style test with two-way fixed effects.

    dU(t) = a dU(t-1) + b dY(t-1) + country FE + period FE   -> b tests H1
    dY(t) = c dY(t-1) + d dU(t-1) + country FE + period FE   -> d tests H2

    dU = change in urban share (points), dY = growth of GDP per capita
    (log difference x 100) over each five-year period. Standard errors are
    clustered by country. Coefficients are also reported in standard
    deviations so that the two directions can be compared.
    """
    keep = large_countries(panel, years[-1])
    p = panel[panel["time"].isin(years) & panel["geo"].isin(keep)].sort_values(["geo", "time"]).copy()
    g = p.groupby("geo")
    p["dU"] = g["urban"].diff()
    p["dY"] = g["gdppc"].transform(lambda s: np.log(s).diff() * 100)
    g = p.groupby("geo")
    p["dU_lag"] = g["dU"].shift()
    p["dY_lag"] = g["dY"].shift()
    s = p.dropna(subset=["dU", "dY", "dU_lag", "dY_lag"]).copy()

    rows = []
    for label, y, x, own in [
        ("H1: past growth -> urbanisation", "dU", "dY_lag", "dU_lag"),
        ("H2: past urbanisation -> growth", "dY", "dU_lag", "dY_lag"),
    ]:
        m = smf.ols(f"{y} ~ {x} + {own} + C(geo) + C(time)", data=s).fit(cov_type="cluster", cov_kwds={"groups": s["geo"]})
        scale = s[x].std() / s[y].std()
        b, se = m.params[x], m.bse[x]
        rows.append(
            {
                "hypothesis": label,
                "coef": b,
                "std_err": se,
                "p_value": m.pvalues[x],
                "coef_std": b * scale,
                "ci95_low_std": (b - 1.96 * se) * scale,
                "ci95_high_std": (b + 1.96 * se) * scale,
                "n_obs": int(m.nobs),
                "n_countries": s["geo"].nunique(),
            }
        )
    return pd.DataFrame(rows), s


def plot_timing(res: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(res))
    err = [res["coef_std"] - res["ci95_low_std"], res["ci95_high_std"] - res["coef_std"]]
    ax.barh(y, res["coef_std"], xerr=err, color=["#2b6cb0", "#a0aec0"], capsize=6)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, [f"{h}\n(p = {p:.2f})" for h, p in zip(res["hypothesis"], res["p_value"])])
    ax.set_xlabel("Effect of a 1 SD increase in the earlier variable (in SD), 95% CI")
    ax.set_title("Which comes first? (five-year panel, two-way fixed effects)", fontsize=11)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "3_timing_test.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. France: annual Granger tests
# ---------------------------------------------------------------------------
def france_granger(panel: pd.DataFrame, max_lag: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    fr = panel[panel["geo"] == "fra"].set_index("time").sort_index()
    fr = fr.loc[:, ["urban", "gdppc"]].dropna()
    fr["dY"] = np.log(fr["gdppc"]).diff() * 100   # annual growth
    fr["dU"] = fr["urban"].diff()                 # annual change in urban share
    fr["ddU"] = fr["dU"].diff()                   # change of that change

    adf = pd.DataFrame(
        [{"series": c, "adf_p_value": adfuller(fr[c].dropna(), autolag="AIC")[1]} for c in ["dY", "dU", "ddU"]]
    )

    rows = []
    for u in ["dU", "ddU"]:
        data = fr[[u, "dY"]].dropna()
        for direction, cols in [("growth -> urbanisation", [u, "dY"]), ("urbanisation -> growth", ["dY", u])]:
            res = grangercausalitytests(data[cols], maxlag=max_lag)
            for lag in range(1, max_lag + 1):
                rows.append(
                    {
                        "urban_series": u,
                        "direction": direction,
                        "lags": lag,
                        "F_p_value": res[lag][0]["ssr_ftest"][1],
                        "n_years": len(data),
                    }
                )
    return adf, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    panel = load_panel()

    last = LAST_YEAR

    cs, r_lvl = levels(panel, last)
    plot_levels(cs, r_lvl, last)

    rt, r_rate = rates(panel, 1990, last)
    plot_rates(rt, r_rate, 1990, last)

    years = list(range(1970, 2021, 5))                    # 1970, 1975, ..., 2020
    timing, sample = timing_test(panel, years)
    plot_timing(timing)

    # Robustness: shift the five-year grid by one to four years
    robust = []
    for start in range(1970, 1975):
        grid = list(range(start, start + 51, 5))
        res, _ = timing_test(panel, grid)
        res.insert(0, "periods", f"{grid[0]}-{grid[-1]}")
        robust.append(res)
    robust = pd.concat(robust, ignore_index=True)

    adf, granger = france_granger(panel)

    summary = pd.DataFrame(
        [
            ("Levels", f"corr(urban share, log GDP pc PPP), {last}", round(r_lvl, 2), len(cs)),
            ("Rates", f"corr(change in urban share, avg growth), 1990-{last}", round(r_rate, 2), len(rt)),
        ],
        columns=["analysis", "statistic", "value", "n_countries"],
    )
    summary.to_csv(TAB / "correlations.csv", index=False)
    timing.round(4).to_csv(TAB / "timing_test.csv", index=False)
    robust.round(4).to_csv(TAB / "timing_test_robustness.csv", index=False)
    adf.round(4).to_csv(TAB / "france_adf.csv", index=False)
    granger.round(4).to_csv(TAB / "france_granger.csv", index=False)

    pd.set_option("display.width", 140)
    print(summary.to_string(index=False), "\n")
    print(f"Timing test, periods {years[0]}-{years[-1]}:\n", timing.round(3).to_string(index=False), "\n")
    print("Robustness to the grid:\n", robust[["periods", "hypothesis", "coef_std", "p_value", "n_obs"]].round(3).to_string(index=False), "\n")
    print("France, ADF p-values:\n", adf.round(3).to_string(index=False), "\n")
    print("France, Granger F-test p-values:\n", granger.pivot_table(index=["urban_series", "direction"], columns="lags", values="F_p_value").round(3))


if __name__ == "__main__":
    main()
