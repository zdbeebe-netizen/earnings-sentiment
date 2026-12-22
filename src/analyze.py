"""Step 3: do the scores predict returns?

- Information coefficient (IC): Spearman rank correlation between a score and the
  stock's abnormal return (return minus SPY). Computed within each calendar quarter,
  then averaged, so we compare companies reporting in the same market environment.
- Quintile returns: sort releases into 5 groups by score, average return per group.
- Cumulative abnormal return (CAR) path for the top and bottom quintile.
- Long/short: each quarter, long the top quintile and short the bottom.

Output: data/results.json and PNG charts in charts/.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import BENCHMARK, CHARTS, DATA, HORIZONS

SIGNALS = {
    "llm_reaction": "LLM forecast",
    "llm_tone": "LLM tone",
    "surprise_num": "LLM beat/miss",
    "guidance_num": "LLM guidance",
    "lm_net_tone": "Word-list tone",
}
PRIMARY = ("llm_reaction", "lm_net_tone")  # the head-to-head comparison
COLORS = {"llm_reaction": "#2a78d6", "lm_net_tone": "#eb6834"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
})


def quarterly_ic(df, sig, target):
    """Mean of per-quarter Spearman ICs, with t-stat across quarters."""
    ics = []
    for _, g in df.dropna(subset=[sig, target]).groupby("quarter"):
        if len(g) >= 10 and g[sig].nunique() > 1:
            ics.append(stats.spearmanr(g[sig], g[target])[0])
    ics = np.array(ics)
    if len(ics) < 2:
        return {"ic": np.nan, "t": np.nan, "n_quarters": len(ics)}
    return {"ic": ics.mean(), "t": ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics)),
            "n_quarters": len(ics), "hit_rate": float((ics > 0).mean())}


def pooled_ic(df, sig, target):
    d = df.dropna(subset=[sig, target])
    rho, p = stats.spearmanr(d[sig], d[target])
    return {"ic": rho, "p": p, "n": len(d)}


def add_quintiles(df, sig):
    """Quintile within each quarter (1 = most negative score, 5 = most positive)."""
    def q(s):
        r = s.rank(method="first")
        return pd.qcut(r, 5, labels=False) + 1 if s.notna().sum() >= 10 else pd.Series(np.nan, index=s.index)
    return df.groupby("quarter")[sig].transform(q)


def long_short(df, sig, target="abret_5d"):
    df = df.assign(qn=add_quintiles(df, sig)).dropna(subset=["qn", target])
    spreads = df.groupby("quarter").apply(
        lambda g: g.loc[g.qn == 5, target].mean() - g.loc[g.qn == 1, target].mean())
    spreads = spreads.dropna()
    t = spreads.mean() / spreads.std(ddof=1) * np.sqrt(len(spreads))
    return {"mean_spread": spreads.mean(), "t": t, "hit_rate": float((spreads > 0).mean()),
            "n_quarters": len(spreads), "by_quarter": {str(k): v for k, v in spreads.items()}}


def car_paths(df, prices, sig, window=(-5, 20)):
    """Average cumulative abnormal return path around t0 for each quintile."""
    df = df.assign(qn=add_quintiles(df, sig)).dropna(subset=["qn"])
    sessions = prices.index
    rets = prices.pct_change()
    ab = rets.sub(rets[BENCHMARK], axis=0)
    paths = {q: [] for q in range(1, 6)}
    for e in df.itertuples():
        if e.ticker not in ab:
            continue
        i0 = sessions.get_loc(e.t0)
        lo, hi = i0 + window[0], i0 + window[1]
        if lo < 1 or hi >= len(sessions):
            continue
        seg = ab[e.ticker].iloc[lo:hi + 1].fillna(0).values
        car = np.cumsum(seg)
        car = car - car[-window[0] - 1]  # zero at the close before t0
        paths[int(e.qn)].append(car)
    days = list(range(window[0], window[1] + 1))
    return days, {q: np.mean(v, axis=0) for q, v in paths.items() if v}


def chart_quintiles(qret):
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(11, 3.6), sharey=False)
    w = 0.38
    for ax, h in zip(axes, HORIZONS):
        for k, sig in enumerate(PRIMARY):
            vals = [qret[sig][f"abret_{h}d"][q] * 100 for q in range(1, 6)]
            x = np.arange(5) + (k - 0.5) * w
            ax.bar(x, vals, width=w - 0.04, color=COLORS[sig], label=SIGNALS[sig])
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_xticks(range(5), ["Q1\nmost neg", "Q2", "Q3", "Q4", "Q5\nmost pos"])
        ax.set_title(f"{h}-day abnormal return", color=INK, fontsize=11, loc="left")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.1f}%")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Average return vs. SPY by score quintile", color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(CHARTS / "quintiles.png", dpi=160)
    plt.close(fig)


def chart_car(days, paths_by_sig):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, sig in zip(axes, PRIMARY):
        paths = paths_by_sig[sig]
        ax.plot(days, paths[5] * 100, color="#2a78d6", linewidth=2, label="Top quintile")
        ax.plot(days, paths[1] * 100, color="#eb6834", linewidth=2, label="Bottom quintile")
        ax.axvline(0, color=INK2, linewidth=0.8, linestyle="--")
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_title(SIGNALS[sig], color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Trading days from release")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.1f}%")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Cumulative abnormal return around the release", color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(CHARTS / "car_paths.png", dpi=160)
    plt.close(fig)


def chart_ic(ic_table):
    sigs = [s for s in SIGNALS if s in ic_table]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.8 / len(HORIZONS)
    shades = ["#9ec5f4", "#3987e5", "#184f95"]  # sequential blue: short -> long horizon
    for k, h in enumerate(HORIZONS):
        vals = [ic_table[s][f"abret_{h}d"]["ic"] for s in sigs]
        ax.bar(np.arange(len(sigs)) + (k - 1) * w, vals, width=w - 0.03, color=shades[k], label=f"{h}-day")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(range(len(sigs)), [SIGNALS[s] for s in sigs])
    ax.set_ylabel("Mean quarterly IC")
    ax.legend(frameon=False, title="Horizon", ncol=3, loc="upper right")
    ax.set_title("Information coefficient by signal", color=INK, fontsize=13, loc="left")
    fig.tight_layout()
    fig.savefig(CHARTS / "ic.png", dpi=160)
    plt.close(fig)


def examples(df, k=3):
    """A few of the most bullish and bearish LLM calls, with what actually happened."""
    if "llm_reaction" not in df or "rationale" not in df:
        return []
    d = df.dropna(subset=["llm_reaction", "abret_5d", "rationale"])
    # One release per company so the examples aren't all the same stock.
    bull = d.sort_values(["llm_reaction", "llm_tone"], ascending=False).drop_duplicates("ticker").head(k)
    bear = d.sort_values(["llm_reaction", "llm_tone"]).drop_duplicates("ticker").head(k)
    picks = pd.concat([bull, bear])
    return [{"ticker": r.ticker, "date": str(r.t0.date()), "forecast": int(r.llm_reaction),
             "tone": int(r.llm_tone), "guidance": r.guidance,
             "surprise": r.results_vs_expectations, "rationale": r.rationale,
             "abret_5d": float(r.abret_5d)} for r in picks.itertuples()]


def main():
    df = pd.read_parquet(DATA / "scored.parquet")
    prices = pd.read_parquet(DATA / "prices.parquet")
    df["quarter"] = pd.PeriodIndex(df["t0"], freq="Q").astype(str)
    sigs = [s for s in SIGNALS if s in df and df[s].notna().any()]
    targets = [f"abret_{h}d" for h in HORIZONS]

    ic_table = {s: {t: quarterly_ic(df, s, t) for t in targets} for s in sigs}
    pooled = {s: {t: pooled_ic(df, s, t) for t in targets} for s in sigs}
    qret = {}
    for s in sigs:
        qn = add_quintiles(df, s)
        qret[s] = {t: df.groupby(qn)[t].mean().to_dict() for t in targets}
    ls = {s: long_short(df, s) for s in sigs}
    ic_by_year = {s: {str(y): pooled_ic(g, s, "abret_5d")["ic"]
                      for y, g in df.groupby(df["t0"].dt.year)} for s in sigs}

    primary = [s for s in PRIMARY if s in sigs]
    if len(primary) == 2:
        chart_quintiles(qret)
        days, paths = None, {}
        for s in primary:
            days, paths[s] = car_paths(df, prices, s)
        chart_car(days, paths)
        car_out = {s: {str(q): list(map(float, v)) for q, v in paths[s].items()} for s in primary}
    else:
        car_out, days = {}, []
    chart_ic(ic_table)

    # Agreement between the two methods.
    corr = df[sigs].corr(method="spearman").round(3).to_dict() if len(sigs) > 1 else {}

    # Tradeability: does the score predict returns AFTER the first reaction day?
    # Enter at the close of day 0 (once the news is public and priced once), hold h days.
    df = add_drift(df, prices)
    drift_targets = [f"drift_{h}d" for h in (5, 20)]
    drift_ic = {s: {t: quarterly_ic(df, s, t) for t in drift_targets} for s in sigs}
    drift_ls = {s: long_short(df, s, "drift_5d") for s in sigs}
    # Leakage check: the most recent half-year, closest to (or after) the model's training cutoff.
    recent = df[df["t0"] >= df["t0"].max() - pd.Timedelta(days=183)]
    recent_ic = {s: {t: pooled_ic(recent, s, t) for t in ("abret_1d", "abret_5d", "drift_5d")} for s in sigs}

    results = {
        "n_events": int(len(df)), "n_tickers": int(df["ticker"].nunique()),
        "date_range": [str(df["t0"].min().date()), str(df["t0"].max().date())],
        "signals": {s: SIGNALS[s] for s in sigs},
        "ic": ic_table, "pooled_ic": pooled, "quintile_returns": qret,
        "long_short_5d": ls, "ic_by_year_5d": ic_by_year,
        "car_days": days, "car_paths": car_out, "signal_corr": corr,
        "llm_categories": {c: df[c].value_counts().to_dict()
                           for c in ("guidance", "results_vs_expectations") if c in df},
        "examples": examples(df),
        "drift_ic": drift_ic, "drift_long_short_5d": drift_ls,
        "recent": {"start": str(recent["t0"].min().date()), "n": int(len(recent)), "ic": recent_ic},
    }
    (DATA / "results.json").write_text(json.dumps(results, indent=2, default=float))

    print(f"\n{len(df)} releases, {df.ticker.nunique()} tickers, {results['date_range']}")
    print("\nMean quarterly IC (t-stat):")
    for s in sigs:
        row = "  ".join(f"{t}: {ic_table[s][t]['ic']:+.3f} ({ic_table[s][t]['t']:+.1f})" for t in targets)
        print(f"  {SIGNALS[s]:<16} {row}")
    print("\nLong/short top-minus-bottom quintile, 5-day abnormal return:")
    for s in sigs:
        print(f"  {SIGNALS[s]:<16} {ls[s]['mean_spread']*100:+.2f}%  t={ls[s]['t']:+.1f}  "
              f"hit={ls[s]['hit_rate']:.0%}  over {ls[s]['n_quarters']} quarters")
    print("\nTradeable drift (enter at day-0 close) - IC (t) and 5d long/short:")
    for s in sigs:
        row = "  ".join(f"{t}: {drift_ic[s][t]['ic']:+.3f} ({drift_ic[s][t]['t']:+.1f})" for t in drift_targets)
        print(f"  {SIGNALS[s]:<16} {row}  L/S {drift_ls[s]['mean_spread']*100:+.2f}% t={drift_ls[s]['t']:+.1f}")
    print(f"\nRecent {results['recent']['n']} releases since {results['recent']['start']} (pooled IC):")
    for s in sigs:
        print(f"  {SIGNALS[s]:<16} " + "  ".join(f"{t}: {v['ic']:+.3f} (p={v['p']:.3f})" for t, v in recent_ic[s].items()))


def add_drift(df, prices):
    """Abnormal return from the close of day 0 to the close h sessions later."""
    sessions = prices.index
    out = {f"drift_{h}d": [] for h in (5, 20)}
    for e in df.itertuples():
        i0 = sessions.get_loc(e.t0)
        for h in (5, 20):
            j = i0 + h
            if e.ticker not in prices or j >= len(sessions):
                out[f"drift_{h}d"].append(np.nan)
                continue
            px, bm = prices[e.ticker], prices[BENCHMARK]
            out[f"drift_{h}d"].append((px.iloc[j] / px.iloc[i0] - 1) - (bm.iloc[j] / bm.iloc[i0] - 1))
    return df.assign(**out)


if __name__ == "__main__":
    main()
