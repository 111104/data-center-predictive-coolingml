"""Figure 2 from the archived FULL regime summaries. Run from any directory."""
from pathlib import Path
import csv
from math import isclose, isfinite
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("Ridge", "LSTM", "GRU", "TCN")
M1 = ("idle", "moderate", "high", "stable", "transitional", "post-hoc large change")
M2 = ("stable (<1 °C)", "moderate (1-3 °C)", "transient (>=3 °C)")


def panel(first):
    path, horizon, groups, field, count, metric = (
        ("M1/error_by_regime.csv", 10, M1, "group", "n_windows", "RMSE_mean")
        if first else ("M2/analysis/errors_by_regime_variantB.csv", 60, M2, "regime", "n", "RMSE"))
    with (ROOT / "results" / path).open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["horizon_min"]) == horizon]
    data = []
    for group in groups:
        selected = [r for r in rows if r[field] == group]
        by_model = {r["model"]: r for r in selected}
        if len(selected) != 5 or set(by_model) != {*MODELS, "Persistence"}:
            raise ValueError(f"Missing or duplicate model in {group}")
        base = float(by_model["Persistence"][metric])
        n = int(by_model["Persistence"][count])
        if not isfinite(base) or base <= 0 or n <= 0 or any(int(r[count]) != n for r in selected):
            raise ValueError(f"Inconsistent group {group}")
        values = []
        for model in MODELS:
            r = by_model[model]
            delta = 100 * (float(r[metric]) / base - 1)
            if not isfinite(delta) or delta < -100:
                raise ValueError(group)
            sd = None
            if first:
                if not isclose(delta, float(r["RMSE_vs_persistence_pct"]), abs_tol=1e-8):
                    raise ValueError("Unexpected M1 baseline")
                if model != "Ridge":
                    # Deterministic denominator, sample SD already computed across seeds.
                    sd = 100 * float(r["RMSE_std"]) / base
                    if int(r["n_seeds"]) != 5 or not isfinite(sd) or sd < 0:
                        raise ValueError("Invalid M1 uncertainty")
            values.append((delta, sd))
        data.append((n, values))
    total = sum(n for n, _ in data[:3])
    if total != (24648 if first else 8767) or (first and sum(n for n, _ in data[3:5]) != total):
        raise ValueError("Unexpected test window counts")
    return [(100*n/total, values) for n, values in data]


def main():
    plt.rcParams.update({"font.size": 8, "svg.hashsalt": "ieee-dg-fig2", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False})
    fig, axes = plt.subplots(2, figsize=(7.1, 4.95), gridspec_kw={"height_ratios": [1.3, 1]})
    fig.subplots_adjust(left=.10, right=.985, bottom=.116, top=.87, hspace=.63)
    for first, ax, title, labels in [
        (True, axes[0], "(a)  GPU power · M1 · 10 min",
         ["Idle load", "Moderate load", "High load", "Stable\nhistory", "Transitional\nhistory", "Realized large\nchanges (post hoc)"]),
        (False, axes[1], "(b)  Coolant return temperature · M2 · variant B · 60 min",
         ["Stable", "Moderate", "Transitional"])]:
        data = panel(first)
        if first:
            ax.axvspan(4.5, 5.5, color="#ededed", zorder=-2)
            ax.axvline(2.5, color=".7", lw=.6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=".87", lw=.5)
        ax.axhline(0, color=".18", lw=.8)
        for j, (model, color, hatch) in enumerate(zip(MODELS, ["#687381","#E69F00","#0072B2","#009E73"], ["", "//", "", ".."])):
            y, err = zip(*(v[j] for _, v in data))
            ax.bar([i+(j-1.5)*.183 for i in range(len(data))], y, width=.166,
                   yerr=err if first and j else None, error_kw=dict(lw=.75, capsize=1.7, capthick=.7),
                   color=color, edgecolor="#222", linewidth=.35, hatch=hatch, label=model)
        ax.set_xticks(range(len(data)), [f"{label}\n{share:.1f}%" for label,(share,_) in zip(labels,data)])
        ax.set_xlim(-.5,len(data)-.5)
        ax.set_ylabel("ΔRMSE (%)")
        ax.set_title(title, loc="left", fontsize=9, weight="bold")
        ax.yaxis.set_major_locator(MultipleLocator(10 if first else 5))
        ax.tick_params(length=0, pad=4)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    for ext in ("png","svg"):
        fig.savefig(ROOT / "figures" / ("fig2_regimes."+ext), dpi=300, metadata={"Date":None})
    plt.close(fig)


if __name__ == "__main__":
    main()
