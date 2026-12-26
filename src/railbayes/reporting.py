"""
Statistics tables and figures shared by the simulation studies.

Every study produces one result row per fit, with the true and estimated
lambda and q, their 95% credible intervals and Gelman-Rubin statistics.
`xcol` is the design variable that changes along the horizontal axis:
the perfect-inspection period r for BDA-P, the number of inspections s
for BDA-U.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")                                        # headless
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

GR_CUTOFF = 1.05                                             # convergence threshold used in the paper

# Colours: steel blue and firebrick as in the paper, teal as the third.
# Firebrick sits between the two cool colours so neighbours are easy to tell apart.
STEELBLUE, FIREBRICK, TEAL = "#4682b4", "#b22222", "#2a9d8f"
PRIOR_ORDER = ["weak", "baseline", "strong"]
PRIOR_LABELS = {"weak": "Weakly informative prior", "baseline": "Baseline prior",
                "strong": "Strongly informative prior"}
PRIOR_COLORS = {"weak": STEELBLUE, "baseline": FIREBRICK, "strong": TEAL}
CHAIN_COLORS = [STEELBLUE, FIREBRICK]

INK, INK_SOFT, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_CMAP = LinearSegmentedColormap.from_list(                # one hue family, light -> dark
    "GreenBlue", [(188 / 255, 228 / 255, 216 / 255), (44 / 255, 89 / 255, 133 / 255)], N=256)

PROB_LABELS = {"q": "True detection probability $q$", "p": "True zero-inflation probability $p$"}


def metrics(prob="q"):
    """column -> (title, colour-bar label, number format, fixed upper limit or None)"""
    return {
        "lambda_coverage": ("Share of runs with λ inside the 95% credible interval", "Coverage", "{:.2f}", 1.0),
        f"{prob}_coverage": (f"Share of runs with {prob} inside the 95% credible interval", "Coverage", "{:.2f}", 1.0),
        "lambda_mape": ("MAPE of λ (%)", "MAPE (%)", "{:.1f}", None),
        f"{prob}_mae": (f"MAE of {prob}", "MAE", "{:.2f}", None),
    }


METRICS = metrics("q")


def apply_style():
    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK_SOFT,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "axes.titlesize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
    })


apply_style()


# =============================================================================
# Statistics
# =============================================================================

def load_results(results_dir, prefix, prob="q"):
    all_name = f"{prefix}_results_all.csv"
    files = [p for p in sorted(Path(results_dir).glob(f"{prefix}_results_*.csv")) if p.name != all_name]
    if not files:
        raise SystemExit(f"No {prefix}_results_<size>.csv files in {results_dir}")
    df = pd.concat([pd.read_csv(p, on_bad_lines="skip") for p in files], ignore_index=True)
    return add_metrics(df, prob)


def add_metrics(df, prob="q"):
    """Adds coverage, absolute and percentage errors and convergence to a table of fits."""
    df = df.copy()
    true = f"{prob}_true"
    df[true] = df[true].round(4)
    df["lambda_covered"] = df["lambda_true"].between(df["lambda_ci_lower"], df["lambda_ci_upper"])
    df[f"{prob}_covered"] = df[true].between(df[f"{prob}_ci_lower"], df[f"{prob}_ci_upper"])
    df["lambda_ape"] = 100 * (df["lambda_est"] - df["lambda_true"]).abs() / df["lambda_true"]
    df[f"{prob}_ae"] = (df[f"{prob}_est"] - df[true]).abs()
    df[f"{prob}_ape"] = 100 * df[f"{prob}_ae"] / df[true]
    df["converged"] = (df["GR_lambda"] < GR_CUTOFF) & (df[f"GR_{prob}"] < GR_CUTOFF)
    return df


def summarise(df, keys, prob="q"):
    return df.groupby(keys, as_index=False).agg(**{
        "runs": (f"{prob}_ae", "size"),
        "lambda_mape": ("lambda_ape", "mean"),
        "lambda_coverage": ("lambda_covered", "mean"),
        f"{prob}_mae": (f"{prob}_ae", "mean"),
        f"{prob}_mape": (f"{prob}_ape", "mean"),
        f"{prob}_coverage": (f"{prob}_covered", "mean"),
        "converged": ("converged", "mean"),
        "seconds": ("seconds", "mean"),
    })


def add_regret(cell, xcol, prob="q"):
    """Regret of the error in the probability: MAE minus the best MAE over `xcol` for the same (lambda, prior, true value)."""
    best = cell.groupby(["lambda_true", "prior_type", f"{prob}_true"])[f"{prob}_mae"].transform("min")
    return cell.assign(**{f"{prob}_mae_regret": cell[f"{prob}_mae"] - best})


def summary_tables(df, xcol, out, prob="q"):
    """
    Writes the summary tables and returns (overall, cell, by_x).
    `xcol` is the second design variable (r or s); None when there is none,
    in which case by_x is None.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    overall = summarise(df, ["lambda_true", "prior_type"], prob)
    overall.to_csv(out / "summary_overall.csv", index=False)
    if xcol is None:
        cell = summarise(df, ["lambda_true", "prior_type", f"{prob}_true"], prob)
        cell.to_csv(out / "summary_by_cell.csv", index=False)
        return overall, cell, None
    cell = add_regret(summarise(df, ["lambda_true", "prior_type", f"{prob}_true", xcol], prob), xcol, prob)
    by_x = cell.groupby(["lambda_true", "prior_type", xcol], as_index=False)[
        ["lambda_mape", "lambda_coverage", f"{prob}_mae", f"{prob}_mape", f"{prob}_coverage",
         f"{prob}_mae_regret", "converged"]].mean()
    cell.to_csv(out / "summary_by_cell.csv", index=False)
    by_x.to_csv(out / f"summary_by_{xcol}.csv", index=False)
    return overall, cell, by_x


def print_overall(overall, prob="q"):
    show = overall.copy()
    for c in ("lambda_coverage", f"{prob}_coverage", "converged"):
        show[c] = (100 * show[c]).round(1)
    show = show.rename(columns={"lambda_mape": "λ MAPE %", "lambda_coverage": "λ cover %", f"{prob}_mae": f"{prob} MAE",
                                f"{prob}_mape": f"{prob} MAPE %", f"{prob}_coverage": f"{prob} cover %",
                                "converged": f"R-hat<{GR_CUTOFF} %", "seconds": "sec/fit"})
    print(show.round(4).to_string(index=False))


# =============================================================================
# Figures
# =============================================================================

def fmt_number(v):
    return f"{v:g}"


def heatmap(pivot, title, cbar_label, fmt, vmax, xlabel, path, ylabel=PROB_LABELS["q"]):
    values = pivot.to_numpy(dtype=float)
    nrows, ncols = values.shape
    fig, ax = plt.subplots(figsize=(max(6.0, 0.52 * ncols + 2.2), max(3.5, 0.36 * nrows + 1.6)))
    im = ax.imshow(values, cmap=SEQ_CMAP, vmin=0.0, vmax=vmax, aspect="auto")
    for i in range(nrows):
        for j in range(ncols):
            v = values[i, j]
            if np.isfinite(v):
                dark_cell = (v / vmax if vmax else 0) > 0.55
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.5,
                        color="white" if dark_cell else INK)
    ax.set_xticks(range(ncols), [str(c) for c in pivot.columns])
    ax.set_yticks(range(nrows), [f"{q:g}" for q in pivot.index])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(cbar_label)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_heatmaps(cell, xcol, xlabel, out_dir, prob="q"):
    """True probability (rows) by `xcol` (columns), one file per metric, lambda and prior. Returns the file count."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for lam, by_lam in cell.groupby("lambda_true"):
        for metric, (title, cbar, fmt, fixed_max) in metrics(prob).items():
            # one scale per (lambda, metric), shared by the three priors so they can be compared
            vmax = fixed_max or max(float(np.nanmax(by_lam[metric])) * 1.02, 1e-9)
            for prior, sub in by_lam.groupby("prior_type"):
                pivot = sub.pivot(index=f"{prob}_true", columns=xcol, values=metric).sort_index(ascending=False)
                heatmap(pivot, f"{title}\nλ = {fmt_number(lam)} per day·km, {PRIOR_LABELS[prior].lower()}",
                        cbar, fmt, vmax, xlabel, out_dir / f"{metric}_lambda{fmt_number(lam)}_{prior}.png",
                        ylabel=PROB_LABELS[prob])
                n += 1
    return n


def regret_plot(by_x, xcol, xlabel, xsymbol, prior, path):
    sub = by_x[by_x["prior_type"] == prior]
    lams = sorted(sub["lambda_true"].unique())
    fig, axes = plt.subplots(1, len(lams), figsize=(5.6 * len(lams), 3.6), squeeze=False)
    for ax, lam in zip(axes[0], lams):
        d = sub[sub["lambda_true"] == lam].sort_values(xcol)
        x = np.arange(len(d))
        ax.plot(x, d["q_mae_regret"], color=STEELBLUE, linewidth=2, marker="o", markersize=5)
        best = int(d[xcol].iloc[int(np.argmin(d["q_mae_regret"].to_numpy()))])
        ax.set_xticks(x, d[xcol].astype(int), rotation=90 if len(d) > 12 else 0)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Average regret of MAE in $q$")
        ax.set_title(f"λ = {fmt_number(lam)} per day·km (lowest at {xsymbol} = {best})", loc="left")
    fig.suptitle(f"Average regret of the $q$ error by {xsymbol} ({PRIOR_LABELS[prior].lower()})", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def sensitivity_plot(cell, xcol, xvalue, xsymbol, q, path):
    """Prior sensitivity at one value of `xcol` and one true q. Returns False if there is no data."""
    sub = cell[(cell[xcol] == xvalue) & np.isclose(cell["q_true"], q)]
    if sub.empty:
        return False
    lams = sorted(sub["lambda_true"].unique())
    priors = [p for p in PRIOR_ORDER if p in set(sub["prior_type"])]
    panels = [("lambda_mape", "MAPE of λ (%)", None), ("q_mae", "MAE of $q$", None),
              ("lambda_coverage", "λ inside the 95% credible interval (%)", 100),
              ("q_coverage", "$q$ inside the 95% credible interval (%)", 100)]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7))
    width = 0.8 / len(priors)
    for ax, (col, title, top) in zip(axes.ravel(), panels):
        scale = 100 if top else 1
        for i, prior in enumerate(priors):
            d = sub[sub["prior_type"] == prior].set_index("lambda_true").reindex(lams)
            xs = np.arange(len(lams)) + (i - (len(priors) - 1) / 2) * width
            bars = ax.bar(xs, d[col] * scale, width=width, color=PRIOR_COLORS[prior],
                          edgecolor="white", linewidth=1.5, label=PRIOR_LABELS[prior])
            labels = [f"{v:.0f}" if top else f"{v:.2g}" for v in d[col] * scale]
            ax.bar_label(bars, labels=labels, fontsize=8, color=INK, padding=2)
        ax.set_xticks(np.arange(len(lams)), [fmt_number(v) for v in lams])
        ax.set_xlabel("λ (per day·km)")
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 112 if top else None)
        ax.margins(y=0.15)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(priors), frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"Prior sensitivity at {xsymbol} = {xvalue}, $q$ = {q:g}", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return True


def lines_by_true_value(cell, prob, path):
    """
    For studies with no second design variable (ZIA): the four metrics against
    the true probability, one line per prior, one row of panels per lambda.
    """
    lams = sorted(cell["lambda_true"].unique())
    priors = [p for p in PRIOR_ORDER if p in set(cell["prior_type"])]
    panels = [("lambda_mape", "MAPE of λ (%)", 1, None), (f"{prob}_mae", f"MAE of ${prob}$", 1, None),
              ("lambda_coverage", "λ inside the 95% interval (%)", 100, 105),
              (f"{prob}_coverage", f"${prob}$ inside the 95% interval (%)", 100, 105)]
    fig, axes = plt.subplots(len(lams), 4, figsize=(15, 3.4 * len(lams)), squeeze=False)
    for row, lam in enumerate(lams):
        sub = cell[cell["lambda_true"] == lam]
        for ax, (col, title, scale, top) in zip(axes[row], panels):
            for prior in priors:
                d = sub[sub["prior_type"] == prior].sort_values(f"{prob}_true")
                ax.plot(d[f"{prob}_true"], d[col] * scale, color=PRIOR_COLORS[prior], linewidth=2,
                        marker="o", markersize=4, label=PRIOR_LABELS[prior])
            if top:
                ax.axhline(95, color=INK_SOFT, linewidth=0.8, linestyle=":")
            ax.set_ylim(0, top)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.set_xlabel(PROB_LABELS[prob])
            ax.set_title(f"{title}\nλ = {fmt_number(lam)} per day·km", loc="left")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(priors), frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
