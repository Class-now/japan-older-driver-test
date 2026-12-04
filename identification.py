"""Population-rate contrasts and bounds on effects of targeted licensing.

Run build_population.py first, then:
  ASA_TSIG_DATA=<source folder> python identification.py --rebuild-counts
  ASA_TSIG_DATA=<source folder> python identification.py
The first invocation checks the existing 65–74 / 75+ panel against NPA microdata
and writes a small 55–64 crash panel. Later runs use the checked-in panels.
"""
import argparse
import json
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import norm, t as student_t

import run

OUT = Path(run.OUT)
AGES = ("55-64", "65-74", "75+")
MONTHS = pd.date_range("2019-01", "2025-12", freq="MS")
FIRST_BLOCK = pd.Timestamp("2019-05-01")
REFORM = pd.Timestamp("2022-05-01")
MAGNITUDES = (0, 0.25, 0.5, 1, 2)
SCENARIOS = {
    "public data": ((0, 0.25), (0, 1), (-0.05, 0.05)),
    "counts + risk model": ((0.05, 0.15), (0.45, 0.65), (-0.02, 0.02)),
    "linked records + design": ((0.10, 0.15), (0.55, 0.65), (-0.005, 0.005)),
    "high effective share": ((0.20, 0.30), (0.80, 1), (0, 0)),
}
AR_COEFFICIENTS = (0, .4, .7)


def load_counts(rebuild):
    panel = pd.read_csv(OUT / "panel.csv", dtype={"pref": str})
    keys = ["pref", "year", "month", "group"]
    alternate = OUT / "crashes_55_64.csv"
    if rebuild:
        raw = run.load_npa({"55": "55-64", **run.AGE_CODES})
        overlap = raw.loc[raw.group.ne("55-64"), keys + ["crashes", "fsi"]]
        pd.testing.assert_frame_equal(
            panel[overlap.columns].sort_values(keys).reset_index(drop=True),
            overlap.sort_values(keys).reset_index(drop=True),
        )
        raw.loc[raw.group.eq("55-64")].to_csv(alternate, index=False)
        print(f"NPA raw counts: {len(overlap)} existing cells match exactly")
    return pd.concat([panel, pd.read_csv(alternate, dtype={"pref": str})], ignore_index=True)


def attach_population(panel, annual, interpolation=True):
    expected = pd.MultiIndex.from_product(
        [sorted(run.NPA_TO_JIS_VALUES), range(2018, 2026), AGES],
        names=["pref", "year", "group"],
    )
    annual = annual.rename(columns={"age_group": "group"})
    stock = annual.set_index(expected.names)["pop"]
    if not stock.index.is_unique or set(stock.index) != set(expected):
        raise ValueError("Population file must contain one stock per prefecture, year and age group")
    if not np.isfinite(stock).all() or (stock <= 0).any():
        raise ValueError("Population stocks must be finite and positive")
    if interpolation:
        monthly = []
        for (pref, group), stocks in stock.groupby(["pref", "group"]):
            dates = pd.to_datetime(stocks.index.get_level_values("year").astype(str) + "-10-01")
            series = pd.Series(np.log(stocks.to_numpy()), index=dates).sort_index()
            expanded = series.reindex(series.index.union(MONTHS)).interpolate("time")
            monthly.append(pd.DataFrame({
                "pref": pref, "group": group, "year": MONTHS.year, "month": MONTHS.month,
                "pop": np.exp(expanded.loc[MONTHS].to_numpy()),
            }))
        joined = panel.merge(pd.concat(monthly), how="left",
                             on=["pref", "year", "month", "group"], validate="one_to_one")
    else:
        joined = panel.merge(annual, how="left", on=["pref", "year", "group"], validate="many_to_one")
    if len(joined) != 47 * 84 * len(AGES) or joined["pop"].isna().any():
        raise ValueError("Failed to match all 47 prefectures, 84 months and three age groups")
    return joined


def national(panel, exposure):
    totals = (panel.groupby(["year", "month", "group"])[["crashes", exposure]]
              .sum().unstack("group"))
    dates = pd.to_datetime(dict(year=totals.index.get_level_values("year"),
                                month=totals.index.get_level_values("month"), day=1))
    return totals.set_axis(dates)


def design(dates, bins, ref):
    """Intercept, two annual Fourier harmonics and non-reference bin indicators."""
    labels = sorted(set(bins) - {ref})
    phase = (dates.month.to_numpy() - 1) * 2 * np.pi / 12
    matrix = np.column_stack([
        np.ones(len(dates)), np.sin(phase), np.cos(phase), np.sin(2 * phase), np.cos(2 * phase),
        *(bins == block for block in labels),
    ])
    if np.linalg.matrix_rank(matrix) != matrix.shape[1]:
        raise ValueError("Calendar indicators and event bins are not jointly identified")
    return matrix, labels


def fit_hac(x, y, lags):
    y = np.asarray(y)
    inv = np.linalg.inv(x.T @ x)
    coefficients = inv @ x.T @ y
    score = x * (y - x @ coefficients)[:, None]
    meat = score.T @ score
    for lag in range(1, lags + 1):
        cross = score[lag:].T @ score[:-lag]
        meat += (1 - lag / (lags + 1)) * (cross + cross.T)
    cov = inv @ meat @ inv * len(y) / (len(y) - x.shape[1])
    return coefficients, cov


def weight_vertices(lower, upper):
    counts = np.array(list(product(*zip(lower, upper))))
    return counts / counts.sum(axis=1, keepdims=True)


def pre_difference(npre):
    return np.diff(np.vstack([np.eye(npre), np.zeros(npre)]), axis=0)


def contrast_se(contrast, cov):
    return np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", contrast, cov, contrast)))


def event_fit(dates, counts, exposure, comparison, policy=REFORM, lags=6):
    relative_month = (dates.year - policy.year) * 12 + dates.month - policy.month
    blocks = np.asarray(relative_month // 6)
    x, labels = design(dates, blocks, ref=-1)
    log_rates = np.log(counts / exposure)
    beta, cov = fit_hac(x, log_rates["75+"] - log_rates[comparison], lags)
    event = beta[5:]
    event_cov = cov[5:, 5:]
    event_se = np.sqrt(np.maximum(0, np.diag(event_cov)))
    npre = sum(b < 0 for b in labels)
    pre_diff = pre_difference(npre)
    pre_changes = pre_diff @ event[:npre]
    change_se = contrast_se(pre_diff, event_cov[:npre, :npre])

    # Factual weights are expected counts from the same seasonal/bin design.
    # The log fitted total in each post bin has a delta-method HAC standard error.
    older, older_cov = fit_hac(x, log_rates["75+"].to_numpy(), lags)
    fitted = np.exp(x @ older) * exposure["75+"].to_numpy()
    post_blocks = [b for b in labels if b >= 0]
    totals = np.array([fitted[blocks == b].sum() for b in post_blocks])
    gradients = np.array([
        np.average(x[blocks == b], weights=fitted[blocks == b], axis=0) for b in post_blocks
    ])
    weight_se = contrast_se(gradients, older_cov)

    # One joint region across adjacent pre differences, post contrasts and log weights.
    critical = norm.ppf(1 - .05 / (2 * (len(event) + len(totals))))
    post_radius = critical * event_se[npre:]
    weight_radius = critical * weight_se
    wt_vertices = weight_vertices(totals * np.exp(-weight_radius), totals * np.exp(weight_radius))

    step_x, _ = design(dates, np.asarray(relative_month >= 0), ref=False)
    step, step_cov = fit_hac(step_x, log_rates["75+"] - log_rates[comparison], lags)
    step_se = np.sqrt(step_cov[-1, -1])
    step_ci = tuple(np.expm1(step[-1] + np.array([-1, 1]) * norm.ppf(.975) * step_se))
    step_point = float(np.expm1(step[-1]))

    return {
        "step": {"point": step_point, "ci": step_ci, "log_hac_se": step_se},
        "events": [{"block": int(b), "log_gap": c, "hac_se": s}
                   for b, c, s in zip(labels, event, event_se)],
        "pre_change_joint_radius": critical * change_se,
        "post_gap_joint_radius": post_radius,
        "log_factual_weight_joint_radius": weight_radius,
        "fit": (pre_changes, critical * change_se, event[npre:], post_radius,
                totals / totals.sum(), wt_vertices),
        "post_counts_fitted": totals,
        "post_counts_observed": [int(counts.loc[blocks == b, "75+"].sum()) for b in post_blocks],
    }


def fit_gls(x, y, rho):
    """Exact covariance shape for stationary Gaussian AR(1) with specified rho."""
    y = np.asarray(y)
    scale = np.sqrt(1 - rho ** 2)
    wx = np.vstack([scale * x[0], x[1:] - rho * x[:-1]])
    wy = np.r_[scale * y[0], y[1:] - rho * y[:-1]]
    inv = np.linalg.inv(wx.T @ wx)
    beta = inv @ wx.T @ wy
    residual = wy - wx @ beta
    df = len(y) - x.shape[1]
    return beta, inv * (residual @ residual / df), df


def event_gaussian(dates, counts, exposure, comparison, rho):
    """Student t component bands with a specified Gaussian covariance shape.

    In contrast to the short-block HAC calculation, this pools information
    about the two error variances over all months. We bound each post fitted
    log rate before exponentiating and summing, so no delta method is needed.
    """
    relative_month = (dates.year - REFORM.year) * 12 + dates.month - REFORM.month
    blocks = np.asarray(relative_month // 6)
    x, labels = design(dates, blocks, ref=-1)
    npre = sum(b < 0 for b in labels)
    log_rates = np.log(counts / exposure)
    beta, cov, df = fit_gls(x, log_rates["75+"] - log_rates[comparison], rho)
    older, older_cov, _ = fit_gls(x, log_rates["75+"], rho)
    event, event_cov = beta[5:], cov[5:, 5:]
    contrast = pre_difference(npre)
    post = blocks >= 0
    month_design = x[post]
    critical = student_t.ppf(1 - .05 / (2 * (len(event) + post.sum())), df)
    log_count = month_design @ older + np.log(exposure.loc[post, "75+"].to_numpy())
    radius = critical * contrast_se(month_design, older_cov)
    post_blocks = blocks[post]
    totals = np.array([np.exp(log_count[post_blocks == j]).sum() for j in sorted(set(post_blocks))])
    count_lower = np.array([np.exp((log_count - radius)[post_blocks == j]).sum()
                            for j in sorted(set(post_blocks))])
    count_upper = np.array([np.exp((log_count + radius)[post_blocks == j]).sum()
                            for j in sorted(set(post_blocks))])
    return (contrast @ event[:npre],
            critical * contrast_se(contrast, event_cov[:npre, :npre]), event[npre:],
            critical * np.sqrt(np.maximum(0, np.diag(event_cov)[npre:])),
            totals / totals.sum(), weight_vertices(count_lower, count_upper))


def project_event(fit, magnitude, shock=0, sampling=True):
    """Project a joint rectangular region under the RR relative magnitude restriction.

    Pre contrasts are untreated drift. The biggest admissible adjacent pre change
    in the rectangle is attainable, and taking all post increments at the bound
    with the same sign is feasible. These paths extremize every post coefficient
    simultaneously. 'shock' bounds additional post log age contrasts per bin.
    """
    pre_changes, pre_radius, post, post_radius, weights, vertices = fit
    if not sampling:
        pre_radius = np.zeros_like(pre_radius)
        post_radius = np.zeros_like(post_radius)
        vertices = weights[None, :]
    worst_pre_step = np.max(np.abs(pre_changes) + pre_radius)
    deviation = np.arange(1, len(post) + 1) * magnitude * worst_pre_step + shock
    lower_log = post - post_radius - deviation
    upper_log = post + post_radius + deviation
    largest_counterfactual = np.max(vertices @ np.exp(-lower_log))
    smallest_counterfactual = np.min(vertices @ np.exp(-upper_log))
    return (float(1 / largest_counterfactual - 1), float(1 / smallest_counterfactual - 1))


def target_bounds(delta, share, uptake=(1, 1), other=(0, 0)):
    """Sharp interval for theta >= -1, conditional on rectangular scalar inputs.

    D = p*u*theta + (1-p)*gamma. For p*u>0 apply Charnes-Cooper with
    t=1/(p*u), P=p*t, Q=(1-p)*gamma*t. Variable order is (t,P,Q,theta).
    A zero denominator is flagged separately under the structural-zero
    assumption that this subgroup also produces zero crashes under reform.
    """
    dl, dh = delta
    pl, ph = share
    ul, uh = uptake
    gl, gh = other
    if not (-1 <= dl <= dh and 0 <= pl <= ph <= 1
            and 0 <= ul <= uh <= 1 and -1 <= gl <= gh):
        raise ValueError("Invalid bounds for crashes, share, exposure or spillover")
    zero_shares = share if ul == 0 else (0, 0) if pl == 0 else None
    result = {"positive_denominator": None, "zero_denominator_compatible": False}
    if zero_shares is not None:
        possibilities = [g * (1 - p) for g, p in product(other, zero_shares)]
        result["zero_denominator_compatible"] = max(dl, min(possibilities)) <= min(dh, max(possibilities))
    if ph == 0 or uh == 0:
        return result
    matrix = [[pl, -1, 0, 0], [-ph, 1, 0, 0],
              [0, ul, 0, 0], [0, -uh, 0, 0],
              [gl, -gl, -1, 0], [-gh, gh, 1, 0],
              [dl, 0, -1, -1], [-dh, 0, 1, 1]]
    rhs = [0, 0, 1, -1, 0, 0, 0, 0]
    bounds = [(0, None), (0, None), (None, None), (-1, None)]
    low = linprog([0, 0, 0, 1], A_ub=matrix, b_ub=rhs, bounds=bounds, method="highs")
    if low.status == 2:
        return result
    high = linprog([0, 0, 0, -1], A_ub=matrix, b_ub=rhs, bounds=bounds, method="highs")
    if not low.success or high.status not in (0, 3):
        raise RuntimeError(f"Target optimization failed: {low.message}; {high.message}")
    result["positive_denominator"] = (float(low.fun), float(-high.fun) if high.success else float("inf"))
    return result


def scenarios(delta):
    return {name: target_bounds(delta, *assumptions) for name, assumptions in SCENARIOS.items()}


def plot_frontier(hac, gaussian, path):
    p = np.linspace(0.001, 0.50, 600)
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.9), sharex=True, sharey=True,
                             layout="constrained")
    colors = {0.10: "#6b247e", 0.20: "#1d65a6", 0.30: "#13845d"}
    for row, (label, lower) in enumerate((("HAC sensitivity", hac["0.25"]["hac_projection"][0]),
                                          ("Gaussian reference", gaussian["0.25"][0]))):
        for col, gamma in enumerate((0, 0.02)):
            ax = axes[row, col]
            for reduction, color in colors.items():
                frontier = ((1 - p) * gamma - lower) / (reduction * p)
                ax.plot(p * 100, np.where((frontier >= 0) & (frontier <= 1), frontier, np.nan) * 100,
                        color=color, lw=2, label=f"{100 * reduction:.0f}% reduction")
            boundary = ((1 - p) * gamma - lower) / (0.30 * p)
            ax.fill_between(p * 100, np.clip(boundary, 0, 1) * 100, 100,
                            where=boundary < 1, color=colors[0.30], alpha=.12, linewidth=0)
            ax.set_title(f"{label}  |  other effect at most {gamma:+.0%}", fontsize=10)
            ax.set_xlim(0, 50)
            ax.set_ylim(0, 100)
            ax.set_xticks(np.arange(0, 51, 10))
            ax.set_yticks(np.arange(0, 101, 25))
            ax.grid(color="#dddddd", lw=.55)
            ax.set_axisbelow(True)
            if row == 0 and col == 1:
                ax.legend(loc="lower right", frameon=True, fontsize=8)
            if np.all(boundary > 1):
                ax.text(.5, .5, "No reductions excluded\nin the displayed range", ha="center",
                        va="center", transform=ax.transAxes, color="#505050", fontsize=9)
    fig.supxlabel("Eligible share of no-reform crashes, p (%)")
    fig.supylabel("Crash-weighted exposure among eligible, u (%)")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_aggregate(aggregate, path):
    fig, ax = plt.subplots(figsize=(7.4, 3), layout="constrained")
    for compare, color, offset in (("65-74", "#145a87", -.06), ("55-64", "#aa492b", .06)):
        points = aggregate[compare]["rr"]
        for i, m in enumerate(MAGNITUDES):
            result = points[str(m)]
            ax.hlines(i + offset, *[100 * x for x in result["hac_projection"]], color=color, lw=1.2,
                      label=f"Ages {compare}" if i == 0 else None)
            ax.hlines(i + offset, *[100 * x for x in result["sensitivity"]], color=color, lw=4)
    ax.axvline(0, color="#202020", ls=":", lw=1)
    ax.set_yticks(range(len(MAGNITUDES)), [str(m) for m in MAGNITUDES])
    ax.invert_yaxis()
    ax.set_ylabel("Relative-magnitude bound M")
    ax.set_xlabel("Change in crashes per resident aged 75+ (%)")
    ax.legend(loc="best", frameon=False)
    ax.grid(axis="x", color="#dddddd", lw=.55)
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def summarize(fit):
    inputs = fit.pop("fit")
    fit["rr"] = {
        str(m): {"sensitivity": project_event(inputs, m, sampling=False),
                 "hac_projection": project_event(inputs, m)} for m in MAGNITUDES
    }
    fit["rr_m05_shock02"] = project_event(inputs, .5, shock=.02)
    return fit


def gaussian_summary(sample, comparison):
    fits = {
        str(rho): event_gaussian(sample.index, sample["crashes"], sample["pop"], comparison, rho)
        for rho in AR_COEFFICIENTS
    }
    projections = {
        rho: {str(m): project_event(fit, m) for m in MAGNITUDES} for rho, fit in fits.items()
    }
    hulls = {}
    for m in map(str, MAGNITUDES):
        intervals = [projection[m] for projection in projections.values()]
        hulls[m] = (min(lo for lo, _ in intervals), max(hi for _, hi in intervals))
    return {"by_rho": projections, "hull": hulls}


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return "+inf" if value > 0 else "-inf"
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-counts", action="store_true")
    args = parser.parse_args()
    panel = load_counts(args.rebuild_counts)
    stock = pd.read_csv(Path(run.DATA) / "population.csv", dtype={"pref": str})
    data = attach_population(panel, stock)
    totals = national(data, "pop")
    fixed = national(attach_population(panel, stock, interpolation=False), "pop")
    primary_slice = slice(FIRST_BLOCK, "2025-10-01")

    def fit(comparison, period, policy=REFORM, series=totals, lags=6, exposure="pop"):
        sample = series.loc[period]
        return summarize(event_fit(sample.index, sample["crashes"], sample[exposure],
                                   comparison, policy, lags))

    aggregate = {c: fit(c, primary_slice) for c in AGES[:2]}
    primary = aggregate["65-74"]
    gaussian = {c: gaussian_summary(totals.loc[primary_slice], c) for c in AGES[:2]}
    old_licence = national(data[data.group.ne("55-64")], "licensed")
    annual_totals = stock.loc[stock.year.ge(2019)].pivot_table(
        index="year", columns="age_group", values="pop", aggfunc="sum")
    placebos = {"2020-11": slice(FIRST_BLOCK, "2022-04-01"),
                "2021-05": slice(FIRST_BLOCK, "2022-04-01")}
    result = {
        "sample": {"months": len(totals.loc[primary_slice]), "matched_cells_full": len(data),
                   "stock_cells_2019_2025": len(stock.loc[stock.year.ge(2019)]),
                   "national_stocks": {a: dict(zip(annual_totals.index.astype(str), annual_totals[a]))
                                       for a in AGES}},
        "aggregate": aggregate,
        "gaussian_reference": gaussian,
        "fixed_october": {c: fit(c, primary_slice, series=fixed) for c in AGES[:2]},
        "hac_12": {c: fit(c, primary_slice, lags=12) for c in AGES[:2]},
        "licence_rate_65_74": fit("65-74", primary_slice, series=old_licence, exposure="licensed"),
        "placebos": {str(date): {c: fit(c, period, pd.Timestamp(date)) for c in AGES[:2]}
                     for date, period in placebos.items()},
        "target_scenarios": {
            f"M={m}": scenarios(primary["rr"][str(m)]["hac_projection"]) for m in (0, .25, .5, 1)
        },
        "target_scenarios_gaussian": {
            f"M={m}": scenarios(gaussian["65-74"]["hull"][str(m)]) for m in (0, .25, .5, 1)
        },
        "eligible_policy_effect": {
            f"M={m}": {name: target_bounds(primary["rr"][str(m)]["hac_projection"], p, other=g)
                       for name, (p, _, g) in SCENARIOS.items()} for m in (0, .25, .5, 1)
        },
        "scenario_inputs": SCENARIOS,
    }
    plot_aggregate(aggregate, OUT / "fig_aggregate_sensitivity.png")
    plot_frontier(primary["rr"], gaussian["65-74"]["hull"], OUT / "fig_exclusion_frontier.png")
    (OUT / "results_identification.json").write_text(
        json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Matched {len(data)} prefecture-month-age cells; primary horizon "
          f"{len(totals.loc[primary_slice])} months")
    for label, value in aggregate.items():
        print(f"{label}: step {value['step']}; RR M=1 {value['rr']['1']}")
    print(f"Scenario projections: {result['target_scenarios']}")


if __name__ == "__main__":
    main()
