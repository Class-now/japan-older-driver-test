"""Finite-sample checks for national time-series and target-effect projections."""
import argparse
import json
from itertools import product

import numpy as np
import pandas as pd

from identification import OUT, event_fit, event_gaussian, project_event, target_bounds

SEED = 20261204
DATES = pd.date_range("2019-05", periods=78, freq="MS")
BLOCK = np.arange(len(DATES)) // 6
POST = BLOCK >= 6
AGES = ["65-74", "75+"]
MAGNITUDES = (0, .25, .5, 1)
# (eligible crash share, exposed effect, non-eligible effect, drift, common shock)
DESIGNS = {
    "null": (.10, 0, 0, "flat", False),
    "target reduction": (.10, -.25, 0, "flat", False),
    "rare eligibility": (.01, -.30, 0, "flat", False),
    "common shock": (.10, -.25, 0, "flat", True),
    "nonparallel drift": (.10, -.25, 0, "drift", False),
    "spillover": (.10, -.25, .025, "flat", False),
    "unbounded differential break": (.10, -.25, 0, "break", True),
}


def ar_noise(rng, rho=.45, stationary=False):
    innovation = rng.normal(0, .009, len(DATES))
    process = innovation.copy()
    if stationary:
        process[0] /= np.sqrt(1 - rho ** 2)
    for i in range(1, len(process)):
        process[i] += rho * process[i - 1]
    return process


def generate(design):
    share, theta, gamma, drift, common_shock = design
    population = pd.DataFrame(
        {"65-74": 17.4e6 - 36_000 * np.arange(len(DATES)),
         "75+": 18.3e6 + 39_000 * np.arange(len(DATES))}, index=DATES)
    season = np.sin(2 * np.pi * (DATES.month.to_numpy() - 1) / 12)
    common_level = -.22 * (BLOCK == 2) + .18 * (BLOCK == 6) if common_shock else 0
    age_drift = {"flat": np.zeros(len(DATES)), "drift": .014 * (BLOCK - 5),
                 "break": .50 * POST}[drift]
    counterfactual = pd.DataFrame(
        {"65-74": .00018 * np.exp(.10 * season + common_level),
         "75+": .000115 * np.exp(.06 * season + common_level + age_drift)}, index=DATES)
    baseline = counterfactual * population
    p = share
    rollout = np.array([.12, .28, .44, .60, .76, .92, 1.00])
    factual = baseline.copy()
    factual.loc[POST, "75+"] *= 1 + p * rollout[BLOCK[POST] - 6] * theta + (1 - p) * gamma
    aggregate_truth = factual.loc[POST, "75+"].sum() / baseline.loc[POST, "75+"].sum() - 1
    exposure_truth = np.average(rollout[BLOCK[POST] - 6], weights=baseline.loc[POST, "75+"])
    inputs = ((p / 2, min(1, p * 1.5)), (.44, .72), (min(0, gamma), max(0, gamma)))
    if not inputs[1][0] <= exposure_truth <= inputs[1][1]:
        raise AssertionError("Simulation exposure truth outside the posited sensitivity range")
    return factual, population, aggregate_truth, theta, exposure_truth, inputs


def vertex_bounds(delta, inputs):
    """Fast interior-denominator case, independently checked against the LP."""
    share, uptake, other = inputs
    values = [(d - (1 - p) * g) / (p * u) for d, p, u, g in product(delta, share, uptake, other)]
    if max(values) < -1:
        return None
    return max(-1, min(values)), max(values)


def metrics(intervals, truth, coverage=True):
    compatible = [interval for interval in intervals if interval is not None]
    result = {
        "incompatible": 1 - len(compatible) / len(intervals),
        "median_width": float(np.median([hi - lo for lo, hi in compatible])) if compatible else None,
    }
    if coverage:
        result["covers_truth"] = sum(lo <= truth <= hi for lo, hi in compatible) / len(intervals)
    for threshold in (.10, .20, .30):
        if truth <= -threshold:
            result[f"false_exclusion_{int(100 * threshold)}pct"] = sum(
                interval is None or interval[0] > -threshold for interval in intervals
            ) / len(intervals)
    return result


def run_simulation(repetitions):
    rng = np.random.default_rng(SEED)
    results = {}
    for name, design in DESIGNS.items():
        factual, population, delta, theta, uptake, inputs = generate(design)
        did = []
        rr = {m: [] for m in MAGNITUDES}
        bound = {m: [] for m in MAGNITUDES}
        joint_hits = 0
        true_fit = event_fit(DATES, factual, population, "65-74")
        for i in range(repetitions):
            noise = np.column_stack([ar_noise(rng) for _ in AGES])
            rates = factual.to_numpy() * np.exp(noise - (.009 ** 2 / (1 - .45 ** 2)) / 2)
            counts = pd.DataFrame(rng.poisson(rates), columns=AGES, index=DATES)
            fitted = event_fit(DATES, counts, population, "65-74")
            did.append(fitted["step"]["ci"])
            pre, pre_r, post, post_r, _, _ = fitted["fit"]
            pre_truth, _, post_truth, _, _, _ = true_fit["fit"]
            log_weight_error = np.log(fitted["post_counts_fitted"] / true_fit["post_counts_fitted"])
            joint_hits += int(
                np.all(np.abs(pre - pre_truth) <= pre_r)
                and np.all(np.abs(post - post_truth) <= post_r)
                and np.all(np.abs(log_weight_error) <= fitted["log_factual_weight_joint_radius"])
            )
            for m in MAGNITUDES:
                interval = project_event(fitted["fit"], m)
                rr[m].append(interval)
                projected = vertex_bounds(interval, inputs)
                if i < 3:
                    optimized = target_bounds(interval, *inputs)["positive_denominator"]
                    if projected is None or optimized is None:
                        assert projected is optimized
                    else:
                        np.testing.assert_allclose(projected, optimized, atol=1e-8)
                bound[m].append(projected)

        result = {
            "truth": {"aggregate": float(delta), "exposed_eligible": theta,
                      "noneligible": design[2], "eligible_crash_share": design[0],
                      "risk_weighted_uptake": float(uptake)},
            "assumed_ranges": inputs,
            "aggregate_DiD": metrics(did, delta),
            "HAC_joint_region_coverage": joint_hits / repetitions,
            "aggregate_RR": {str(m): metrics(rr[m], delta) for m in MAGNITUDES},
            # Deliberately invalid interpretation, to measure false dismissal
            # when a group interval is read as an interval for those exposed.
            "DiD_misread_as_target": metrics(did, theta, coverage=False),
            "RR_misread_as_target": {str(m): metrics(rr[m], theta, coverage=False) for m in MAGNITUDES},
            "target_projection": {str(m): metrics(bound[m], theta) for m in MAGNITUDES},
        }
        results[name] = result
        print(f"{name}: joint region coverage {result['HAC_joint_region_coverage']:.3f}; "
              f"DiD / RR M=1 aggregate coverage {result['aggregate_DiD']['covers_truth']:.3f} / "
              f"{result['aggregate_RR']['1']['covers_truth']:.3f}; "
              f"eligible coverage {result['target_projection']['1']['covers_truth']:.3f}")
    factual, population, delta, _, _, _ = generate(DESIGNS["target reduction"])
    gaussian = {m: [] for m in MAGNITUDES}
    for _ in range(repetitions):
        logs = np.column_stack([ar_noise(rng, rho=.4, stationary=True) for _ in AGES])
        observed = factual * np.exp(logs)
        reference = event_gaussian(DATES, observed, population, "65-74", rho=.4)
        for m in MAGNITUDES:
            gaussian[m].append(project_event(reference, m))
    validation = {str(m): metrics(gaussian[m], delta) for m in MAGNITUDES}
    print(f"Gaussian validation, rho=.4 and M=0: {validation['0']}")
    return {"seed": SEED, "repetitions_per_design": repetitions, "designs": results,
            "Gaussian_AR04_validation": validation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=500)
    args = parser.parse_args()
    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")
    checks = [
        (target_bounds((-.05, .02), (.1, .1), (.5, .5)), (-1., .4), False),
        (target_bounds((-.02, .04), (.1, .2), (.5, .5), (-.01, .01)), (-.58, .98), False),
        (target_bounds((-.02, .02), (0, .1)), (-1., float("inf")), True),
        (target_bounds((.01, .02), (0, .1)), (.1, float("inf")), False),
        (target_bounds((-.4, -.3), (.05, .1), (.1, .2)), None, False),
        (target_bounds((-.02, .02), (.1, .1), (0, 0)), None, True),
        (target_bounds((0, 0), (0, .1)), (0, 0), True),
    ]
    for result, expected, zero_expected in checks:
        assert result["zero_denominator_compatible"] == zero_expected
        actual = result["positive_denominator"]
        if expected is None:
            assert actual is None
        else:
            np.testing.assert_allclose(actual, expected, atol=1e-9)
    results = run_simulation(args.repetitions)
    results["optimization_checks"] = len(checks)
    (OUT / "results_identification_simulation.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
