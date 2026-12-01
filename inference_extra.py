"""Extra inference checks for the main and fatal-crash estimates (Section 4.1 and 5.3).

Uses out/panel.csv (built by run.py). For each outcome it refits the negative binomial
difference-in-differences of run.nb_did and reports the rate ratio with
  - model-based standard errors,
  - standard errors clustered by prefecture (the paper's default),
  - standard errors clustered by prefecture and by month (two-way),
each with normal and t(46) critical values. It also reports the method-of-moments
overdispersion with and without prefecture-by-year fixed effects (Section 5.4).
Writes out/results_inference.json.

    python inference_extra.py
"""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

import run

HERE = os.path.dirname(os.path.abspath(__file__))


def moments_alpha(d, f, outcome):
    mu = smf.glm(f, d, family=sm.families.Poisson(), offset=d["logexp"]).fit().mu
    return max(1e-6, float(((d[outcome] - mu) ** 2 - mu).sum() / (mu ** 2).sum()))


def main():
    p = pd.read_csv(os.path.join(HERE, "out", "panel.csv"), dtype={"pref": str})
    d = run.prep(p)
    d["py"] = d["pref"] + "_" + d["year"].astype(str)
    g_pref = pd.factorize(d["pref"])[0]
    g_month = pd.factorize(d["t"])[0]
    tc = stats.t.ppf(0.975, d["pref"].nunique() - 1)
    res = {}
    for outcome in ["crashes", "fsi"]:
        f = f"{outcome} ~ did + C(cell) + C(t) + " + run.SEAS
        fam = sm.families.NegativeBinomial(alpha=moments_alpha(d, f, outcome))
        fits = {
            "model": smf.glm(f, d, family=fam, offset=d["logexp"]).fit(),
            "pref": smf.glm(f, d, family=fam, offset=d["logexp"]).fit(cov_type="cluster", cov_kwds={"groups": g_pref}),
            "pref_month": smf.glm(f, d, family=fam, offset=d["logexp"]).fit(
                cov_type="cluster", cov_kwds={"groups": np.column_stack([g_pref, g_month])}),
        }
        out = {}
        for k, m in fits.items():
            b, se = float(m.params["did"]), float(m.bse["did"])
            out[k] = {"irr": np.exp(b), "se": se,
                      "lo_z": np.exp(b - 1.96 * se), "hi_z": np.exp(b + 1.96 * se),
                      "lo_t46": np.exp(b - tc * se), "hi_t46": np.exp(b + tc * se)}
        res[outcome] = out
    f = "crashes ~ did + C(cell) + C(t) + " + run.SEAS
    res["kappa_moments"] = {"fixed_effects": moments_alpha(d, f, "crashes"),
                            "with_pref_year_fe": moments_alpha(d, f + " + C(py)", "crashes")}
    with open(os.path.join(HERE, "out", "results_inference.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
