"""Checks added after the second internal review (Sections 5.2, 5.3, 5.4, 6.1 and 6.2).

Uses only out/panel.csv, out/event_study.csv and out/bayes_pref_effects*.csv (no raw data).
  1. Coverage-ramp dose: replaces the May 2022 step with the share of the age group that has
     faced one renewal under the new rules (0 before the ramp, rising linearly to 1 over 36 months),
     so exp(beta) is the effect at full coverage. Two ramps: from November 2022 (first expiries
     under the new rules) and from May 2022 (first tests). Also the average coverage over the
     post-reform months May 2022 to December 2025.
  2. National time-series inference: the log ratio of the national monthly crash rates
     (75+ over 65-74, 84 months) on calendar-month dummies and the May 2022 step, with
     Newey-West standard errors, the lag-1 autocorrelation of the residuals, and the rank of the
     step at May 2022 among steps at every candidate break month from July 2019 to June 2025.
  3. Pre-trend power (Roth 2022): the linear pre-trend per year that a joint Wald test of the five
     pre-reform event-study coefficients would detect with 80 percent power (diagonal variances).
  4. Prefecture heterogeneity: regression of the posterior mean log rate ratio on the log number of
     licence holders aged 75+; number of prefectures whose interval excludes one, for both models.
  5. Age composition: national share of each group's licence holders in its youngest five years.
Writes out/results_review.json.

    python review_extra.py
"""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import optimize, stats

import run

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def ramp(date, start):
    m = (date.dt.year - start.year) * 12 + date.dt.month - start.month
    return np.clip(m / 36.0, 0.0, 1.0)


def nb_dose(d, dose_col):
    f = "crashes ~ dose + C(cell) + C(t) + " + run.SEAS
    d = d.assign(dose=d["treat"] * d[dose_col])
    mu = smf.glm(f, d, family=sm.families.Poisson(), offset=d["logexp"]).fit().mu
    alpha = max(1e-6, float(((d["crashes"] - mu) ** 2 - mu).sum() / (mu ** 2).sum()))
    m = smf.glm(f, d, family=sm.families.NegativeBinomial(alpha=alpha), offset=d["logexp"]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["pref"])[0]})
    b, se = float(m.params["dose"]), float(m.bse["dose"])
    tc = stats.t.ppf(0.975, 46)
    return {"irr_full": np.exp(b), "se": se, "lo_t46": np.exp(b - tc * se), "hi_t46": np.exp(b + tc * se)}


def national(p):
    n = p.groupby(["year", "month", "group"], as_index=False)[["crashes", "licensed"]].sum()
    w = n.pivot_table(index=["year", "month"], columns="group", values=["crashes", "licensed"])
    y = np.log(w[("crashes", "75+")] / w[("licensed", "75+")]) - np.log(w[("crashes", "65-74")] / w[("licensed", "65-74")])
    s = pd.DataFrame({"y": y.values, "year": [i[0] for i in y.index], "month": [i[1] for i in y.index]})
    s["date"] = pd.to_datetime(dict(year=s.year, month=s.month, day=1))
    res = {}
    X0 = pd.get_dummies(s["month"].astype(str), prefix="m", drop_first=True).astype(float)

    def fit(brk, **kw):
        X = sm.add_constant(X0.assign(D=(s["date"] >= brk).astype(float)))
        return sm.OLS(s["y"], X).fit(**kw)

    for lags in (6, 12):
        m = fit(run.REFORM, cov_type="HAC", cov_kwds={"maxlags": lags})
        b, se = float(m.params["D"]), float(m.bse["D"])
        res[f"hac{lags}"] = {"irr": np.exp(b), "se": se, "lo": np.exp(b - 1.96 * se), "hi": np.exp(b + 1.96 * se)}
    m = fit(run.REFORM)
    r = m.resid.values
    res["resid_ac1"] = float(np.corrcoef(r[:-1], r[1:])[0, 1])
    res["ols_se"] = float(m.bse["D"])
    brks = pd.date_range("2019-07-01", "2025-06-01", freq="MS")
    steps = np.array([float(fit(b_).params["D"]) for b_ in brks])
    true = float(m.params["D"])
    res["placebo_dates"] = {"n": int(len(brks)), "true_step": true,
                            "share_le_true": float(np.mean(steps <= true + 1e-12)),
                            "min": float(steps.min()), "max": float(steps.max())}
    return res


def pretrend_power():
    es = pd.read_csv(os.path.join(OUT, "event_study.csv"))
    pre = es[(es.half_year_rel <= -2)]
    k = pre.half_year_rel.values + 1.0  # distance from the reference half-year (-1)
    v = pre.se.values ** 2
    crit = stats.chi2.ppf(0.95, len(k))

    def power(delta):
        lam = float(np.sum((delta * k) ** 2 / v))
        return stats.ncx2.sf(crit, len(k), lam)

    delta = optimize.brentq(lambda x: power(x) - 0.8, 1e-5, 0.5)  # per half-year, log scale
    # average post-reform bias this trend would produce over the post-reform half-years 0..7
    post = np.arange(0, 8) + 1.0
    return {"delta_per_halfyear": delta, "delta_per_year": 2 * delta,
            "implied_avg_post_bias": float(delta * post.mean())}


def hetero(p):
    lic = (p[(p.group == "75+") & (p.year == 2022)].groupby("pref")["licensed"].mean())
    out = {}
    for name in ("bayes_pref_effects", "bayes_pref_effects_c55"):
        b = pd.read_csv(os.path.join(OUT, f"{name}.csv"), dtype={"pref": str}).set_index("pref")
        x = np.log(lic.loc[b.index].values)
        y = np.log(b["irr_mean"].values)
        m = sm.OLS(y, sm.add_constant(x)).fit()
        excl = b[(b.lo > 1) | (b.hi < 1)]
        out[name] = {"corr": float(np.corrcoef(x, y)[0, 1]), "slope": float(m.params[1]), "slope_se": float(m.bse[1]),
                     "slope_p": float(m.pvalues[1]), "n_excl_one": int(len(excl)),
                     "excl": {k_: [round(float(r_.irr_mean), 3), round(float(r_.lo), 3), round(float(r_.hi), 3)]
                              for k_, r_ in excl.iterrows()}}
    return out


def composition(p):
    p = p.assign(w=p["licensed"] * p["young_share"])
    g = p.groupby(["year", "group"])[["w", "licensed"]].sum()
    s = (g["w"] / g["licensed"]).unstack()
    return {grp: {int(y): round(float(v), 3) for y, v in s[grp].items()} for grp in s.columns}


def main():
    p = pd.read_csv(os.path.join(OUT, "panel.csv"), dtype={"pref": str})
    d = run.prep(p)
    d["ramp_nov22"] = ramp(d["date"], pd.Timestamp("2022-11-01"))
    d["ramp_may22"] = ramp(d["date"], pd.Timestamp("2022-05-01"))
    post = d[(d["date"] >= run.REFORM)].drop_duplicates("t")
    res = {
        "dose_nov22": nb_dose(d, "ramp_nov22"),
        "dose_may22": nb_dose(d, "ramp_may22"),
        "avg_coverage_post": {"nov22": float(post["ramp_nov22"].mean()), "may22": float(post["ramp_may22"].mean())},
        "national": national(p),
        "pretrend_power": pretrend_power(),
        "hetero": hetero(p),
        "young_share": composition(p),
    }
    with open(os.path.join(OUT, "results_review.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
