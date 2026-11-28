"""Relaxing parallel trends: group-specific linear trends (Section 5.3).

  trend_full: treated-group linear trend in months, estimated on the whole period, plus the DiD term
  trend_pre:  treated-group linear trend estimated on Jan 2019 - Apr 2022 only and extrapolated
              (the post-period counts get the pre-period trend as part of the offset)
Both for 75+ vs 65-74 and for 75+ vs 55-64. Output: out/results_trend.json

Usage:  ASA_TSIG_DATA=<data folder> python trend.py
"""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import run


def months(d):
    return (d["year"] - 2019) * 12 + d["month"] - 1


def trend_full(d):
    d = d.assign(tr=d["treat"] * months(d) / 12.0)  # per year
    r = run.nb_did(d, extra=" + tr")
    return r


def trend_pre(d):
    d = d.assign(tr=d["treat"] * months(d) / 12.0)
    f = "crashes ~ tr + C(cell) + C(t) + " + run.SEAS
    pre = d[d["post"] == 0]
    m = smf.glm(f, pre, family=sm.families.Poisson(), offset=pre["logexp"]).fit()
    slope = m.params["tr"]
    d = d.assign(logexp=d["logexp"] + slope * d["tr"])  # extrapolated pre-trend as part of the offset
    r = run.nb_did(d)
    r["pre_slope_per_year"] = float(slope)
    r["pre_slope_se"] = float(m.bse["tr"])
    return r


res = {}
for name, codes in {"c65": run.AGE_CODES, "c55": {"55": "55-64", "75": "75+"}}.items():
    d = run.prep(run.add_exposure(run.load_npa(codes)))
    res[f"trend_full_{name}"] = trend_full(d)
    res[f"trend_pre_{name}"] = trend_pre(d)
print(json.dumps(res, indent=2, default=float))
with open(os.path.join(run.OUT, "results_trend.json"), "w") as f:
    json.dump(res, f, indent=2, default=float)
