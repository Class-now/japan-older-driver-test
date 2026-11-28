"""Additional Bayesian fits for Section 5.4 (run after run.py --bayes).

  1. fatal crashes (party A a motor-vehicle driver, >=1 death within 24 h), 75+ vs 65-74
     Poisson likelihood (the ML overdispersion is ~0) with non-centred month and prefecture-by-year effects
  2. injury crashes, 75+ vs 55-64 (alternative comparison group), the main negative binomial model
  3. minimum detectable effects (80% power, 5% two-sided) of the maximum likelihood designs

Each Bayesian fit uses the prior N(0, 0.5^2) on beta and four chains of 1,000 draws.
Output: out/results_extra.json, out/bayes_pref_effects_fatal.csv, out/bayes_pref_effects_c55.csv

Usage:  ASA_TSIG_DATA=<data folder> python extra_bayes.py [fatal|c55]   (default: both)
"""
import json
import os
import sys

import numpy as np

import run

path = os.path.join(run.OUT, "results_extra.json")
res = json.load(open(path)) if os.path.exists(path) else {}
which = sys.argv[1:] or ["fatal", "c55"]
d = run.prep(run.add_exposure(run.load_npa(run.AGE_CODES)))
d3 = run.prep(run.add_exposure(run.load_npa({"55": "55-64", "75": "75+"})))

# minimum detectable effect: (z_0.975 + z_0.8) * SE on the log scale
for k, r in {"main": run.nb_did(d), "fatal": run.nb_did(d, "fsi"), "c55": run.nb_did(d3)}.items():
    mde = 2.8 * r["se"]
    res[f"mde_{k}"] = {"se": r["se"], "mde_log": mde, "mde_reduction_pct": float(100 * (1 - np.exp(-mde)))}
print(json.dumps({k: v for k, v in res.items() if k.startswith("mde")}, indent=2))

if "fatal" in which:
    res["bayes_fatal"] = run.bayes(d, prior_sd=(0.5,), outcome="fsi", tag="_fatal", poisson=True)
    print(json.dumps(res["bayes_fatal"], indent=2))
if "c55" in which:
    res["bayes_c55"] = run.bayes(d3, prior_sd=(0.5,), tag="_c55")
    print(json.dumps(res["bayes_c55"], indent=2))

with open(path, "w") as f:
    json.dump(res, f, indent=2, default=float)
