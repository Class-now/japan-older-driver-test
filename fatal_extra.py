"""Fatal crashes: the checks that Table 2 reports for injury crashes (Sections 5.1 and 6.1).

  fatal_c55:              75+ vs 55-64
  fatal_composition_adj:  75+ vs 65-74, adjusted for the share of licence holders in the youngest five years
  fatal_excl_2025:        75+ vs 65-74 without 2025
  fatal_placebo_55_64:    65-74 treated vs 55-64, true reform date
Output: out/results_fatal.json

Usage:  ASA_TSIG_DATA=<data folder> python fatal_extra.py
"""
import json
import os

import run

d = run.prep(run.add_exposure(run.load_npa(run.AGE_CODES)))
d["ys_t"] = d["young_share"] * d["treat"]
d["ys_c"] = d["young_share"] * (1 - d["treat"])
d3 = run.prep(run.add_exposure(run.load_npa({"55": "55-64", "75": "75+"})))
p2 = run.prep(run.add_exposure(run.load_npa(run.PLACEBO_CODES)), treated="65-74")
res = {
    "fatal_main": run.nb_did(d, "fsi"),
    "fatal_c55": run.nb_did(d3, "fsi"),
    "fatal_composition_adj": run.nb_did(d, "fsi", extra=" + ys_t + ys_c"),
    "fatal_excl_2025": run.nb_did(d[d.year != 2025].copy(), "fsi"),
    "fatal_placebo_55_64": run.nb_did(p2, "fsi"),
}
print(json.dumps(res, indent=2, default=float))
with open(os.path.join(run.OUT, "results_fatal.json"), "w") as f:
    json.dump(res, f, indent=2, default=float)
