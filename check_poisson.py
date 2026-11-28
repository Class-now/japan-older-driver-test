"""Compare the Poisson and negative binomial DiD estimates on out/panel.csv (paper 5.1)."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import run

panel = pd.read_csv("out/panel.csv", dtype={"pref": str})
d = run.prep(panel)
f = "crashes ~ did + C(cell) + C(t) + " + run.SEAS
m = smf.glm(f, d, family=sm.families.Poisson(), offset=d["logexp"]).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(d["pref"])[0]})
b, se = m.params["did"], m.bse["did"]
print("poisson irr %.4f (%.4f-%.4f)" % (np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se)))
print("pearson chi2/df %.3f" % (m.pearson_chi2 / m.df_resid))
nb = run.nb_did(d)
print("negbin irr %.4f (%.4f-%.4f)" % (nb["irr"], nb["lo"], nb["hi"]))
