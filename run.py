"""Japan 2022 driving-skills-test reform: crashes by drivers 75+ vs 65-74.

Inputs (put under draft/analysis/data/):
  honhyo_YYYY.csv  NPA traffic accident open data, main table (cp932), 2019-2025
                   https://www.npa.go.jp/publications/statistics/koutsuu/opendata/<YYYY>/honhyo_<YYYY>.csv
  exposure.csv     columns pref,year,age_group,licensed   (age_group in {"55-64","65-74","75+"};
                   pref = JIS prefecture code 01-47, Hokkaido as one prefecture)
                   from NPA 運転免許統計 (prefecture x age table, end of each year)
The 都道府県コード of honhyo is the NPA code (10-14 = the five Hokkaido areas, 20 Aomori ... 97 Okinawa);
load_npa() maps it to the JIS code with NPA_TO_JIS so that Hokkaido is summed and the merge with exposure works.
Outputs: draft/analysis/out/ (panel.csv, tables .csv/.md, figures .png)

Usage:
  python run.py            # real data
  python run.py --synthetic  # fake data, to test the pipeline
  python run.py --bayes [--quick]  # add the PyMC model (--quick: one prior, 2 chains x 300, for testing)
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("ASA_TSIG_DATA", os.path.join(HERE, "data"))  # download folder (default ./data)
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

REFORM = pd.Timestamp("2022-05-01")  # skills test began 2022-05-13; May 2022 is coded as post
AGE_CODES = {"65": "65-74", "75": "75+"}  # NPA age code of party A (00 unknown, 01 0-24, 25, 35, 45, 55, 65, 75)
PLACEBO_CODES = {"55": "55-64", "65": "65-74"}
PARTY_A_DROP = {"41", "42", "51", "52", "59", "61", "71", "72", "75", "76", "00"}  # 当事者種別 (party type, NPA code table 31):
# keep motor-vehicle drivers 01-36 (cars, trucks, special vehicles, motorcycles, mopeds); drop trams, trains, bicycles, pedestrians, other, none
# NPA prefecture code -> JIS code (01 Hokkaido ... 47 Okinawa)
_NPA = ([10, 11, 12, 13, 14] + list(range(20, 26)) + [30] + list(range(40, 50)) + list(range(50, 56))
        + list(range(60, 66)) + list(range(70, 75)) + list(range(80, 84)) + list(range(90, 98)))
_JIS = [1] * 5 + list(range(2, 8)) + [13] + [8, 9, 10, 11, 12, 14, 15, 19, 20, 22] + [16, 17, 18, 21, 23, 24] \
    + list(range(25, 31)) + list(range(31, 36)) + list(range(36, 40)) + list(range(40, 48))
NPA_TO_JIS = {f"{a:02d}": f"{b:02d}" for a, b in zip(_NPA, _JIS)}
NPA_TO_JIS_VALUES = set(NPA_TO_JIS.values())
SEAS = " + ".join(f"s{k}" for k in range(2, 13))  # treated-group seasonality (Jan = reference)


def col(df, pattern):
    hits = [c for c in df.columns if re.search(pattern, re.sub(r"\s", "", c))]
    if not hits:
        raise KeyError(f"no column matches {pattern}: {list(df.columns)[:40]}")
    return hits[0]


YEARS = range(2019, 2026)
_RAW = None


def _read_raw():
    global _RAW
    if _RAW is not None:
        return _RAW
    frames = []
    for f in sorted(glob.glob(os.path.join(DATA, "honhyo_*.csv"))):
        head = pd.read_csv(f, encoding="cp932", dtype=str, nrows=0).columns
        pat = r"^都道府県コード$|発生日時年|発生日時月|年齢.*当事者A|^死者数$|^負傷者数$|当事者種別.*当事者A"
        d = pd.read_csv(f, encoding="cp932", dtype=str,
                        usecols=[c for c in head if re.search(pat, re.sub(r"\s", "", c))])
        x = pd.DataFrame({
            "pref": d[col(d, r"^都道府県コード$")].str.zfill(2).map(NPA_TO_JIS),
            "year": d[col(d, r"発生日時年")].astype(int),
            "month": d[col(d, r"発生日時月")].astype(int),
            "age": d[col(d, r"年齢.*当事者A")].str.zfill(2),
            "ptype": d[col(d, r"当事者種別.*当事者A")].str.zfill(2),
            "dead": pd.to_numeric(d[col(d, r"^死者数$")], errors="coerce").fillna(0),
        })
        print(f"{os.path.basename(f)}: {len(x)} rows; crash years {x.year.value_counts().sort_index().to_dict()}; "
              f"unknown prefecture {int(x.pref.isna().sum())}")
        frames.append(x)
    raw = pd.concat(frames, ignore_index=True)
    n0 = len(raw)
    raw = raw[raw.year.isin(YEARS) & raw.pref.notna()]
    print(f"all files: {n0} rows, {len(raw)} with a crash date in 2019-2025 and a known prefecture")
    print("  party A type counts (75+):", raw[raw.age == "75"].ptype.value_counts().head(15).to_dict())
    _RAW = raw[~raw.ptype.isin(PARTY_A_DROP)]
    print(f"  {len(_RAW)} rows with party A a motor-vehicle driver")
    return _RAW


def load_npa(codes):
    raw = _read_raw()
    x = raw[raw.age.isin(codes)].assign(group=lambda z: z.age.map(codes))
    panel = (x.groupby(["pref", "year", "month", "group"])
             .agg(crashes=("age", "size"), fsi=("dead", lambda s: int((s > 0).sum()))))
    full = pd.MultiIndex.from_product([sorted(NPA_TO_JIS_VALUES), list(YEARS), range(1, 13), sorted(set(codes.values()))],
                                      names=["pref", "year", "month", "group"])
    panel = panel.reindex(full, fill_value=0).reset_index()
    print(f"panel {sorted(set(codes.values()))}: {len(panel)} cells, {int((panel.crashes == 0).sum())} with zero crashes")
    return panel


def synthetic():
    rng = np.random.default_rng(1)
    rows = []
    for p in range(1, 48):
        size = rng.lognormal(10, 0.8)
        for y in range(2019, 2026):
            for m in range(1, 13):
                t = pd.Timestamp(y, m, 1)
                for g, base in (("65-74", 1.0), ("75+", 0.55)):
                    lic = size * base * (1 + 0.03 * (y - 2019) * (g == "75+"))
                    lam = lic * 4e-4 * (1 + 0.1 * np.sin(m)) * (0.85 if y == 2020 else 1)
                    if g == "75+" and t >= REFORM:
                        lam *= 0.93
                    rows.append((f"{p:02d}", y, m, g, rng.negative_binomial(20, 20 / (20 + lam)), 0, lic))
    df = pd.DataFrame(rows, columns=["pref", "year", "month", "group", "crashes", "fsi", "licensed"])
    return df


def add_exposure(panel):
    if "licensed" in panel:
        return panel
    ex = pd.read_csv(os.path.join(DATA, "exposure.csv"), dtype={"pref": str})
    ex["pref"] = ex["pref"].str.zfill(2)
    # licence counts are year-end stocks; interpolate linearly to months
    ex = ex.sort_values(["pref", "age_group", "year"])
    out = []
    for (p, g), e in ex.groupby(["pref", "age_group"]):
        s = pd.Series(e["licensed"].values, index=pd.to_datetime(e["year"].astype(str) + "-12-31"))
        idx = pd.date_range(f"{e.year.min()}-01-31", f"{e.year.max()}-12-31", freq="ME")
        s = s.reindex(s.index.union(idx)).interpolate("time").bfill().loc[idx]
        out.append(pd.DataFrame({"pref": p, "group": g, "year": idx.year, "month": idx.month, "licensed": s.values}))
    panel = panel.merge(pd.concat(out), on=["pref", "group", "year", "month"], how="left")
    young = {"75+": "75-79", "65-74": "65-69", "55-64": "55-59"}
    if set(young.values()) <= set(ex["age_group"]):
        w = ex.pivot_table(index=["pref", "year"], columns="age_group", values="licensed")
        comp = pd.concat([pd.DataFrame({"pref": [i[0] for i in w.index], "year": [i[1] for i in w.index], "group": g,
                                        "young_share": (w[y] / w[g]).values}) for g, y in young.items()])
        panel = panel.merge(comp, on=["pref", "year", "group"], how="left")
    return panel


def prep(panel, reform=REFORM, treated="75+"):
    d = panel.copy()
    d["date"] = pd.to_datetime(dict(year=d.year, month=d.month, day=1))
    d["t"] = d["date"].dt.strftime("%Y-%m")
    d["treat"] = (d["group"] == treated).astype(int)
    d["post"] = (d["date"] >= reform).astype(int)
    d["did"] = d["treat"] * d["post"]
    d["cell"] = d["pref"] + "_" + d["group"]
    d["moy"] = d["month"].astype(str)
    d["logexp"] = np.log(d["licensed"])
    for k in range(2, 13):
        d[f"s{k}"] = ((d["month"] == k) & (d["treat"] == 1)).astype(int)
    return d


def nb_did(d, outcome="crashes", extra=""):
    f = f"{outcome} ~ did + C(cell) + C(t) + " + SEAS + extra
    # alpha by the method of moments on a Poisson-fitted mean, then NB GLM with cluster-robust SE by prefecture
    pois = smf.glm(f, d, family=sm.families.Poisson(), offset=d["logexp"]).fit()
    mu = pois.mu
    alpha = max(1e-6, float(((d[outcome] - mu) ** 2 - mu).sum() / (mu ** 2).sum()))
    m = smf.glm(f, d, family=sm.families.NegativeBinomial(alpha=alpha), offset=d["logexp"]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["pref"])[0]})
    b, se = m.params["did"], m.bse["did"]
    return {"beta": b, "se": se, "irr": np.exp(b), "lo": np.exp(b - 1.96 * se), "hi": np.exp(b + 1.96 * se),
            "alpha": alpha, "n": int(m.nobs)}


def event_study(d):
    rel = ((d["date"].dt.year - REFORM.year) * 12 + d["date"].dt.month - REFORM.month) // 6  # half-year bins
    d = d.assign(rel=rel.clip(-6, 7))
    for k in sorted(d["rel"].unique()):
        if k != -1:
            d[f"e{k + 10}"] = ((d["rel"] == k) & (d["treat"] == 1)).astype(int)
    terms = [c for c in d.columns if re.fullmatch(r"e\d+", c)]
    f = "crashes ~ " + " + ".join(terms) + " + C(cell) + C(t) + " + SEAS
    m = smf.glm(f, d, family=sm.families.Poisson(), offset=d["logexp"]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["pref"])[0]})
    rows = [{"half_year_rel": int(c[1:]) - 10, "beta": m.params[c], "se": m.bse[c]} for c in terms]
    rows.append({"half_year_rel": -1, "beta": 0.0, "se": 0.0})
    return pd.DataFrame(rows).sort_values("half_year_rel")


try:  # PyTensor falls back to slow Python ops without g++ (Windows); JAX's NUTS is much faster when present
    os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")  # parallel chains on CPU
    import numpyro  # noqa: F401
    SAMPLER = "numpyro"
except ImportError:
    SAMPLER = None


def bayes(d, prior_sd=(0.5, 0.2, 1.0), draws=1000, tune=1000, chains=4, outcome="crashes", tag="", poisson=False):
    """poisson=True (fatal crashes: the ML overdispersion is ~0): Poisson likelihood and
    non-centred prefecture-by-year effects; the NB version did not converge on the sparse counts (R-hat 1.78)."""
    try:
        import pymc as pm
        import arviz as az
    except ImportError:
        print("pymc not installed: skip Bayesian model")
        return None
    res = {}
    pi = pd.factorize(d["pref"])[0]
    ci = pd.factorize(d["cell"])[0]
    ti = pd.factorize(d["t"])[0]
    yi = pd.factorize(d["year"], sort=True)[0]
    P = int(pi.max() + 1)
    Y = int(yi.max() + 1)
    for sd in prior_sd:
        with pm.Model():
            a_cell = pm.Normal("a_cell", -8, 3, shape=int(ci.max() + 1))
            s_t = pm.HalfNormal("s_t", 0.5)
            if poisson:
                g_t = s_t * pm.ZeroSumNormal("g_t_raw", sigma=1.0, shape=int(ti.max() + 1))
            else:
                g_t = pm.ZeroSumNormal("g_t", sigma=s_t, shape=int(ti.max() + 1))
            s_moy = pm.ZeroSumNormal("s_moy", sigma=0.3, shape=12)
            s_h = pm.HalfNormal("s_h", 0.2)  # prefecture-by-year shocks common to both age groups
            if poisson:
                h = s_h * pm.ZeroSumNormal("h_raw", sigma=1.0, shape=(P, Y), n_zerosum_axes=2)
            else:
                h = pm.ZeroSumNormal("h", sigma=s_h, shape=(P, Y), n_zerosum_axes=2)
            beta = pm.Normal("beta", 0, sd)
            tau = pm.HalfNormal("tau", 0.2)
            z = pm.Normal("z", 0, 1, shape=P)
            beta_p = pm.Deterministic("beta_p", beta + tau * z)
            eta = (a_cell[ci] + g_t[ti] + h[pi, yi] + d["treat"].values * s_moy[d["month"].values - 1]
                   + d["did"].values * beta_p[pi] + d["logexp"].values)
            if poisson:
                pm.Poisson("y", mu=pm.math.exp(eta), observed=d[outcome].values)
            else:
                # NB2 with Var = mu + alpha mu^2 (alpha as in the ML model of Section 4.1); PyMC's alpha is 1/alpha
                alpha = pm.HalfNormal("alpha", 0.1)
                pm.NegativeBinomial("y", mu=pm.math.exp(eta), alpha=1.0 / alpha, observed=d[outcome].values)
            kw = ({"nuts_sampler": "numpyro", "nuts_sampler_kwargs": {"chain_method": "parallel"}}
                  if SAMPLER else {})
            idata = pm.sample(draws, tune=tune, chains=chains, target_accept=0.9, random_seed=1, progressbar=False,
                              **kw)
            if sd == prior_sd[0]:
                pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=1, progressbar=False)
                ppc = idata.posterior_predictive["y"].values.reshape(-1, len(d))
                obs = d[outcome].values
                res["ppc_p_sd"] = float((ppc.std(1) > obs.std()).mean())
                res["ppc_p_zero"] = float(((ppc == 0).mean(1) > (obs == 0).mean()).mean())
                # within-cell variability over time: mean over cells of the SD of the monthly counts of the cell
                def wsd(y):
                    return pd.DataFrame({"c": ci, "y": y}).groupby("c")["y"].std().mean()
                obs_w = wsd(obs)
                rep_w = np.array([wsd(ppc[k]) for k in range(0, ppc.shape[0], max(1, ppc.shape[0] // 400))])
                res["ppc_p_within_cell_sd"] = float((rep_w > obs_w).mean())
                # Pearson-type discrepancy using the posterior mean of the expected counts
                mu_hat = ppc.mean(0)
                res["ppc_p_max_cell_count"] = float((ppc.max(1) > obs.max()).mean())
                res["pearson_ratio_obs"] = float((((obs - mu_hat) ** 2) / np.maximum(ppc.var(0), 1e-9)).mean())
                bsum = az.summary(idata, var_names=["beta_p", "z"])
                res["beta_p_z_rhat_max"] = float(bsum["r_hat"].max())
                res["beta_p_z_ess_min"] = float(bsum["ess_bulk"].min())
                bp = idata.posterior["beta_p"].values.reshape(-1, P)
                pd.DataFrame({"pref": pd.factorize(d["pref"])[1], "irr_mean": np.exp(bp).mean(0),
                              "lo": np.exp(np.percentile(bp, 2.5, 0)), "hi": np.exp(np.percentile(bp, 97.5, 0))}
                             ).to_csv(os.path.join(OUT, f"bayes_pref_effects{tag}.csv"), index=False)
            b = idata.posterior["beta"].values.ravel()
            summ = az.summary(idata, var_names=["beta", "tau", "s_h"] + ([] if poisson else ["alpha"]))
            print(az.summary(idata, var_names=["beta", "tau", "s_h", "s_t"]).to_string())
            res[f"prior_sd_{sd}"] = {"irr_mean": float(np.exp(b).mean()),
                                     "lo": float(np.exp(np.percentile(b, 2.5))),
                                     "hi": float(np.exp(np.percentile(b, 97.5))),
                                     "p_reduction": float((b < 0).mean()),
                                     "rhat_max": float(summ["r_hat"].max()),
                                     "ess_min": float(summ["ess_bulk"].min()),
                                     "tau_mean": float(summ.loc["tau", "mean"]),
                                     "tau_95": [float(np.percentile(idata.posterior["tau"].values, q)) for q in (2.5, 97.5)],
                                     "s_h_mean": float(summ.loc["s_h", "mean"])}
            if not poisson:
                a = idata.posterior["alpha"].values.ravel()
                res[f"prior_sd_{sd}"]["alpha_mean"] = float(a.mean())
                res[f"prior_sd_{sd}"]["alpha_95"] = [float(np.percentile(a, q)) for q in (2.5, 97.5)]
    return res


def figs(d, es):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    agg = d.groupby(["date", "group"]).apply(lambda g: g.crashes.sum() / g.licensed.sum() * 1e4).unstack()
    ax = agg.plot(figsize=(7, 3.5))
    ax.axvline(REFORM, ls="--", c="k")
    ax.set_ylabel("Crashes per 10,000 licence holders per month")
    ax.legend(["Aged 65 to 74" if c == "65-74" else "Aged 75 and older" for c in agg.columns], frameon=False)
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig1_rates.png"), dpi=200)
    plt.close()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.errorbar(es.half_year_rel, np.exp(es.beta), yerr=[np.exp(es.beta) - np.exp(es.beta - 1.96 * es.se),
                np.exp(es.beta + 1.96 * es.se) - np.exp(es.beta)], fmt="o", capsize=3)
    ax.axhline(1, c="k", lw=0.8)
    ax.axvline(-0.5, ls="--", c="k")
    ax.set_xlabel("Half-years relative to May 2022")
    ax.set_ylabel("Rate ratio, 75+ vs 65 to 74")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig2_event_study.png"), dpi=200)
    plt.close()


def main():
    syn = "--synthetic" in sys.argv
    panel = synthetic() if syn else add_exposure(load_npa(AGE_CODES))
    panel.to_csv(os.path.join(OUT, "panel.csv"), index=False)
    d = prep(panel)
    results = {"main_crashes": nb_did(d)}
    if d["fsi"].sum() > 0:
        results["fatal_crashes"] = nb_did(d, "fsi")
    results["excl_2020"] = nb_did(d[d.year != 2020].copy())
    results["excl_2025"] = nb_did(d[d.year != 2025].copy())
    results["pref_year_fe"] = nb_did(d, extra=" + C(pref):C(year)")
    if "young_share" in d:
        # share of the group's licence holders in its youngest five-year band, separately by age group
        d["ys_t"] = d["young_share"] * d["treat"]
        d["ys_c"] = d["young_share"] * (1 - d["treat"])
        results["composition_adj"] = nb_did(d, extra=" + ys_t + ys_c")
    # placebo 1: fake reform in May 2021, pre-period only
    pre = d[d.date < REFORM].copy()
    results["placebo_2021"] = nb_did(prep(panel[pd.to_datetime(dict(year=panel.year, month=panel.month, day=1)) < REFORM],
                                          reform=pd.Timestamp("2021-05-01")))
    # placebo 2: 65-74 vs 55-64 (no reform for either)
    if not syn:
        p2 = add_exposure(load_npa(PLACEBO_CODES))
        if p2["licensed"].notna().all():
            results["placebo_55_64"] = nb_did(prep(p2, treated="65-74"))
        p3 = add_exposure(load_npa({"55": "55-64", "75": "75+"}))
        if p3["licensed"].notna().all():
            results["control_55_64"] = nb_did(prep(p3))
    es = event_study(d)
    es.to_csv(os.path.join(OUT, "event_study.csv"), index=False)
    if "--bayes" in sys.argv:
        results["bayes"] = (bayes(d, prior_sd=(0.5,), draws=300, tune=300, chains=2) if "--quick" in sys.argv
                            else bayes(d))
    figs(d, es)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(json.dumps(results, indent=2, default=float))
    del pre


if __name__ == "__main__":
    main()
