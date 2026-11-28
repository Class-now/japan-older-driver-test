"""Spillover check (Section 5.5): older pedestrians and cyclists hit by motor vehicles.

If the 2022 skills test moved some drivers aged 75+ off the road, more of them walk or cycle, and the
number of 75+ pedestrians/cyclists injured by motor vehicles could rise relative to 65-74.
Outcome: crashes with party B a pedestrian (61) or cyclist (51, 52) aged 75+ (treated) or 65-74
(control), and party A a motor-vehicle driver (types 01-36), by prefecture x month.
Exposure: population by prefecture x age group (build_population.py), interpolated to months.
Same NB DiD as run.py (cell FE, month FE, treated-group seasonality, prefecture-clustered SE),
plus pedestrians and cyclists separately, fatal crashes, 2025 excluded, the pre-trend extrapolation,
and a half-year event study.  Output: out/results_spill.json, out/event_study_spill.csv

Usage:  ASA_TSIG_DATA=<data folder> python spill.py
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import run

PED, CYC = {"61"}, {"51", "52"}
MOTOR = {f"{k:02d}" for k in range(1, 37)}
AGES = {"65": "65-74", "75": "75+"}


def read_raw():
    frames = []
    pat = r"^都道府県コード$|発生日時年|発生日時月|年齢.*当事者[AB]|^死者数$|当事者種別.*当事者[AB]"
    for f in sorted(glob.glob(os.path.join(run.DATA, "honhyo_*.csv"))):
        head = pd.read_csv(f, encoding="cp932", dtype=str, nrows=0).columns
        d = pd.read_csv(f, encoding="cp932", dtype=str,
                        usecols=[c for c in head if re.search(pat, re.sub(r"\s", "", c))])
        frames.append(pd.DataFrame({
            "pref": d[run.col(d, r"^都道府県コード$")].str.zfill(2).map(run.NPA_TO_JIS),
            "year": d[run.col(d, r"発生日時年")].astype(int),
            "month": d[run.col(d, r"発生日時月")].astype(int),
            "ageB": d[run.col(d, r"年齢.*当事者B")].str.zfill(2),
            "typeA": d[run.col(d, r"当事者種別.*当事者A")].str.zfill(2),
            "typeB": d[run.col(d, r"当事者種別.*当事者B")].str.zfill(2),
            "dead": pd.to_numeric(d[run.col(d, r"^死者数$")], errors="coerce").fillna(0),
        }))
    raw = pd.concat(frames, ignore_index=True)
    raw = raw[raw.year.isin(run.YEARS) & raw.pref.notna() & raw.typeA.isin(MOTOR) & raw.ageB.isin(AGES)]
    raw = raw.assign(group=raw.ageB.map(AGES))
    print("party B types, 75+:", raw[raw.group == "75+"].typeB.value_counts().head(8).to_dict())
    return raw


def panel(raw, types):
    x = raw[raw.typeB.isin(types)]
    p = x.groupby(["pref", "year", "month", "group"]).agg(crashes=("ageB", "size"),
                                                        fsi=("dead", lambda s: int((s > 0).sum())))
    full = pd.MultiIndex.from_product([sorted(run.NPA_TO_JIS_VALUES), list(run.YEARS), range(1, 13), sorted(AGES.values())],
                                      names=["pref", "year", "month", "group"])
    p = p.reindex(full, fill_value=0).reset_index()
    pop = pd.read_csv(os.path.join(run.DATA, "population.csv"), dtype={"pref": str})
    pop["pref"] = pop["pref"].str.zfill(2)
    out = []
    for (pr, g), e in pop.groupby(["pref", "age_group"]):  # 1 October stocks -> months, log-linear
        s = pd.Series(np.log(e["pop"].values), index=pd.to_datetime(e["year"].astype(str) + "-10-01"))
        idx = pd.date_range("2019-01-01", "2025-12-01", freq="MS")
        s = s.reindex(s.index.union(idx)).interpolate("time").ffill().bfill().loc[idx]
        out.append(pd.DataFrame({"pref": pr, "group": g, "year": idx.year, "month": idx.month, "licensed": np.exp(s.values)}))
    p = p.merge(pd.concat(out), on=["pref", "group", "year", "month"], how="left")
    assert p["licensed"].notna().all()
    return run.prep(p)  # run.prep uses the column 'licensed' as the exposure; here it holds population


def trend_pre(d):
    d = d.assign(tr=d["treat"] * ((d["year"] - 2019) * 12 + d["month"] - 1) / 12.0)
    pre = d[d["post"] == 0]
    m = smf.glm("crashes ~ tr + C(cell) + C(t) + " + run.SEAS, pre, family=sm.families.Poisson(),
                offset=pre["logexp"]).fit()
    r = run.nb_did(d.assign(logexp=d["logexp"] + m.params["tr"] * d["tr"]))
    r["pre_slope_per_year"] = float(m.params["tr"])
    return r


def main():
    raw = read_raw()
    res = {}
    d = panel(raw, PED | CYC)
    res["n_crashes"] = d.groupby("group")["crashes"].sum().to_dict()
    res["ped_cyc"] = run.nb_did(d)
    res["ped_cyc_fatal"] = run.nb_did(d, "fsi")
    res["ped_cyc_excl_2025"] = run.nb_did(d[d.year != 2025].copy())
    res["ped_cyc_trend_pre"] = trend_pre(d)
    res["placebo_2021"] = run.nb_did(run.prep(d[d.date < run.REFORM][["pref", "year", "month", "group", "crashes", "fsi", "licensed"]],
                                              reform=pd.Timestamp("2021-05-01")))
    es = run.event_study(d)
    es.to_csv(os.path.join(run.OUT, "event_study_spill.csv"), index=False)
    for name, types in (("pedestrian", PED), ("cyclist", CYC)):
        dd = panel(raw, types)
        res[f"{name}_n"] = dd.groupby("group")["crashes"].sum().to_dict()
        res[name] = run.nb_did(dd)
    # raw rates per 100,000 population per year, before vs after
    r = d.assign(per=np.where(d.post == 1, "post", "pre")).groupby(["group", "per"])[["crashes", "licensed"]].sum()
    res["rate_per_100k_year"] = {f"{g}_{p}": float(v.crashes / v.licensed * 1e5 * 12) for (g, p), v in r.iterrows()}
    print(json.dumps(res, indent=2, default=float))
    with open(os.path.join(run.OUT, "results_spill.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)


if __name__ == "__main__":
    main()
