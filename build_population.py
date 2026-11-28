"""Population by prefecture x age group (65-74, 75+), 1 October of each year -> <data>/population.csv.

Source: Statistics Bureau of Japan, Population Estimates, Table 3 (prefecture x three age bands, with
"of which 75 and over"), thousands of persons, total population incl. foreigners.
  https://www.stat.go.jp/data/jinsui/<YYYY>np/zuhyou/05k<..>-3.xlsx   (2018: 05k30-3.xls, 2019: 05k01-3.xlsx)
2020 is a census year (no Table 3 in the estimates series) and 2025 is not yet published: 2020 is the
log-linear interpolation of 2019 and 2021, 2025 the log-linear extrapolation of 2023-2024.

Usage:  ASA_TSIG_DATA=<data folder> python build_population.py
"""
import os
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("ASA_TSIG_DATA", os.path.join(HERE, "data"))
POP = os.path.join(DATA, "pop")
FILES = {2018: "2018np/zuhyou/05k30-3.xls", 2019: "2019np/zuhyou/05k01-3.xlsx", 2021: "2021np/zuhyou/05k2021-3.xlsx",
         2022: "2022np/zuhyou/05k2022-3.xlsx", 2023: "2023np/zuhyou/05k2023-3.xlsx", 2024: "2024np/zuhyou/05k2024-3.xlsx"}
BASE = "https://www.stat.go.jp/data/jinsui/"


def fetch(rel):
    dest = os.path.join(POP, os.path.basename(rel))
    if not os.path.exists(dest):
        req = urllib.request.Request(BASE + rel, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            f.write(r.read())
    return dest


def read(path, year):
    d = pd.read_excel(path, header=None, dtype=str)
    rows = []
    for _, r in d.iterrows():
        code = str(r[1]).strip()
        if len(code) == 2 and code.isdigit() and 1 <= int(code) <= 47:
            # columns 4-7 = both sexes: under 15, 15-64, 65+, of which 75+ (thousands)
            p65, p75 = float(r[6]), float(r[7])
            rows += [(code, year, "65-74", (p65 - p75) * 1000), (code, year, "75+", p75 * 1000)]
    out = pd.DataFrame(rows, columns=["pref", "year", "age_group", "pop"])
    if len(out) != 94:
        raise ValueError(f"{path}: {len(out)} rows, expected 94")
    return out


def main():
    os.makedirs(POP, exist_ok=True)
    frames = [read(fetch(rel), y) for y, rel in FILES.items()]
    p = pd.concat(frames)
    w = p.pivot_table(index=["pref", "age_group"], columns="year", values="pop")
    w[2020] = np.exp((np.log(w[2019]) + np.log(w[2021])) / 2)
    w[2025] = np.exp(2 * np.log(w[2024]) - np.log(w[2023]))
    w = w[sorted(w.columns)]
    out = w.stack().rename("pop").reset_index()
    out.to_csv(os.path.join(DATA, "population.csv"), index=False)
    nat = out.groupby(["year", "age_group"])["pop"].sum().unstack() / 1e6
    print("national totals (millions):\n", nat.round(2))


if __name__ == "__main__":
    main()
