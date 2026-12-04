"""Official October 1 population stocks by prefecture and five-year age bands.

Population Estimates, Table 10 (2018–19, 2021–24) and Table 2 (2020, 2025).
The census-year tables use the 2020 Census with imputed unknown characteristics
and the 2025 Census-based population benchmark, respectively (rounded to 1,000).
Run ASA_TSIG_DATA=<source folder> python build_population.py.
"""
import argparse
import os
from pathlib import Path
import urllib.request

import pandas as pd

DATA = Path(os.environ.get("ASA_TSIG_DATA", Path(__file__).resolve().parent / "data"))
POP = DATA / "pop"
BASE = "https://www.e-stat.go.jp/stat-search/file-download?"
TABLES = {
    2018: (0, "000031807147", "xls"),
    2019: (0, "000031921679", "xls"),
    2020: (4, "000032153670", "xls"),
    2021: (4, "000032191051", "xlsx"),
    2022: (4, "000040045496", "xlsx"),
    2023: (4, "000040166082", "xlsx"),
    2024: (4, "000040268918", "xlsx"),
    2025: (4, "000040526975", "xlsx"),
}
AGES = ("55-64", "65-74", "75+")
PREFECTURES = [f"{code:02d}" for code in range(1, 48)]
TABLE_3 = {
    2018: "2018np/zuhyou/05k30-3.xls", 2019: "2019np/zuhyou/05k01-3.xlsx",
    2021: "2021np/zuhyou/05k2021-3.xlsx", 2022: "2022np/zuhyou/05k2022-3.xlsx",
    2023: "2023np/zuhyou/05k2023-3.xlsx", 2024: "2024np/zuhyou/05k2024-3.xlsx",
}


def fetch(url, destination):
    if not destination.is_file():
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read()
        temporary = destination.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_bytes(content)
        temporary.replace(destination)
    return destination


def read_excel(path, **kwargs):
    return pd.read_excel(path, header=None, engine="calamine", **kwargs)


def read(path, year):
    table = read_excel(path)
    start_row, code_col, first_age_col = (18, 2, 18) if year == 2020 else (20, 8, 24)
    rows = table.iloc[start_row:start_row + 47]
    codes = pd.to_numeric(rows.iloc[:, code_col], errors="raise").astype(int).map("{:02d}".format)
    if list(codes) != PREFECTURES:
        raise ValueError(f"{path}: unexpected prefecture codes")
    ages = rows.iloc[:, first_age_col:first_age_col + 7].apply(pd.to_numeric, errors="raise")
    if ages.isna().any().any() or (ages <= 0).any().any():
        raise ValueError(f"{path}: incomplete age rows")
    grouped = pd.DataFrame({
        "pref": codes,
        "55-64": ages.iloc[:, :2].sum(axis=1) * 1000,
        "65-74": ages.iloc[:, 2:4].sum(axis=1) * 1000,
        "75+": ages.iloc[:, 4:].sum(axis=1) * 1000,
    })
    return grouped.melt("pref", var_name="age_group", value_name="pop").assign(year=year)


def compare_table_3(stocks, download):
    stats = {}
    for year, relative in TABLE_3.items():
        path = POP / Path(relative).name
        if download:
            fetch("https://www.stat.go.jp/data/jinsui/" + relative, path)
        elif not path.is_file():
            continue
        table = read_excel(path, dtype=str)
        rows = table.loc[table[1].str.strip().isin(PREFECTURES), [1, 6, 7]]
        rows[1] = rows[1].str.strip()
        reference = rows.set_index(1).astype(float)
        source = stocks.loc[stocks.year.eq(year)].pivot(index="pref", columns="age_group", values="pop")
        differences = pd.DataFrame({"65-74": source["65-74"] / 1000 - (reference[6] - reference[7]),
                                    "75+": source["75+"] / 1000 - reference[7]})
        if len(differences) != 47 or differences.isna().any().any():
            raise ValueError(f"{path}: missing Table 3 values")
        if differences.abs().max().max() > 1:
            raise ValueError(f"{path}: Table 3 discrepancy exceeds rounding tolerance")
        stats[year] = {age: differences[age].value_counts().sort_index().to_dict() for age in differences}
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-table-3", action="store_true", help="download broad-age cross-check tables")
    args = parser.parse_args()
    POP.mkdir(parents=True, exist_ok=True)
    stocks = pd.concat([
        read(fetch(f"{BASE}fileKind={kind}&statInfId={identifier}",
                   POP / f"age-{year}-{identifier}.{suffix}"), year)
        for year, (kind, identifier, suffix) in TABLES.items()
    ], ignore_index=True)
    rounding = compare_table_3(stocks, args.audit_table_3)
    if rounding:
        print("Rounding differences from Table 3 by year (thousands):", rounding)
    stocks = stocks[["pref", "age_group", "year", "pop"]].sort_values(["pref", "age_group", "year"])
    stocks.to_csv(DATA / "population.csv", index=False)
    print(f"{len(stocks)} official stocks, national sums over prefectures:")
    print(stocks.pivot_table(index="year", columns="age_group", values="pop", aggfunc="sum"))


if __name__ == "__main__":
    main()
