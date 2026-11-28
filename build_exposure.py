"""Build exposure.csv (pref,year,age_group,licensed) from 運転免許統計 補足資料2 (計), one Excel per year.

Source: https://www.npa.go.jp/publications/statistics/koutsuu/menkyo.html
  補足資料2「年齢別・男女別免許保有者数」の計 (sub2_3). Sheets are named by prefecture
  (police regional order; 2018-2022 split in two by age). Rows are single years of age plus subtotals; column B is the 合計 of all licence types.
Usage: python build_exposure.py            # reads <DATA>/menkyo/*.xlsx, writes <DATA>/exposure.csv
"""
import csv
import os
import re
import sys
import unicodedata
import urllib.request

import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("ASA_TSIG_DATA", os.path.join(HERE, "data"))
MDIR = os.path.join(DATA, "menkyo")
B = "https://www.npa.go.jp/publications/statistics/koutsuu"
FILES = {  # year-end -> path under B
    2018: "menkyo/h30/h30_sub2_3.xlsx", 2019: "menkyo/r01/r01_sub2_3.xlsx", 2020: "menkyo/r02/r02_sub2_3.xlsx",
    2021: "menkyo/r03/r03_sub2_3.xlsx", 2022: "menkyo/r04/r04_sub2_3.xlsx", 2023: "menkyo/r05/r05_sub2_3.xlsx",
    2024: "r06sub2-3.xlsx", 2025: "r07sub2-3.xlsx",
}
GROUPS = {"55-64": range(55, 65), "65-74": range(65, 75),
          # youngest five-year band of each group, for the age-composition covariate in run.py
          "55-59": range(55, 60), "65-69": range(65, 70), "75-79": range(75, 80)}
# Sheets are in the police regional order (東京 after 福島 ...), not JIS, and 2018-2022 split each prefecture
# into two sheets (北海道１ = ages 16-59, 北海道２ = 60+). Map by name.
PREFS = ("北海道 青森 岩手 宮城 秋田 山形 福島 茨城 栃木 群馬 埼玉 千葉 東京 神奈川 新潟 富山 石川 福井 山梨 長野 岐阜 静岡 愛知 "
         "三重 滋賀 京都 大阪 兵庫 奈良 和歌山 鳥取 島根 岡山 広島 山口 徳島 香川 愛媛 高知 福岡 佐賀 長崎 熊本 大分 宮崎 鹿児島 沖縄").split()
JIS = {n: f"{i:02d}" for i, n in enumerate(PREFS, start=1)}


def fetch(year):
    dest = os.path.join(MDIR, os.path.basename(FILES[year]))
    if not os.path.exists(dest):
        os.makedirs(MDIR, exist_ok=True)
        req = urllib.request.Request(f"{B}/{FILES[year]}", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            f.write(r.read())
    return dest


def norm(x):
    return unicodedata.normalize("NFKC", str(x)).replace(" ", "").replace("　", "") if x is not None else ""


def sheet_counts(ws):
    single, over75, total = {}, None, None
    for row in ws.iter_rows(values_only=True):
        lab, val = norm(row[0]), row[1] if len(row) > 1 else None
        if not isinstance(val, (int, float)):
            continue
        if re.fullmatch(r"\d+", lab):
            single[int(lab)] = int(val)
        elif lab == "75以上":
            over75 = int(val)
        elif lab == "合計":
            total = int(val)
    return single, over75, total


def main():
    rows, checks = [], []
    for year in FILES:
        wb = openpyxl.load_workbook(fetch(year), read_only=True, data_only=True)
        by = {}
        for name in wb.sheetnames:
            key = re.sub(r"\d+$", "", norm(name)).replace("沖繩", "沖縄")
            single, over75, total = sheet_counts(wb[name])
            d = by.setdefault(key, {"single": {}, "over75": None, "total": 0})
            d["single"].update(single)
            if over75 is not None:
                d["over75"] = over75
            d["total"] += total or 0
        unknown = set(by) - set(JIS) - {"全国"}
        if unknown or set(JIS) - set(by):
            sys.exit(f"{year}: sheet names not matched: {sorted(unknown)} / missing {sorted(set(JIS) - set(by))}")
        for name, code in JIS.items():
            d = by[name]
            single = d["single"]
            over75 = d["over75"] if d["over75"] is not None else sum(v for a, v in single.items() if a >= 75)
            for g, ages in GROUPS.items():
                missing = [a for a in ages if a not in single]
                if missing:
                    sys.exit(f"{year} {name}: ages {missing} not found")
                rows.append((code, year, g, sum(single[a] for a in ages)))
            rows.append((code, year, "75+", over75))
        nat = sum(by[n]["total"] for n in JIS)
        nat75, nattot = by["全国"]["over75"], by["全国"]["total"]
        s75 = sum(r[3] for r in rows if r[1] == year and r[2] == "75+")
        checks.append((year, nattot, nat, nat75, s75))
    with open(os.path.join(DATA, "exposure.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pref", "year", "age_group", "licensed"])
        w.writerows(rows)
    print("year  national_total  sum_of_prefs  national_75+  sum_75+")
    for c in checks:
        print(*c)
    print("rows", len(rows), "->", os.path.join(DATA, "exposure.csv"))


if __name__ == "__main__":
    main()
