"""Download the NPA traffic-accident open data that run.py needs into data/.

Usage:
    python fetch_data.py            # honhyo 2019-2025 + item-definition PDFs + code-table page
Files already present are skipped. exposure.csv (licence holders by prefecture x age, year-end)
is not on the open-data page; build_exposure.py makes it from the driver licensing statistics.
"""
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("ASA_TSIG_DATA", os.path.join(HERE, "data"))  # download folder (default ./data)
BASE = "https://www.npa.go.jp/publications/statistics/koutsuu/opendata"
YEARS = range(2019, 2026)


def get(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print("skip", os.path.basename(dest))
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest + ".part", "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        os.replace(dest + ".part", dest)
        print("ok  ", os.path.basename(dest), os.path.getsize(dest))
        return True
    except Exception as e:  # keep going; report at the end
        print("FAIL", url, e)
        return False


def main():
    os.makedirs(DATA, exist_ok=True)
    fails = []
    for y in YEARS:
        for name in (f"honhyo_{y}.csv", f"fileteigisyo_{y}.pdf"):
            if not get(f"{BASE}/{y}/{name}", os.path.join(DATA, name)) and name.endswith(".csv"):
                fails.append(name)  # the item-definition PDFs for 2019 and 2020 are not online; they are optional
    # code tables (年齢・都道府県・当事者種別 などの CSV へのリンクが並ぶページ)
    get(f"{BASE}/koudohyou/koudohyou.html", os.path.join(DATA, "koudohyou.html"))
    if fails:
        print("\nnot fetched:", ", ".join(fails))
        print("check the file names on", f"{BASE}/index_opendata.html")
        sys.exit(1)


if __name__ == "__main__":
    main()
