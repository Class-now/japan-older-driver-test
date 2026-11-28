"""Figure 3: posterior prefecture-specific rate ratios from the Bayesian hierarchical model (out/bayes_pref_effects.csv)."""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
NAMES = ("Hokkaido Aomori Iwate Miyagi Akita Yamagata Fukushima Ibaraki Tochigi Gunma Saitama Chiba Tokyo Kanagawa "
         "Niigata Toyama Ishikawa Fukui Yamanashi Nagano Gifu Shizuoka Aichi Mie Shiga Kyoto Osaka Hyogo Nara Wakayama "
         "Tottori Shimane Okayama Hiroshima Yamaguchi Tokushima Kagawa Ehime Kochi Fukuoka Saga Nagasaki Kumamoto Oita "
         "Miyazaki Kagoshima Okinawa").split()

b = pd.read_csv(os.path.join(OUT, "bayes_pref_effects.csv"), dtype={"pref": str}).sort_values("irr_mean")
b["name"] = [NAMES[int(p) - 1] for p in b["pref"]]
y = np.arange(len(b))
fig, ax = plt.subplots(figsize=(6.5, 8.5))
ax.errorbar(b.irr_mean, y, xerr=[b.irr_mean - b.lo, b.hi - b.irr_mean], fmt="o", ms=3.5, capsize=2, lw=0.9)
ax.axvline(1, c="k", lw=0.8)
ax.set_yticks(y)
ax.set_yticklabels(b.name, fontsize=7.5)
ax.set_ylim(-1, len(b))
ax.set_xlabel("Rate ratio, 75+ vs 65 to 74 (posterior mean and 95% interval)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig3_prefectures.png"), dpi=200)
print("wrote", os.path.join(OUT, "fig3_prefectures.png"))
