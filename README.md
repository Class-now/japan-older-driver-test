# Japan's 2022 driving skills reform

Replication code for *What Can Aggregate Crash Data Rule Out? Partial Identification of Japan's 2022 Driving Skills Reform*.

The main analysis uses injury and fatal crash counts and official resident populations for ages
55–64, 65–74 and 75 or older. It uses 13 complete half-years from May 2019 through October 2025.
The population-rate comparison is national. Prefectures are data units and have no separate
treatment assignment. The second stage bounds changes in crashes for a fixed, would-be eligible
stratum under ranges for baseline crash share, scheduled exposure and effects on other drivers.
The HAC projections are sensitivity calculations. A separate Gaussian AR(1) reference provides
conditional coverage at the three specified autocorrelations when its model and the causal
assumptions hold.

The repository also preserves the original per-licence benchmark and its supporting calculations.

The code builds a prefecture-by-month panel (47 prefectures × 84 months, 2019–2025) of injury crashes in which party A was a motor-vehicle driver aged 75+ or 65–74 (and 55–64 for the placebo and the alternative comparison group) from the National Police Agency's record-level open data, uses licence holders by prefecture and single year of age as exposure, and estimates

- negative binomial difference-in-differences models with prefecture-by-age and month fixed effects and age-specific seasonality (standard errors clustered by prefecture),
- an event study in half-years around May 2022,
- placebo tests (fictitious reform in May 2021; 65–74 vs 55–64),
- robustness variants (excluding 2020, excluding 2025, age-composition adjustment, 55–64 as the comparison group),
- relaxed parallel trends (relative linear trend over the whole period; pre-reform relative trend extrapolated) and minimum detectable effects,
- a Bayesian hierarchical model with prefecture-varying effects (PyMC, NumPyro NUTS), prior sensitivity and posterior predictive checks, also fitted to fatal crashes and with 55–64 as the comparison group,
- the checks of Table 2 for fatal crashes (55–64 comparison, age-composition adjustment, excluding 2025),
- a spillover check: injuries to pedestrians and cyclists aged 75+ vs 65–74 hit by motor vehicles, with population as exposure.

## Data

All inputs are public and are downloaded by the scripts:

- Crash records (本票, 2019–2025) and code tables: https://www.npa.go.jp/publications/statistics/koutsuu/opendata/index_opendata.html
- Driver licensing statistics, supplementary table 2 (licence holders by prefecture and single year of age, year-end 2018–2025): https://www.npa.go.jp/publications/statistics/koutsuu/menkyo.html
- Population estimates, prefecture-by-five-year-age tables (October 1, 2018–2025): https://www.stat.go.jp/data/jinsui/

## Running

```
pip install pandas numpy scipy statsmodels matplotlib openpyxl python-calamine pymc arviz numpyro jax
export ASA_TSIG_DATA=./data          # where the downloads go (default: ./data)
python fetch_data.py                 # crash records (~430 MB)
python build_exposure.py             # licence holders -> exposure.csv
python run.py                        # frequentist models, figures -> out/
python run.py --bayes                # adds the Bayesian hierarchical model
python make_fig3.py                  # prefecture forest plot
python trend.py                      # relaxed parallel trends -> out/results_trend.json
python extra_bayes.py                # Bayesian fits for fatal crashes and 55-64, MDEs -> out/results_extra.json
python fatal_extra.py                # fatal-crash checks -> out/results_fatal.json
python build_population.py --audit-table-3  # official stocks and broad-age rounding check
python spill.py                      # older pedestrians and cyclists -> out/results_spill.json
python inference_extra.py            # t(46) and two-way clustered intervals -> out/results_inference.json
python review_extra.py               # coverage ramp, national series, pre-trend power -> out/results_review.json
python identification.py --rebuild-counts  # recheck NPA counts, project aggregate and target effects
python simulate_identification.py          # 500 replications per design, seed 20261204
```

`identification.py` uses the `out/panel.csv` made by `run.py`. After one successful run with
`--rebuild-counts`, rerun without the flag to reuse `out/crashes_55_64.csv`. The headline results
are in `out/results_identification.json`, the simulation diagnostics in
`out/results_identification_simulation.json`, and the two paper figures in
`out/fig_aggregate_sensitivity.png` and `out/fig_exclusion_frontier.png`. The main analysis
does not need the Bayesian model. The Bayesian commands are for the legacy benchmark.

`inference_extra.py` needs only `out/panel.csv`; `review_extra.py` needs `out/panel.csv`, `out/event_study.csv` and `out/bayes_pref_effects*.csv`, so run them after `run.py --bayes` and `extra_bayes.py`.

`run.py --synthetic --bayes --quick` runs the whole pipeline on simulated data in a few minutes.

## Files

| File | What it does |
|---|---|
| `fetch_data.py` | downloads the crash records and item-definition PDFs |
| `build_exposure.py` | builds `exposure.csv` (pref, year, age_group, licensed) from the licensing statistics and checks prefecture sums against national totals |
| `run.py` | builds the panel and fits all models; writes `out/results.json`, `out/event_study.csv`, `out/bayes_pref_effects.csv`, `out/fig1_rates.png`, `out/fig2_event_study.png` |
| `check_poisson.py` | compares the Poisson and negative binomial estimates |
| `trend.py` | difference-in-differences with group-specific linear trends, including a one-step pre-trend model whose standard error includes the trend's uncertainty (`out/results_trend.json`) |
| `extra_bayes.py` | minimum detectable effects and the Bayesian model for fatal crashes and for 55–64 as the comparison group (`out/results_extra.json`, `out/bayes_pref_effects_fatal.csv`, `out/bayes_pref_effects_c55.csv`) |
| `fatal_extra.py` | fatal crashes with 55–64 as the comparison group, adjusted for age composition, and without 2025 (`out/results_fatal.json`) |
| `build_population.py` | builds `population.csv` (pref, year, age_group, pop) from official five-year age tables, including the 2020 and 2025 census-based stocks |
| `identification.py` | national population-rate regressions, relative-magnitude bounds, placebo checks, linear programs and exclusion frontiers |
| `simulate_identification.py` | finite-sample experiments and optimization edge checks |
| `spill.py` | difference-in-differences for pedestrians and cyclists aged 75+ vs 65–74 as party B (`out/results_spill.json`, `out/event_study_spill.csv`) |
| `make_fig3.py` | draws the prefecture-specific posterior rate ratios (`out/fig3_prefectures.png`) |
| `inference_extra.py` | refits the main and fatal-crash models with model-based, prefecture-clustered and prefecture-and-month clustered standard errors, each with normal and t(46) critical values, and the overdispersion with and without prefecture-by-year fixed effects (`out/results_inference.json`) |
| `review_extra.py` | the coverage-ramp dose model (full effect once every driver in the age group has renewed under the new rules), the national monthly series with Newey-West standard errors and a break-month ranking, pre-trend power (Roth 2022), prefecture heterogeneity by size, and age composition (`out/results_review.json`) |

## Licence

MIT
