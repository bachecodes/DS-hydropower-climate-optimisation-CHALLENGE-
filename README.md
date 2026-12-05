# Hydropower Climate Optimisation Challenge: EDA

Exploratory data analysis for the Zindi Hydropower Climate Optimisation challenge
(predict daily electricity consumption in kWh per data user, one month ahead).

## Goal
Understand the zero inflation, outages, climate relationships and the train/test shift
so later modelling decisions are justified by evidence.

## Key findings
Full table with evidence and decisions: [findings.md](findings.md).

- **72.9% of source-days are zero**, and 98.8% of those zeros are outages (no voltage), not idle consumers.
- **Outages are pole-wide** and **Jan-Jun 2024 is a full shutdown** (restart on 3 Jul 2024).
- **Heavy right tail:** the top 1% of source-days carry 51% of all kWh, and devices 18, 32, 13 and 2 carry 73% of a naive baseline's error.
- **The test window is much colder and snowier** than the data just before it: 17 of 31 freezing days against 2 of 31.
- Temperature effects are **confounded by the restart ramp**, and there is **no day-of-week effect**.

![Zero and outage share by month](figures/02_zero_outage_by_month.png)
![System kWh vs temperature and snow cover](figures/03_system_kwh_vs_climate.png)
![Pre-test vs test window](figures/08_train_vs_test.png)

## Project structure
```
data/raw/         Zindi / climate files (not pushed)
data/processed/   daily.csv built from the 5-minute data (not pushed)
figures/          plots saved by the notebook, numbered by section
eda.ipynb         main EDA notebook
findings.md       findings and the decisions they justify
```

## Getting the data
1. Download the files from the Zindi challenge page. Put `Kalam_Climate_Data.xlsx` in `data/raw/`.
2. Build the daily file from the 5-minute data (one row per `Source` per day with `kwh`, `n_readings`,
   `v_red_mean`, `current_mean`) and save it as `data/processed/daily.csv`.

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
jupyter notebook eda.ipynb
```


- "Phase" means the operating phase in time (pre-shutdown, wind-down, shutdown, restart ramp, post-restart).
