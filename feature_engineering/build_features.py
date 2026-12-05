"""
Leakage-Free Multi-Origin 31-Day Feature Engineering Pipeline
for the IBM SkillsBuild Hydropower Climate Optimisation Challenge (Zindi).

Inputs (read-only from feature_engineering/outputs/):
  - daily_electricity_cleaned.parquet
  - daily_climate_cleaned.parquet
  - source_metadata.parquet
  - zindi_original/SampleSubmission.csv

Outputs (saved to feature_engineering/outputs/):
  - train_features.parquet
  - test_features.parquet
  - feature_manifest.json
  - feature_validation_report.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
SAMPLE_SUB_CSV = PROJECT_ROOT / "zindi_original" / "SampleSubmission.csv"

TEST_ORIGIN = pd.Timestamp("2024-09-23")
FORECAST_HORIZON = 31
# Coprime to 7 (gcd(6, 7) = 1) so training origins cover all 7 weekdays evenly
TRAIN_ORIGIN_STRIDE_DAYS = 6
MIN_HISTORY_CALENDAR_DAYS = 32  # requires origin - 31d >= first_observed_date so [origin-30d, origin] are strictly post-install complete days

# 5 chronological rolling-origin validation origins (exact multiples of 6 days before 2024-08-23)
ROLLING_VAL_ORIGINS = [
    "2023-11-27",  # Autumn cooling
    "2024-02-25",  # Winter shutdown
    "2024-05-25",  # Spring transition
    "2024-07-18",  # Summer ramp-up
    "2024-08-23",  # Late-summer pre-test window (2024-08-24 .. 2024-09-23)
]


def load_clean_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load preprocessed daily datasets and SampleSubmission."""
    elec = pd.read_parquet(OUTPUT_DIR / "daily_electricity_cleaned.parquet")
    clim = pd.read_parquet(OUTPUT_DIR / "daily_climate_cleaned.parquet")
    meta = pd.read_parquet(OUTPUT_DIR / "source_metadata.parquet")
    ss = pd.read_csv(SAMPLE_SUB_CSV)

    elec["date"] = pd.to_datetime(elec["date"]).dt.normalize()
    clim["date"] = pd.to_datetime(clim["date"]).dt.normalize()
    meta["first_observed_date"] = pd.to_datetime(meta["first_observed_date"]).dt.normalize()
    meta["last_observed_date"] = pd.to_datetime(meta["last_observed_date"]).dt.normalize()
    return elec, clim, meta, ss


def build_climate_features(clim: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer target-date aligned climate features on a strictly calendar-contiguous daily frame.
    All units verified in preprocessing: temperatures in °C, precip/snowfall/rainfall in mm,
    wind in m/s, snow cover and RH in %, freezing hours in hours/day.
    """
    full_dates = pd.date_range(clim["date"].min(), clim["date"].max(), freq="D")
    df = clim.set_index("date").reindex(full_dates).rename_axis("target_date").reset_index()
    assert df["temp_mean_c"].isna().sum() == 0, "Climate series has missing calendar days!"

    # Rename base target-date climate columns with clear `clim_` prefix
    base = pd.DataFrame({"target_date": df["target_date"]})
    base["clim_temp_mean_c"] = df["temp_mean_c"].astype(np.float32)
    base["clim_temp_min_c"] = df["temp_min_c"].astype(np.float32)
    base["clim_temp_max_c"] = df["temp_max_c"].astype(np.float32)
    base["clim_temp_range_c"] = df["temp_range_c"].astype(np.float32)
    base["clim_freezing_hours"] = df["freezing_hours"].astype(np.int8)
    base["clim_snow_cover_pct"] = df["snow_cover_mean_pct"].astype(np.float32)
    base["clim_snowfall_mm"] = df["snowfall_mm"].astype(np.float32)
    base["clim_total_precip_mm"] = df["total_precip_mm"].astype(np.float32)
    base["clim_rainfall_mm"] = df["rainfall_mm"].astype(np.float32)
    base["clim_wind_speed_mean_ms"] = df["wind_speed_mean_ms"].astype(np.float32)
    base["clim_wind_speed_max_ms"] = df["wind_speed_max_ms"].astype(np.float32)
    base["clim_dewpoint_depression_c"] = df["dewpoint_depression_mean_c"].astype(np.float32)
    base["clim_rel_humidity_pct"] = df["rel_humidity_mean_pct"].astype(np.float32)

    # 7-day changes & snow-melt proxies (calendar-indexed)
    base["clim_temp_diff_7d"] = (df["temp_mean_c"] - df["temp_mean_c"].shift(7)).astype(np.float32)
    base["clim_snow_cover_diff_1d"] = (df["snow_cover_mean_pct"] - df["snow_cover_mean_pct"].shift(1)).astype(np.float32)
    base["clim_snow_cover_diff_7d"] = (df["snow_cover_mean_pct"] - df["snow_cover_mean_pct"].shift(7)).astype(np.float32)

    snow_melt_1d = np.clip(df["snow_cover_mean_pct"].shift(1) - df["snow_cover_mean_pct"], 0.0, None)
    snow_melt_7d = np.clip(df["snow_cover_mean_pct"].shift(7) - df["snow_cover_mean_pct"], 0.0, None)
    base["clim_snow_melt_proxy_1d"] = snow_melt_1d.astype(np.float32)
    base["clim_snow_melt_proxy_7d"] = snow_melt_7d.astype(np.float32)
    base["clim_melt_degree_proxy"] = (
        np.clip(df["temp_mean_c"], 0.0, None) * (df["snow_cover_mean_pct"] / 100.0)
    ).astype(np.float32)

    # Rolling climate windows (7, 14, 30 days)
    for w in (7, 14, 30):
        base[f"clim_temp_mean_roll_{w}d"] = df["temp_mean_c"].rolling(w, min_periods=1).mean().astype(np.float32)
        base[f"clim_temp_min_roll_{w}d"] = df["temp_min_c"].rolling(w, min_periods=1).min().astype(np.float32)
        base[f"clim_precip_sum_{w}d"] = df["total_precip_mm"].rolling(w, min_periods=1).sum().astype(np.float32)
        base[f"clim_rainfall_sum_{w}d"] = df["rainfall_mm"].rolling(w, min_periods=1).sum().astype(np.float32)
        base[f"clim_snowfall_sum_{w}d"] = df["snowfall_mm"].rolling(w, min_periods=1).sum().astype(np.float32)
        base[f"clim_snow_cover_mean_{w}d"] = df["snow_cover_mean_pct"].rolling(w, min_periods=1).mean().astype(np.float32)
        base[f"clim_snow_melt_sum_{w}d"] = snow_melt_1d.rolling(w, min_periods=1).sum().astype(np.float32)
        base[f"clim_rel_humidity_mean_{w}d"] = df["rel_humidity_mean_pct"].rolling(w, min_periods=1).mean().astype(np.float32)
        base[f"clim_wind_speed_mean_{w}d"] = df["wind_speed_mean_ms"].rolling(w, min_periods=1).mean().astype(np.float32)

    # Cumulative freezing hours & cold-snap indicators
    for w in (7, 14, 30):
        base[f"clim_freezing_hours_sum_{w}d"] = df["freezing_hours"].rolling(w, min_periods=1).sum().astype(np.float32)

    # Hydrological-year cumulative freezing hours (reset July 1 each year for seasonal comparability)
    hydro_year = np.where(df["target_date"].dt.month >= 7, df["target_date"].dt.year, df["target_date"].dt.year - 1)
    base["clim_freezing_hours_hydro_cum"] = (
        df["freezing_hours"].groupby(hydro_year).cumsum().astype(np.float32)
    )

    is_freeze_day = (df["temp_mean_c"] <= 0.0).astype(np.int8)
    freeze_grp = (is_freeze_day == 0).cumsum()
    consec_freeze = is_freeze_day.groupby(freeze_grp).cumsum()
    base["clim_is_freezing_day"] = is_freeze_day
    base["clim_consec_freezing_days"] = consec_freeze.astype(np.int16)
    base["clim_cold_snap_3d"] = (consec_freeze >= 3).astype(np.int8)
    base["clim_temp_anomaly_30d"] = (base["clim_temp_mean_c"] - base["clim_temp_mean_roll_30d"]).astype(np.float32)

    return base


def _compute_single_source_origin_history(grp: pd.DataFrame) -> pd.DataFrame:
    """
    Compute causal electricity-history features for one Source on a calendar-complete daily grid.
    Every value at row `date = T` uses ONLY observations in `[first_observed_date, T]`.
    Partial days (`is_partial_day == True`) are masked to NaN for electricity metrics so
    truncated observations never distort lags, rolling stats, EWM, expanding stats, or switches,
    while partial-observation metadata is preserved separately.
    """
    dmin = grp["date"].min()
    dmax = grp["date"].max()
    cal_idx = pd.date_range(dmin, dmax, freq="D")

    s = grp.set_index("date").reindex(cal_idx)
    if s["daily_kwh"].isna().any():
        raise ValueError(f"Source {grp['Source'].iloc[0]} has missing calendar days in span!")

    complete_mask = ~s["is_partial_day"].astype(bool)
    kwh_raw = s["daily_kwh"].astype(np.float64)
    kwh = kwh_raw.where(complete_mask)
    curr = s["avg_current"].astype(np.float64).where(complete_mask)
    pf = s["avg_power_factor"].astype(np.float64).where(complete_mask)
    pf_act = s["avg_power_factor_active"].astype(np.float64).where(complete_mask)
    out_sh = s["outage_share"].astype(np.float64).where(complete_mask)
    act_sh = s["active_share"].astype(np.float64).where(complete_mask)

    is_pos = pd.Series(
        np.where(complete_mask, (kwh_raw > 0.0).astype(np.float64), np.nan),
        index=cal_idx,
    )
    kwh_pos_only = kwh_raw.where(complete_mask & (kwh_raw > 0.0))

    out = pd.DataFrame({"origin_date": cal_idx})
    out["Source"] = grp["Source"].iloc[0]
    out["elec_history_days"] = np.arange(1, len(cal_idx) + 1, dtype=np.int16)
    out["elec_install_day_coverage_ratio"] = np.float32(float(s["n_readings"].iloc[0]) / 288.0)

    # Lags at origin_date (T - 0, 1, 7, 14, 30) - NaN if that lag day was partial
    out["elec_kwh_origin"] = kwh.values.astype(np.float32)
    for lag in (1, 7, 14, 30):
        out[f"elec_kwh_lag_{lag}d"] = kwh.shift(lag).values.astype(np.float32)

    # Rolling kWh mean & std (7, 14, 30 days ending at origin_date; ignores partial-day NaNs)
    for w in (7, 14, 30):
        out[f"elec_kwh_roll_mean_{w}d"] = kwh.rolling(w, min_periods=1).mean().values.astype(np.float32)
        out[f"elec_kwh_roll_std_{w}d"] = kwh.rolling(w, min_periods=2).std().values.astype(np.float32)

    # Exponentially weighted means (spans 7, 14, 30; ignore_na=True skips partial days cleanly)
    for span in (7, 14, 30):
        out[f"elec_kwh_ewm_{span}d"] = kwh.ewm(span=span, adjust=False, ignore_na=True).mean().values.astype(np.float32)

    # Active-day shares (7, 14, 30 complete days)
    for w in (7, 14, 30):
        out[f"elec_active_day_share_{w}d"] = is_pos.rolling(w, min_periods=1).mean().values.astype(np.float32)

    # Days since last positive complete day (NaN if never positive up to origin_date)
    dates_s = pd.Series(cal_idx, index=cal_idx)
    last_pos_date = dates_s.where(is_pos == 1.0).ffill()
    out["elec_days_since_last_positive"] = (dates_s - last_pos_date).dt.days.values.astype(np.float32)
    out["elec_has_positive_history"] = last_pos_date.notna().values.astype(np.int8)

    # Consecutive zero-consumption complete days ending at origin_date
    is_zero_complete = (complete_mask & (kwh_raw == 0.0)).astype(np.int16)
    pos_grp = (is_pos == 1.0).cumsum()
    consec_zero = is_zero_complete.groupby(pos_grp).cumsum()
    out["elec_consec_zero_days"] = consec_zero.values.astype(np.int16)

    # On/off transitions over 7, 14, 30 days computed strictly across complete days
    complete_switches = is_pos.dropna().diff().abs().fillna(0.0)
    switches = complete_switches.reindex(cal_idx)
    for w in (7, 14, 30):
        out[f"elec_on_off_switches_{w}d"] = (
            switches.rolling(w, min_periods=1).sum().fillna(0.0).values.astype(np.int16)
        )

    # Positive-day-only consumption mean & std (30d and expanding history; NaN preserved if <1 / <2 positive days)
    out["elec_pos_only_mean_30d"] = kwh_pos_only.rolling(30, min_periods=1).mean().values.astype(np.float32)
    out["elec_pos_only_std_30d"] = kwh_pos_only.rolling(30, min_periods=2).std().values.astype(np.float32)
    out["elec_pos_only_mean_all"] = kwh_pos_only.expanding(min_periods=1).mean().values.astype(np.float32)
    out["elec_pos_only_std_all"] = kwh_pos_only.expanding(min_periods=2).std().values.astype(np.float32)

    # Recent consumption trends
    out["elec_trend_7d_vs_30d_diff"] = (
        out["elec_kwh_roll_mean_7d"] - out["elec_kwh_roll_mean_30d"]
    ).astype(np.float32)
    out["elec_trend_ewm_7d_vs_30d"] = (
        out["elec_kwh_ewm_7d"] - out["elec_kwh_ewm_30d"]
    ).astype(np.float32)
    out["elec_trend_7d_vs_30d_ratio"] = np.where(
        out["elec_kwh_roll_mean_30d"] > 0.0,
        out["elec_kwh_roll_mean_7d"] / out["elec_kwh_roll_mean_30d"],
        np.nan,
    ).astype(np.float32)
    # Vectorized 7-day OLS slope over [t-6..t]
    weights = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]) / 28.0
    slope_7d = sum(w_i * kwh.shift(6 - i) for i, w_i in enumerate(weights))
    out["elec_kwh_slope_7d"] = slope_7d.values.astype(np.float32)

    # Historical averages of current, power factor, outage share, active share
    out["elec_current_roll_mean_7d"] = curr.rolling(7, min_periods=1).mean().values.astype(np.float32)
    out["elec_current_roll_mean_30d"] = curr.rolling(30, min_periods=1).mean().values.astype(np.float32)
    out["elec_current_hist_mean"] = curr.expanding(min_periods=1).mean().values.astype(np.float32)

    out["elec_pf_roll_mean_7d"] = pf.rolling(7, min_periods=1).mean().values.astype(np.float32)
    out["elec_pf_roll_mean_30d"] = pf.rolling(30, min_periods=1).mean().values.astype(np.float32)
    out["elec_pf_active_roll_mean_30d"] = pf_act.rolling(30, min_periods=1).mean().values.astype(np.float32)

    out["elec_outage_share_roll_mean_7d"] = out_sh.rolling(7, min_periods=1).mean().values.astype(np.float32)
    out["elec_outage_share_roll_mean_30d"] = out_sh.rolling(30, min_periods=1).mean().values.astype(np.float32)
    out["elec_outage_share_hist_mean"] = out_sh.expanding(min_periods=1).mean().values.astype(np.float32)

    out["elec_active_share_roll_mean_7d"] = act_sh.rolling(7, min_periods=1).mean().values.astype(np.float32)
    out["elec_active_share_roll_mean_30d"] = act_sh.rolling(30, min_periods=1).mean().values.astype(np.float32)
    out["elec_active_share_hist_mean"] = act_sh.expanding(min_periods=1).mean().values.astype(np.float32)

    return out


def build_origin_frozen_electricity_features(elec: pd.DataFrame) -> pd.DataFrame:
    """Compute all causal origin-frozen electricity history features across all 585 sources."""
    frames = []
    for _, grp in elec.groupby("Source", sort=False):
        frames.append(_compute_single_source_origin_history(grp))
    return pd.concat(frames, ignore_index=True)


def build_origin_frozen_system_features(elec: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute origin-frozen pole-level and system-wide activity summaries.
    Consumption and active-source summaries use ONLY complete source-days (~is_partial_day)
    so partial install/retirement days do not distort totals or shares; partial-source counts
    are preserved separately as metadata.
    """
    e_full = elec.loc[~elec["is_partial_day"]].copy()
    e_full["is_pos"] = (e_full["daily_kwh"] > 0.0).astype(np.int32)
    e_part = elec.loc[elec["is_partial_day"]].copy()

    # System-wide daily summary (complete source-days + partial count metadata)
    sys_daily = (
        e_full.groupby("date", as_index=False)
        .agg(
            sys_installed_sources=("Source", "nunique"),
            sys_active_sources=("is_pos", "sum"),
            sys_total_kwh=("daily_kwh", "sum"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    sys_partial_cnt = e_part.groupby("date", as_index=False)["Source"].nunique().rename(
        columns={"Source": "sys_partial_sources_at_origin"}
    )
    sys_cal = pd.date_range(elec["date"].min(), elec["date"].max(), freq="D")
    sys_daily = sys_daily.set_index("date").reindex(sys_cal).rename_axis("origin_date").reset_index()
    sys_daily = sys_daily.merge(
        sys_partial_cnt.rename(columns={"date": "origin_date"}), on="origin_date", how="left"
    )
    sys_daily["sys_partial_sources_at_origin"] = sys_daily["sys_partial_sources_at_origin"].fillna(0).astype(np.int16)
    sys_daily["sys_active_share_at_origin"] = (
        sys_daily["sys_active_sources"] / sys_daily["sys_installed_sources"]
    ).astype(np.float32)
    sys_daily["sys_active_sources_at_origin"] = sys_daily["sys_active_sources"].astype("Int16")
    sys_daily["sys_installed_sources_at_origin"] = sys_daily["sys_installed_sources"].fillna(0).astype(np.int16)
    sys_daily["sys_kwh_roll_mean_7d"] = sys_daily["sys_total_kwh"].rolling(7, min_periods=1).mean().astype(np.float32)
    sys_daily["sys_kwh_roll_mean_30d"] = sys_daily["sys_total_kwh"].rolling(30, min_periods=1).mean().astype(np.float32)
    sys_daily["sys_active_sources_roll_mean_7d"] = (
        sys_daily["sys_active_sources"].rolling(7, min_periods=1).mean().astype(np.float32)
    )
    sys_feats = sys_daily[
        [
            "origin_date",
            "sys_installed_sources_at_origin",
            "sys_active_sources_at_origin",
            "sys_active_share_at_origin",
            "sys_partial_sources_at_origin",
            "sys_kwh_roll_mean_7d",
            "sys_kwh_roll_mean_30d",
            "sys_active_sources_roll_mean_7d",
        ]
    ]

    # Pole-level daily summary (complete source-days only)
    pole_daily = (
        e_full.groupby(["pole_id", "date"], as_index=False)
        .agg(
            pole_installed_sources=("Source", "nunique"),
            pole_active_sources=("is_pos", "sum"),
            pole_total_kwh=("daily_kwh", "sum"),
        )
        .sort_values(["pole_id", "date"])
        .reset_index(drop=True)
    )
    pole_frames = []
    for pid, pgrp in pole_daily.groupby("pole_id", sort=False):
        pcal = pd.date_range(pgrp["date"].min(), pgrp["date"].max(), freq="D")
        ps = pgrp.set_index("date").reindex(pcal).rename_axis("origin_date").reset_index()
        ps["pole_id"] = np.int16(pid)
        ps["pole_installed_sources_at_origin"] = ps["pole_installed_sources"].fillna(0).astype(np.int16)
        ps["pole_active_sources_at_origin"] = ps["pole_active_sources"].astype("Int16")
        ps["pole_active_share_at_origin"] = (
            ps["pole_active_sources"] / ps["pole_installed_sources"]
        ).astype(np.float32)
        ps["pole_kwh_roll_mean_7d"] = ps["pole_total_kwh"].rolling(7, min_periods=1).mean().astype(np.float32)
        ps["pole_kwh_roll_mean_30d"] = ps["pole_total_kwh"].rolling(30, min_periods=1).mean().astype(np.float32)
        ps["pole_active_sources_roll_mean_7d"] = (
            ps["pole_active_sources"].rolling(7, min_periods=1).mean().astype(np.float32)
        )
        pole_frames.append(
            ps[
                [
                    "origin_date",
                    "pole_id",
                    "pole_installed_sources_at_origin",
                    "pole_active_sources_at_origin",
                    "pole_active_share_at_origin",
                    "pole_kwh_roll_mean_7d",
                    "pole_kwh_roll_mean_30d",
                    "pole_active_sources_roll_mean_7d",
                ]
            ]
        )
    pole_feats = pd.concat(pole_frames, ignore_index=True)
    return sys_feats, pole_feats


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add target-date calendar and horizon features."""
    doy = df["target_date"].dt.dayofyear.astype(np.float64)
    dow = df["target_date"].dt.dayofweek.astype(np.int8)
    cal = pd.DataFrame(
        {
            "day_of_week": dow,
            "is_weekend": (dow >= 5).astype(np.int8),
            "month": df["target_date"].dt.month.astype(np.int8),
            "dow_sin": np.sin(2.0 * np.pi * dow.astype(np.float64) / 7.0).astype(np.float32),
            "dow_cos": np.cos(2.0 * np.pi * dow.astype(np.float64) / 7.0).astype(np.float32),
            "doy_sin": np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32),
            "doy_cos": np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32),
        },
        index=df.index,
    )
    return pd.concat([df, cal], axis=1)


def build_forecast_frames(
    elec: pd.DataFrame,
    meta: pd.DataFrame,
    ss: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build training and test multi-origin 31-day scaffolds.

    Training eligibility for (origin_date, Source):
      - Source has >= MIN_HISTORY_CALENDAR_DAYS by origin_date
      - All 31 target dates (origin_date + 1 .. + 31) exist in `elec` AND are complete days (is_partial_day == False)
    """
    max_elec_date = elec["date"].max()
    last_train_origin = max_elec_date - pd.Timedelta(days=FORECAST_HORIZON)
    # Build stride backward from last_train_origin so 2024-08-23 is included exactly
    n_steps = (last_train_origin - (elec["date"].min() + pd.Timedelta(days=MIN_HISTORY_CALENDAR_DAYS))).days // TRAIN_ORIGIN_STRIDE_DAYS
    first_train_origin = last_train_origin - pd.Timedelta(days=n_steps * TRAIN_ORIGIN_STRIDE_DAYS)
    train_origins = pd.date_range(first_train_origin, last_train_origin, freq=f"{TRAIN_ORIGIN_STRIDE_DAYS}D")

    # Identify complete-target eligibility per (origin_date, Source)
    # A source is eligible at origin O iff first_observed_date <= O - (MIN_HISTORY_CALENDAR_DAYS - 1)
    # and all 31 target days [O+1 .. O+31] are observed & complete.
    complete_targets = elec.loc[~elec["is_partial_day"], ["Source", "date", "daily_kwh"]].rename(
        columns={"date": "target_date", "daily_kwh": "target_daily_kwh"}
    )

    horizons = pd.DataFrame({"horizon_day": np.arange(1, FORECAST_HORIZON + 1, dtype=np.int8)})

    train_pairs = []
    for origin in train_origins:
        cutoff_first = origin - pd.Timedelta(days=MIN_HISTORY_CALENDAR_DAYS - 1)
        cutoff_last = origin + pd.Timedelta(days=FORECAST_HORIZON)
        elig_sources = meta.loc[
            (meta["first_observed_date"] <= cutoff_first)
            & (meta["last_observed_date"] >= cutoff_last),
            ["Source", "pole_id", "data_user_id", "phase", "in_sample_submission"],
        ].copy()
        if elig_sources.empty:
            continue
        elig_sources["origin_date"] = origin
        train_pairs.append(elig_sources)

    train_origins_df = pd.concat(train_pairs, ignore_index=True)
    train_scaffold = train_origins_df.merge(horizons, how="cross")
    train_scaffold["target_date"] = train_scaffold["origin_date"] + pd.to_timedelta(
        train_scaffold["horizon_day"], unit="D"
    )
    train_scaffold["target_end_date"] = train_scaffold["origin_date"] + pd.Timedelta(days=FORECAST_HORIZON)

    # Inner-join complete targets and keep only (origin_date, Source) pairs with all 31 complete days
    train_scaffold = train_scaffold.merge(
        complete_targets, on=["Source", "target_date"], how="inner"
    )
    pair_counts = train_scaffold.groupby(["origin_date", "Source"])["horizon_day"].transform("size")
    train_scaffold = train_scaffold.loc[pair_counts == FORECAST_HORIZON].reset_index(drop=True)

    # Official test scaffold aligned to SampleSubmission
    ss_parsed = ss[["ID"]].copy()
    ext = ss_parsed["ID"].str.extract(r"^(\d{4}-\d{2}-\d{2})_(consumer_device_\d+_data_user_\d+)$")
    ss_parsed["target_date"] = pd.to_datetime(ext[0])
    ss_parsed["Source"] = ext[1]
    ss_parsed["origin_date"] = TEST_ORIGIN
    ss_parsed["horizon_day"] = (ss_parsed["target_date"] - TEST_ORIGIN).dt.days.astype(np.int8)
    ss_parsed["target_end_date"] = TEST_ORIGIN + pd.Timedelta(days=FORECAST_HORIZON)
    test_scaffold = ss_parsed.merge(
        meta[["Source", "pole_id", "data_user_id", "phase", "in_sample_submission"]],
        on="Source",
        how="left",
    )

    return train_scaffold, test_scaffold


def run_leakage_and_integrity_assertions(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    elec: pd.DataFrame,
    ss: pd.DataFrame,
    feature_cols: list[str],
    elec_hist_cols: list[str],
    sys_cols: list[str],
) -> dict:
    """Execute strict automated verification assertions and return structured report."""
    # 1. No target-date electricity measurements in predictor list
    forbidden_target_cols = {
        "daily_kwh",
        "target_daily_kwh",
        "avg_current",
        "max_current",
        "avg_power_factor",
        "avg_power_factor_active",
        "avg_voltage",
        "avg_voltage_online",
        "outage_share",
        "active_share",
        "n_readings",
        "n_outage_readings",
        "n_active_readings",
        "is_partial_day",
    }
    overlap_forbidden = sorted(set(feature_cols) & forbidden_target_cols)
    assert not overlap_forbidden, f"Forbidden target-day electricity columns in predictors: {overlap_forbidden}"

    # 2. Every (origin_date, Source) has exact 31 horizon days
    tr_cnt = train_df.groupby(["origin_date", "Source"])["horizon_day"].nunique()
    te_cnt = test_df.groupby(["origin_date", "Source"])["horizon_day"].nunique()
    assert (tr_cnt == FORECAST_HORIZON).all(), "Training origin-source pairs without 31 horizon days!"
    assert (te_cnt == FORECAST_HORIZON).all(), "Test origin-source pairs without 31 horizon days!"

    # 3. Test coverage: 194 sources x 31 days = 6014 & exact ID mapping to SampleSubmission
    assert len(test_df) == 6014, f"Expected 6014 test rows, got {len(test_df)}"
    assert test_df["Source"].nunique() == 194, f"Expected 194 test sources, got {test_df['Source'].nunique()}"
    assert (test_df["origin_date"] == TEST_ORIGIN).all(), "Test origin mismatch!"
    assert set(test_df["ID"]) == set(ss["ID"]) and len(test_df["ID"]) == len(ss["ID"]), "Test ID mismatch vs SampleSubmission!"

    # 4. No duplicate (origin_date, Source, horizon_day) keys
    assert train_df.duplicated(["origin_date", "Source", "horizon_day"]).sum() == 0, "Duplicate keys in train!"
    assert test_df.duplicated(["origin_date", "Source", "horizon_day"]).sum() == 0, "Duplicate keys in test!"

    # 5. Training targets contain zero partial days AND 30-day lookback [origin-30d, origin] contains zero partial days
    partial_keys = elec.loc[elec["is_partial_day"], ["Source", "date"]].rename(columns={"date": "target_date"})
    partial_hits = train_df[["Source", "target_date"]].merge(partial_keys, on=["Source", "target_date"], how="inner")
    assert len(partial_hits) == 0, f"Found {len(partial_hits)} partial days in training targets!"

    partial_src_dates = elec.loc[elec["is_partial_day"], ["Source", "date"]]
    for label, frame in [("train", train_df), ("test", test_df)]:
        pairs = frame[["origin_date", "Source"]].drop_duplicates().merge(partial_src_dates, on="Source", how="inner")
        in_30d = pairs[
            (pairs["date"] >= pairs["origin_date"] - pd.Timedelta(days=30))
            & (pairs["date"] <= pairs["origin_date"])
        ]
        assert len(in_30d) == 0, f"Found {len(in_30d)} partial days in [origin-30d, origin] for {label}!"

    # 6. Independent causal spot-check: recompute key features using ONLY complete elec[date <= origin_date]
    sample_pairs = train_df[["origin_date", "Source"]].drop_duplicates().sample(n=15, random_state=42)
    test_sample = test_df[["origin_date", "Source"]].drop_duplicates().sample(n=5, random_state=42)
    check_pairs = pd.concat([sample_pairs, test_sample], ignore_index=True)

    max_causal_diff = 0.0
    for _, row in check_pairs.iterrows():
        o_dt = row["origin_date"]
        src = row["Source"]
        hist = elec[(elec["Source"] == src) & (elec["date"] <= o_dt) & (~elec["is_partial_day"])].sort_values("date")
        assert hist["date"].max() == o_dt, "Origin date missing or partial in history!"
        expected_lag0 = float(hist.iloc[-1]["daily_kwh"])
        expected_roll7 = float(hist.tail(7)["daily_kwh"].mean())
        expected_ewm14 = float(hist["daily_kwh"].ewm(span=14, adjust=False, ignore_na=True).mean().iloc[-1])

        sub = train_df if o_dt != TEST_ORIGIN else test_df
        feat_rows = sub[(sub["origin_date"] == o_dt) & (sub["Source"] == src)]
        # Also verify broadcast invariance across all 31 horizon days
        assert feat_rows[elec_hist_cols + sys_cols].nunique(dropna=False).max() <= 1, (
            f"Frozen features vary across horizon days for {src} @ {o_dt}!"
        )
        obs_lag0 = float(feat_rows["elec_kwh_origin"].iloc[0])
        obs_roll7 = float(feat_rows["elec_kwh_roll_mean_7d"].iloc[0])
        obs_ewm14 = float(feat_rows["elec_kwh_ewm_14d"].iloc[0])
        max_causal_diff = max(
            max_causal_diff,
            abs(expected_lag0 - obs_lag0),
            abs(expected_roll7 - obs_roll7),
            abs(expected_ewm14 - obs_ewm14),
        )

        # System frozen spot check (complete source-days only)
        sys_hist = elec[(elec["date"] == o_dt) & (~elec["is_partial_day"])]
        assert int(feat_rows["sys_installed_sources_at_origin"].iloc[0]) == int(sys_hist["Source"].nunique())
        assert int(feat_rows["sys_active_sources_at_origin"].iloc[0]) == int((sys_hist["daily_kwh"] > 0).sum())

    assert max_causal_diff < 1e-5, f"Causal recomputation mismatch: {max_causal_diff}"

    # 7. Chronological rolling-origin validation folds
    fold_reports = []
    val_fold_id = np.full(len(train_df), -1, dtype=np.int8)
    for fold_idx, v_str in enumerate(ROLLING_VAL_ORIGINS):
        v_dt = pd.Timestamp(v_str)
        max_train_origin = v_dt - pd.Timedelta(days=FORECAST_HORIZON)
        tr_mask = train_df["target_end_date"] <= v_dt
        va_mask = train_df["origin_date"] == v_dt
        assert (train_df.loc[tr_mask, "origin_date"] <= max_train_origin).all()
        assert (train_df.loc[tr_mask, "target_date"].max() <= v_dt), "Target leakage across fold boundary!"
        assert va_mask.sum() > 0, f"Empty validation fold for origin {v_str}!"
        val_fold_id[va_mask.to_numpy()] = np.int8(fold_idx)
        fold_reports.append(
            {
                "fold_id": fold_idx,
                "val_origin": v_str,
                "val_target_start": str((v_dt + pd.Timedelta(days=1)).date()),
                "val_target_end": str((v_dt + pd.Timedelta(days=FORECAST_HORIZON)).date()),
                "max_allowed_train_origin": str(max_train_origin.date()),
                "max_allowed_train_target_date": v_str,
                "n_train_rows": int(tr_mask.sum()),
                "n_train_origins": int(train_df.loc[tr_mask, "origin_date"].nunique()),
                "n_val_rows": int(va_mask.sum()),
                "n_val_sources": int(train_df.loc[va_mask, "Source"].nunique()),
            }
        )

    train_df["val_fold_id"] = val_fold_id

    return {
        "assertions_passed": True,
        "forbidden_target_cols_in_predictors": overlap_forbidden,
        "train_horizon_days_per_pair_exact_31": True,
        "test_horizon_days_per_pair_exact_31": True,
        "test_rows": int(len(test_df)),
        "test_unique_sources": int(test_df["Source"].nunique()),
        "test_ids_exact_match_sample_submission": True,
        "duplicate_keys_train": 0,
        "duplicate_keys_test": 0,
        "partial_days_in_train_targets": 0,
        "partial_days_in_30d_lookback_train": 0,
        "partial_days_in_30d_lookback_test": 0,
        "causal_spot_check_pairs": int(len(check_pairs)),
        "causal_spot_check_max_abs_diff": float(max_causal_diff),
        "rolling_origin_folds": fold_reports,
    }


def analyze_collinearity(train_df: pd.DataFrame, numeric_cols: list[str], threshold: float = 0.98) -> dict:
    """Inspect exact-duplicate, zero-variance, and extreme-correlation pairs on training rows only."""
    sub = train_df[numeric_cols]
    zero_var = [c for c in numeric_cols if sub[c].nunique(dropna=True) <= 1]
    corr = sub.corr().abs()
    high_pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr.iloc[i, j]
            if pd.notna(val) and val >= threshold:
                high_pairs.append({"col_a": cols[i], "col_b": cols[j], "abs_corr": round(float(val), 5)})
    return {
        "zero_variance_cols": zero_var,
        "high_correlation_pairs_ge_0_98": high_pairs,
    }


def main() -> None:
    t0 = time.time()
    print("Loading cleaned preprocessing outputs...")
    elec, clim, meta, ss = load_clean_inputs()

    print("Building calendar-complete climate features...")
    clim_feats = build_climate_features(clim)

    print("Building origin-frozen electricity history features...")
    elec_hist_feats = build_origin_frozen_electricity_features(elec)

    print("Building origin-frozen pole and system features...")
    sys_feats, pole_feats = build_origin_frozen_system_features(elec)

    print("Constructing multi-origin training and official test scaffolds...")
    train_df, test_df = build_forecast_frames(elec, meta, ss)

    # Merge origin-frozen electricity, system, pole, climate, and calendar features
    def enrich(df: pd.DataFrame) -> pd.DataFrame:
        out = df.merge(elec_hist_feats, on=["origin_date", "Source"], how="left")
        out = out.merge(sys_feats, on="origin_date", how="left")
        out = out.merge(pole_feats, on=["origin_date", "pole_id"], how="left")
        out = out.merge(clim_feats, on="target_date", how="left")
        out = add_calendar_features(out)
        out = out.copy()
        out["pole_id"] = out["pole_id"].astype("category")
        out["phase"] = out["phase"].astype("category")
        return out

    train_df = enrich(train_df)
    test_df = enrich(test_df)
    # Restore SampleSubmission exact row order for test_df
    test_df = ss[["ID"]].merge(test_df, on="ID", how="left")

    # Organize feature groups
    id_meta_cols = ["origin_date", "target_date", "target_end_date", "Source", "data_user_id", "in_sample_submission"]
    target_col = "target_daily_kwh"

    elec_hist_cols = [c for c in elec_hist_feats.columns if c not in ("origin_date", "Source")]
    sys_cols = [
        c for c in sys_feats.columns if c != "origin_date"
    ] + [
        c for c in pole_feats.columns if c not in ("origin_date", "pole_id")
    ]
    static_cols = ["pole_id", "phase"]
    clim_cols = [c for c in clim_feats.columns if c != "target_date"]
    cal_cols = ["horizon_day", "day_of_week", "is_weekend", "month", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
    feature_cols = static_cols + cal_cols + elec_hist_cols + sys_cols + clim_cols

    print("Running automated leakage & integrity assertions...")
    val_report = run_leakage_and_integrity_assertions(
        train_df=train_df,
        test_df=test_df,
        elec=elec,
        ss=ss,
        feature_cols=feature_cols,
        elec_hist_cols=elec_hist_cols,
        sys_cols=sys_cols,
    )

    numeric_features = [c for c in feature_cols if c not in static_cols]
    collinearity = analyze_collinearity(train_df, numeric_features, threshold=0.98)

    # Missing-value summary (preserving meaningful NaNs)
    train_nulls = {c: int(train_df[c].isna().sum()) for c in feature_cols if train_df[c].isna().any()}
    test_nulls = {c: int(test_df[c].isna().sum()) for c in feature_cols if test_df[c].isna().any()}

    val_report["collinearity_audit_train_only"] = collinearity
    val_report["missing_values_train_nonzero"] = train_nulls
    val_report["missing_values_test_nonzero"] = test_nulls
    val_report["train_shape"] = list(train_df.shape)
    val_report["test_shape"] = list(test_df.shape)
    val_report["elapsed_seconds"] = round(time.time() - t0, 2)

    manifest = {
        "test_origin": str(TEST_ORIGIN.date()),
        "forecast_horizon_days": FORECAST_HORIZON,
        "train_origin_stride_days": TRAIN_ORIGIN_STRIDE_DAYS,
        "min_history_calendar_days": MIN_HISTORY_CALENDAR_DAYS,
        "target_col": target_col,
        "identifier_and_split_cols": id_meta_cols + ["val_fold_id"],
        "test_submission_id_col": "ID",
        "feature_count": len(feature_cols),
        "feature_groups": {
            "static": static_cols,
            "calendar": cal_cols,
            "electricity_history_frozen": elec_hist_cols,
            "system_and_pole_frozen": sys_cols,
            "climate_target_date": clim_cols,
        },
        "all_model_features": feature_cols,
        "categorical_features": static_cols,
        "nan_preservation_policy": (
            "Partial historical days are masked to NaN before computing lags/rolling/EWM/expanding/switch "
            "features (with elec_install_day_coverage_ratio and sys_partial_sources_at_origin preserving "
            "partial-day context without introducing constant or duplicate columns). "
            "NaNs are also intentionally preserved in elec_days_since_last_positive (never active yet), "
            "elec_pos_only_* (0 or <2 positive days), elec_trend_7d_vs_30d_ratio (30d mean == 0), "
            "and elec_pf_active_roll_mean_30d (0 active readings in 30d)."
        ),
    }

    print("Saving train_features.parquet, test_features.parquet, manifest, and validation report...")
    train_df.to_parquet(OUTPUT_DIR / "train_features.parquet", index=False)
    test_df.to_parquet(OUTPUT_DIR / "test_features.parquet", index=False)
    (OUTPUT_DIR / "feature_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "feature_validation_report.json").write_text(json.dumps(val_report, indent=2), encoding="utf-8")

    print("\n=== FEATURE ENGINEERING SUMMARY ===")
    print(f"train_features shape: {train_df.shape} | origins: {train_df['origin_date'].nunique()} ({train_df['origin_date'].min().date()} .. {train_df['origin_date'].max().date()})")
    print(f"test_features shape:  {test_df.shape} | origin: {TEST_ORIGIN.date()} | targets: {test_df['target_date'].min().date()} .. {test_df['target_date'].max().date()}")
    print("Feature group counts:", {k: len(v) for k, v in manifest["feature_groups"].items()})
    print("Train missing-value counts (non-zero only):", train_nulls)
    print("Test missing-value counts (non-zero only):", test_nulls)
    print("High-correlation pairs (>=0.98) on train:", len(collinearity["high_correlation_pairs_ge_0_98"]))
    for p in collinearity["high_correlation_pairs_ge_0_98"]:
        print(" ", p)
    print("Rolling-origin folds:")
    for f in val_report["rolling_origin_folds"]:
        print(" ", f)
    print(f"All assertions passed in {val_report['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
