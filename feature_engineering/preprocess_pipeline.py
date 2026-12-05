"""
Reproducible Data Preprocessing Pipeline for the IBM SkillsBuild
Hydropower Climate Optimisation Challenge (Zindi).

Reads raw original Zindi files (read-only):
  - zindi_original/Data (1)/Data.csv
  - zindi_original/Climate Data/Climate Data/Kalam Climate Data.xlsx
  - zindi_original/SampleSubmission.csv

Writes cleaned daily datasets & audit metadata to:
  - feature_engineering/outputs/daily_electricity_cleaned.parquet
  - feature_engineering/outputs/daily_climate_cleaned.parquet
  - feature_engineering/outputs/source_metadata.parquet
  - feature_engineering/outputs/preprocessing_audit_summary.json
"""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZINDI_DIR = PROJECT_ROOT / "zindi_original"
RAW_DATA_CSV = ZINDI_DIR / "Data (1)" / "Data.csv"
RAW_CLIMATE_XLSX = ZINDI_DIR / "Climate Data" / "Climate Data" / "Kalam Climate Data.xlsx"
SAMPLE_SUB_CSV = ZINDI_DIR / "SampleSubmission.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def _read_xlsx_sheet1_stdlib(path: Path) -> pd.DataFrame:
    """Parse Sheet1 of an .xlsx file without requiring openpyxl."""
    ns = {
        "a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    }
    with zipfile.ZipFile(path, "r") as z:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            ss_root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            t_tag = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"
            for si in ss_root.findall("a:si", ns):
                shared_strings.append("".join(t.text or "" for t in si.iter(t_tag)))

        wb = ET.fromstring(z.read("xl/workbook.xml"))
        first_sheet = wb.findall(".//a:sheet", ns)[0]
        rid = first_sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]

        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rel_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        target = rel_map[rid]
        if not target.startswith("xl/"):
            target = "xl/" + target.lstrip("/")

        sheet_xml = ET.fromstring(z.read(target))
        rows: list[list[str | None]] = []
        t_tag = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"
        for row in sheet_xml.findall(".//a:sheetData/a:row", ns):
            vals: dict[int, str | None] = {}
            for c in row.findall("a:c", ns):
                ref = c.attrib.get("r", "")
                col_idx = 0
                for ch in ref:
                    if ch.isalpha():
                        col_idx = col_idx * 26 + (ord(ch.upper()) - ord("A") + 1)
                    else:
                        break
                col_idx -= 1
                ctype = c.attrib.get("t", "")
                v_el = c.find("a:v", ns)
                is_el = c.find("a:is", ns)
                val = None
                if ctype == "s" and v_el is not None:
                    val = shared_strings[int(v_el.text)]
                elif ctype == "inlineStr" and is_el is not None:
                    val = "".join(t.text or "" for t in is_el.iter(t_tag))
                elif v_el is not None:
                    val = v_el.text
                vals[col_idx] = val
            if vals:
                max_i = max(vals.keys())
                rows.append([vals.get(i) for i in range(max_i + 1)])

    max_col = max((i for r in rows for i, v in enumerate(r) if v is not None), default=-1) + 1
    header = [
        rows[0][i] if i < len(rows[0]) and rows[0][i] is not None else f"col_{i}"
        for i in range(max_col)
    ]
    data_rows = [(r + [None] * (max_col - len(r)))[:max_col] for r in rows[1:]]
    return pd.DataFrame(data_rows, columns=header)


def load_raw_climate(path: Path = RAW_CLIMATE_XLSX) -> pd.DataFrame:
    """Load hourly Kalam climate Excel sheet with exact rounded timestamps."""
    df = _read_xlsx_sheet1_stdlib(path)
    excel_serial = pd.to_numeric(df["Date Time"], errors="raise")
    # Excel serial dates suffer microsecond float drift; round to nearest minute (all rows are exact :00)
    df["date_time"] = (
        pd.Timestamp("1899-12-30") + pd.to_timedelta(excel_serial, unit="D")
    ).dt.round("min")

    rename_map = {
        "Temperature (°C)": "temp_c",
        "Dewpoint Temperature (°C)": "dewpoint_c",
        "U Wind Component (m/s)": "u_wind_ms",
        "V Wind Component (m/s)": "v_wind_ms",
        # Raw Excel headers say (mm), but audit proved ERA5-Land cumulative meters (m) reset at 01:00
        "Total Precipitation (mm)": "tp_cum_m",
        "Snowfall (mm)": "sf_cum_m",
        "Snow Cover (%)": "snow_cover_pct",
    }
    df = df.rename(columns=rename_map)
    for col in rename_map.values():
        df[col] = pd.to_numeric(df[col], errors="raise")

    df = df[["date_time", *rename_map.values()]].sort_values("date_time").reset_index(drop=True)
    return df


def build_daily_climate(hourly: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Aggregate hourly ERA5-Land climate data to daily granularity.

    Key corrections applied:
    1. ERA5-Land tp_cum_m and sf_cum_m accumulate from 00:00 of day D through 00:00 of day D+1
       (resetting at 01:00). We de-accumulate to hourly increments, clip tiny float noise (<0),
       convert meters -> millimeters (* 1000), and attribute each interval ending at `dt`
       to `(dt - 1 second).date` (so 00:00 of D+1 closes day D).
    2. Instantaneous variables (temp, dewpoint, wind, snow_cover) at `dt` are aggregated
       by calendar date `dt.date`, excluding the lone 2024-10-25 00:00 closing timestamp
       from instantaneous daily stats so 2024-10-25 is not emitted as a 1-hour partial day.
    """
    df = hourly.copy()

    # De-accumulate ERA5-Land precipitation & snowfall
    is_reset_hour = df["date_time"].dt.hour == 1
    for cum_col, step_col in [("tp_cum_m", "precip_step_mm"), ("sf_cum_m", "snowfall_step_mm")]:
        diff_m = df[cum_col].diff()
        step_m = np.where(is_reset_hour | diff_m.isna(), df[cum_col], diff_m)
        step_m = np.clip(step_m, 0.0, None)  # removes tiny float drift (~ -1e-7 m)
        df[step_col] = step_m * 1000.0  # convert meters -> mm

    # Enforce physical consistency snowfall <= total precipitation (removes ~1e-7 float drift)
    df["snowfall_step_mm"] = np.minimum(df["snowfall_step_mm"], df["precip_step_mm"])
    df["rainfall_step_mm"] = df["precip_step_mm"] - df["snowfall_step_mm"]

    # Interval ending at 00:00 of day D+1 represents hour 23:00-24:00 of day D
    df["accum_date"] = (df["date_time"] - pd.Timedelta(seconds=1)).dt.normalize()
    daily_precip = (
        df.groupby("accum_date", as_index=False)[
            ["precip_step_mm", "snowfall_step_mm", "rainfall_step_mm"]
        ]
        .sum()
        .rename(
            columns={
                "accum_date": "date",
                "precip_step_mm": "total_precip_mm",
                "snowfall_step_mm": "snowfall_mm",
                "rainfall_step_mm": "rainfall_mm",
            }
        )
    )

    # Hourly derived instantaneous variables
    # Magnus formula for relative humidity (%)
    a_mag, b_mag = 17.625, 243.04
    rh = 100.0 * np.exp(
        (a_mag * df["dewpoint_c"]) / (b_mag + df["dewpoint_c"])
        - (a_mag * df["temp_c"]) / (b_mag + df["temp_c"])
    )
    df["rel_humidity_pct"] = np.clip(rh, 0.0, 100.0)
    df["dewpoint_depression_c"] = df["temp_c"] - df["dewpoint_c"]
    df["wind_speed_ms"] = np.hypot(df["u_wind_ms"], df["v_wind_ms"])
    df["is_freezing_hour"] = (df["temp_c"] <= 0.0).astype(np.int8)
    df["inst_date"] = df["date_time"].dt.normalize()

    # Exclude trailing 2024-10-25 00:00:00 (only 1 hour; used above to close 2024-10-24 precip)
    last_ts = df["date_time"].max()
    inst_df = df
    trailing_midnight_dropped = False
    if last_ts.hour == 0 and (df["inst_date"] == last_ts.normalize()).sum() == 1:
        inst_df = df[df["inst_date"] < last_ts.normalize()].copy()
        trailing_midnight_dropped = True

    daily_inst = inst_df.groupby("inst_date", as_index=False).agg(
        n_climate_hours=("temp_c", "size"),
        temp_mean_c=("temp_c", "mean"),
        temp_min_c=("temp_c", "min"),
        temp_max_c=("temp_c", "max"),
        freezing_hours=("is_freezing_hour", "sum"),
        dewpoint_mean_c=("dewpoint_c", "mean"),
        dewpoint_min_c=("dewpoint_c", "min"),
        dewpoint_max_c=("dewpoint_c", "max"),
        dewpoint_depression_mean_c=("dewpoint_depression_c", "mean"),
        rel_humidity_mean_pct=("rel_humidity_pct", "mean"),
        u_wind_mean_ms=("u_wind_ms", "mean"),
        v_wind_mean_ms=("v_wind_ms", "mean"),
        wind_speed_mean_ms=("wind_speed_ms", "mean"),
        wind_speed_max_ms=("wind_speed_ms", "max"),
        snow_cover_mean_pct=("snow_cover_pct", "mean"),
        snow_cover_min_pct=("snow_cover_pct", "min"),
        snow_cover_max_pct=("snow_cover_pct", "max"),
    )
    daily_inst = daily_inst.rename(columns={"inst_date": "date"})
    daily_inst["temp_range_c"] = daily_inst["temp_max_c"] - daily_inst["temp_min_c"]
    daily_inst["is_complete_climate_day"] = daily_inst["n_climate_hours"] == 24

    daily_climate = daily_inst.merge(daily_precip, on="date", how="left")
    daily_climate = daily_climate.sort_values("date").reset_index(drop=True)

    meta = {
        "raw_hourly_rows": int(len(hourly)),
        "raw_min_datetime": str(hourly["date_time"].min()),
        "raw_max_datetime": str(hourly["date_time"].max()),
        "trailing_midnight_dropped_from_inst": trailing_midnight_dropped,
        "daily_rows": int(len(daily_climate)),
        "daily_min_date": str(daily_climate["date"].min().date()),
        "daily_max_date": str(daily_climate["date"].max().date()),
        "incomplete_climate_days": int((~daily_climate["is_complete_climate_day"]).sum()),
        "precip_unit_conversion": "raw ERA5-Land cumulative meters (m) de-accumulated at 01:00 reset and multiplied by 1000 -> mm",
    }
    return daily_climate, meta


def load_sample_submission_keys(path: Path = SAMPLE_SUB_CSV) -> tuple[pd.DataFrame, set[str]]:
    """Parse SampleSubmission IDs into forecast date and Source keys."""
    ss = pd.read_csv(path)
    ext = ss["ID"].str.extract(r"^(\d{4}-\d{2}-\d{2})_(consumer_device_(\d+)_data_user_(\d+))$")
    if ext.isna().any().any():
        raise ValueError("SampleSubmission contains unparseable ID rows.")
    ss["date"] = pd.to_datetime(ext[0])
    ss["Source"] = ext[1]
    ss["device_id"] = ext[2].astype(np.int16)
    ss["data_user_id"] = ext[3].astype(np.int16)
    return ss, set(ss["Source"].unique())


def build_daily_electricity(
    ss_sources: set[str],
    raw_csv_path: Path = RAW_DATA_CSV,
    chunksize: int = 1_000_000,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Stream the 2.97 GB 5-minute Data.csv in chunks and aggregate to daily Source granularity.

    Preserves full daily activity/outage/electrical telemetry without leaking future dates.
    """
    t0 = time.time()
    usecols = [
        "date_time",
        "v_red",
        "v_blue",
        "v_yellow",
        "current",
        "power_factor",
        "kwh",
        "Source",
        "consumer_device_9",
        "consumer_device_x",
    ]
    dtypes = {
        "v_red": np.float64,
        "v_blue": np.float64,
        "v_yellow": np.float64,
        "current": np.float64,
        "power_factor": np.float64,
        "kwh": np.float64,
        "Source": str,
        "consumer_device_9": np.int8,
        "consumer_device_x": np.int16,
    }

    # Accumulators keyed by (Source, date_str)
    # Using vectorized per-chunk groupby, then combining partial chunk sums across boundaries.
    chunk_aggs: list[pd.DataFrame] = []
    total_rows = 0
    cd9_mismatch = 0
    cdx_mismatch = 0
    formula_max_err = 0.0

    # Track per-source phase non-null counts & exact timestamp min/max
    phase_counts: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    source_min_ts: dict[str, pd.Timestamp] = {}
    source_max_ts: dict[str, pd.Timestamp] = {}

    for idx, chunk in enumerate(
        pd.read_csv(raw_csv_path, usecols=usecols, dtype=dtypes, chunksize=chunksize)
    ):
        total_rows += len(chunk)

        # Verify extra metadata columns
        ext = chunk["Source"].str.extract(r"^consumer_device_(\d+)_data_user_(\d+)$")
        parsed_dev = ext[0].astype(np.int16)
        cdx_mismatch += int((chunk["consumer_device_x"] != parsed_dev).sum())
        cd9_mismatch += int((chunk["consumer_device_9"] != (parsed_dev == 9).astype(np.int8)).sum())

        # Combine single-phase voltage columns
        v_active = chunk["v_red"].fillna(chunk["v_blue"]).fillna(chunk["v_yellow"])
        # Verify kwh formula on sample/all rows
        calc_kwh = v_active * chunk["current"] * chunk["power_factor"] * (5.0 / 60.0) / 1000.0
        max_err = float((chunk["kwh"] - calc_kwh).abs().max())
        if max_err > formula_max_err:
            formula_max_err = max_err

        # Track phase presence per Source
        for p_i, col in enumerate(["v_red", "v_blue", "v_yellow"]):
            vc = chunk.loc[chunk[col].notna(), "Source"].value_counts()
            for src, cnt in vc.items():
                phase_counts[src][p_i] += int(cnt)

        # Parse timestamps and extract date
        dt_parsed = pd.to_datetime(chunk["date_time"], format="%Y-%m-%d %H:%M:%S")
        ts_agg = dt_parsed.groupby(chunk["Source"]).agg(["min", "max"])
        for src, row in ts_agg.iterrows():
            if src not in source_min_ts or row["min"] < source_min_ts[src]:
                source_min_ts[src] = row["min"]
            if src not in source_max_ts or row["max"] > source_max_ts[src]:
                source_max_ts[src] = row["max"]

        date_str = chunk["date_time"].str.slice(0, 10)
        is_outage = (v_active <= 0.0).astype(np.int64)
        is_online = (v_active > 0.0).astype(np.int64)
        is_active = (chunk["kwh"] > 0.0).astype(np.int64)

        work = pd.DataFrame(
            {
                "Source": chunk["Source"].values,
                "date_str": date_str.values,
                "n_readings": np.ones(len(chunk), dtype=np.int64),
                "kwh_sum": chunk["kwh"].values,
                "current_sum": chunk["current"].values,
                "current_max": chunk["current"].values,
                "pf_sum": chunk["power_factor"].values,
                "pf_active_sum": np.where(is_active == 1, chunk["power_factor"].values, 0.0),
                "v_sum": v_active.values,
                "v_online_sum": np.where(is_online == 1, v_active.values, 0.0),
                "n_outage": is_outage,
                "n_online": is_online,
                "n_active": is_active,
            }
        )

        grp = work.groupby(["Source", "date_str"], as_index=False, sort=False).agg(
            {
                "n_readings": "sum",
                "kwh_sum": "sum",
                "current_sum": "sum",
                "current_max": "max",
                "pf_sum": "sum",
                "pf_active_sum": "sum",
                "v_sum": "sum",
                "v_online_sum": "sum",
                "n_outage": "sum",
                "n_online": "sum",
                "n_active": "sum",
            }
        )
        chunk_aggs.append(grp)
        print(f"  [electricity] chunk {idx:02d}: {total_rows:,} rows scanned ({time.time() - t0:.1f}s)", flush=True)

    # Combine chunk partial aggregates
    combined = pd.concat(chunk_aggs, ignore_index=True)
    daily = combined.groupby(["Source", "date_str"], as_index=False).agg(
        {
            "n_readings": "sum",
            "kwh_sum": "sum",
            "current_sum": "sum",
            "current_max": "max",
            "pf_sum": "sum",
            "pf_active_sum": "sum",
            "v_sum": "sum",
            "v_online_sum": "sum",
            "n_outage": "sum",
            "n_online": "sum",
            "n_active": "sum",
        }
    )

    daily["date"] = pd.to_datetime(daily["date_str"])
    daily = daily.drop(columns=["date_str"])

    # Extract entity hierarchy: Source -> pole_id (consumer_device_X), data_user_id
    src_ext = daily["Source"].str.extract(r"^consumer_device_(\d+)_data_user_(\d+)$")
    daily["pole_id"] = src_ext[0].astype(np.int16)
    daily["data_user_id"] = src_ext[1].astype(np.int16)

    # Phase lookup (verified 100% single-phase per Source)
    phase_names = ["red", "blue", "yellow"]
    source_phase_map: dict[str, str] = {}
    for src, cnts in phase_counts.items():
        nonzero = [phase_names[i] for i in range(3) if cnts[i] > 0]
        if len(nonzero) != 1:
            raise ValueError(f"Source {src} does not have exactly 1 phase: {cnts}")
        source_phase_map[src] = nonzero[0]

    daily["phase"] = daily["Source"].map(source_phase_map)
    daily["in_sample_submission"] = daily["Source"].isin(ss_sources)

    # Final daily metrics
    daily["daily_kwh"] = daily["kwh_sum"]
    daily["avg_current"] = daily["current_sum"] / daily["n_readings"]
    daily["max_current"] = daily["current_max"]
    daily["avg_power_factor"] = daily["pf_sum"] / daily["n_readings"]
    daily["avg_power_factor_active"] = np.where(
        daily["n_active"] > 0, daily["pf_active_sum"] / daily["n_active"], np.nan
    )
    daily["avg_voltage"] = daily["v_sum"] / daily["n_readings"]
    daily["avg_voltage_online"] = np.where(
        daily["n_online"] > 0, daily["v_online_sum"] / daily["n_online"], np.nan
    )
    daily["outage_share"] = (daily["n_outage"] / daily["n_readings"]).astype(np.float32)
    daily["active_share"] = (daily["n_active"] / daily["n_readings"]).astype(np.float32)
    daily["is_partial_day"] = daily["n_readings"] < 288
    daily["n_readings"] = daily["n_readings"].astype(np.int16)
    daily["n_outage_readings"] = daily["n_outage"].astype(np.int16)
    daily["n_active_readings"] = daily["n_active"].astype(np.int16)

    cols = [
        "date",
        "Source",
        "pole_id",
        "data_user_id",
        "phase",
        "in_sample_submission",
        "daily_kwh",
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
    ]
    daily = daily[cols].sort_values(["pole_id", "data_user_id", "date"]).reset_index(drop=True)

    # Build source metadata & verify partial-day locations
    src_meta_rows = []
    partial_only_at_start_or_end = 0
    partial_mid_span = 0
    for src, grp in daily.groupby("Source"):
        dmin = grp["date"].min()
        dmax = grp["date"].max()
        expected_days = (dmax - dmin).days + 1
        partial_dates = grp.loc[grp["is_partial_day"], "date"].tolist()
        for pd_dt in partial_dates:
            if pd_dt == dmin or pd_dt == dmax:
                partial_only_at_start_or_end += 1
            else:
                partial_mid_span += 1
        src_meta_rows.append(
            {
                "Source": src,
                "pole_id": int(grp["pole_id"].iloc[0]),
                "data_user_id": int(grp["data_user_id"].iloc[0]),
                "phase": source_phase_map[src],
                "in_sample_submission": src in ss_sources,
                "first_observed_ts": source_min_ts[src],
                "last_observed_ts": source_max_ts[src],
                "first_observed_date": dmin,
                "last_observed_date": dmax,
                "observed_days": int(len(grp)),
                "expected_span_days": int(expected_days),
                "missing_days_in_span": int(expected_days - len(grp)),
                "partial_days_count": int(len(partial_dates)),
                "total_kwh_all_time": float(grp["daily_kwh"].sum()),
                "positive_days": int((grp["daily_kwh"] > 0).sum()),
            }
        )
    source_meta = (
        pd.DataFrame(src_meta_rows)
        .sort_values(["pole_id", "data_user_id"])
        .reset_index(drop=True)
    )

    audit_info = {
        "raw_csv_rows": int(total_rows),
        "consumer_device_9_mismatch_vs_dev9": int(cd9_mismatch),
        "consumer_device_x_mismatch_vs_source": int(cdx_mismatch),
        "kwh_formula_max_abs_error": float(formula_max_err),
        "daily_rows": int(len(daily)),
        "unique_sources": int(daily["Source"].nunique()),
        "unique_poles": int(daily["pole_id"].nunique()),
        "sample_submission_sources_found": int(daily.loc[daily["in_sample_submission"], "Source"].nunique()),
        "daily_min_date": str(daily["date"].min().date()),
        "daily_max_date": str(daily["date"].max().date()),
        "total_partial_days": int(daily["is_partial_day"].sum()),
        "partial_days_at_start_or_end": int(partial_only_at_start_or_end),
        "partial_days_mid_span": int(partial_mid_span),
        "missing_days_within_source_spans": int(source_meta["missing_days_in_span"].sum()),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    return daily, source_meta, audit_info


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading SampleSubmission keys...")
    ss, ss_sources = load_sample_submission_keys()

    print("Processing Kalam Climate Data.xlsx...")
    hourly_climate = load_raw_climate()
    daily_climate, climate_meta = build_daily_climate(hourly_climate)
    daily_climate.to_parquet(OUTPUT_DIR / "daily_climate_cleaned.parquet", index=False)
    print("  Saved daily_climate_cleaned.parquet:", daily_climate.shape)

    print("Processing Data.csv (streaming chunks)...")
    daily_elec, source_meta, elec_meta = build_daily_electricity(ss_sources)
    daily_elec.to_parquet(OUTPUT_DIR / "daily_electricity_cleaned.parquet", index=False)
    source_meta.to_parquet(OUTPUT_DIR / "source_metadata.parquet", index=False)
    print("  Saved daily_electricity_cleaned.parquet:", daily_elec.shape)
    print("  Saved source_metadata.parquet:", source_meta.shape)

    # Cross-dataset verification
    ss_dates = set(ss["date"].unique())
    clim_dates = set(daily_climate["date"].unique())
    missing_ss_climate_dates = sorted(str(d.date()) for d in (ss_dates - clim_dates))
    summary = {
        "sample_submission": {
            "rows": int(len(ss)),
            "unique_sources": int(len(ss_sources)),
            "unique_poles": int(ss["device_id"].nunique()),
            "min_date": str(ss["date"].min().date()),
            "max_date": str(ss["date"].max().date()),
            "horizon_days": int(ss["date"].nunique()),
            "missing_climate_dates_for_ss": missing_ss_climate_dates,
        },
        "climate": climate_meta,
        "electricity": elec_meta,
    }
    (OUTPUT_DIR / "preprocessing_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Saved preprocessing_audit_summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
