# EDA Findings and Decisions



| # | Finding | Evidence | Decision |
|---|---|---|---|
| 1 | **72.9% of source-days are zero** (136,409 source-days). 98.8% of those zeros are outages (no voltage); only 0.9% of source-days are a live line with no consumption. About 69% of all zeros come from the full shutdown. Excluding the shutdown the zero share is 45.7%, and 26.3% after the restart ramp. | Sec. 1 | Model it in two stages: P(energised) first, then kWh given energised. Report metrics with and without the shutdown so the zeros do not hide model quality. |
| 2 | **Outages are pole-wide.** Outside the shutdown, 90.5% of outage source-days sit in device-days where every user on the device is out (97.1% including the shutdown). | Sec. 2 | Predict outage at device level and share it across that device's users, rather than per source. |
| 3 | **Jan-Jun 2024 is a full shutdown**: system kWh is exactly 0 from 1 Jan to 2 Jul 2024 (output already collapses from 24 Dec 2023) and restarts on 3 Jul 2024. It is half of all source-days. | Sec. 2, 3 | Exclude the shutdown from training and validation (or flag it), otherwise the model learns that winter means zero. Treat the restart as a regime change. |
| 4 | **Heavy right tail.** Median non-zero day is 0.10 kWh, but the 99th percentile is 33 kWh and the top 1% of source-days carry 51% of all kWh. | Sec. 4 | Use a loss or transform that copes with skew (log1p, Tweedie, or quantile) and evaluate on the original kWh scale. |
| 5 | **A few devices carry most of the error.** Devices 18, 32, 13 and 2 account for 73% of the squared error of a naive baseline while holding 29% of the kWh (device 18 alone: 28%). | Sec. 4 | Give these devices dedicated features or a per-device model; report error per device, not only overall. |
| 6 | **Devices and phases differ strongly.** The highest device averages 13x the median device. Mean kWh per source-day is 0.58 pre-shutdown, 1.01 in the restart ramp and 2.39 after the ramp. | Sec. 5 | Include device identity and device-level history (level, recent mean) as features. Use post-restart data as the main training signal. |
| 7 | **Energised share falls with snow cover and freezing hours** (Spearman -0.37 and -0.36; -0.57 and -0.59 once restart-ramp days are removed). | Sec. 6 | Use snow cover and freezing hours as features, including lags. |
| 8 | **The temperature relationship changes by season and is confounded by the restart ramp.** Autumn: +0.51. Summer: -0.09 with the ramp, -0.47 without it. During the ramp temperature rose only 13.4 to 14.9 C while the energised share rose from 10% to 71%. Winter has only 23 usable days. | Sec. 7 | Add a restart-ramp flag or days-since-restart feature before using temperature, and do not rely on a single global temperature coefficient. |
| 9 | **The test window is colder and snowier than the data just before it.** 17 of 31 freezing days against 2 of 31; mean temperature 4.3 C against 10.5 C; mean freezing hours 5.7 against 0.1 per day; mean snow cover 14.9% against about 0%. | Sec. 8 | Expect distribution shift. Do not use the last 31 days alone as the validation analogue; check Oct-Dec 2023 behaviour and weight the climate features. |
| 10 | **No day-of-week effect** (Kruskal-Wallis p = 0.96; highest vs lowest weekday 1.3x, within sampling noise). | Sec. 9 | Do not spend features on day of week. |

**Assumptions and caveats**
- *Phase* is defined here as the operating phase in time (pre-shutdown, wind-down, shutdown, restart ramp, post-restart). The data has no electrical-phase column.
- *Energised* uses `kwh > 0` or `v_red_mean >= 5 V`. The voltage column is the red phase only, which is why `kwh > 0` is also checked.
- The restart ramp is set to 3 to 28 Jul 2024, where the energised share climbs and then levels off.
- The "error" in finding 5 is from a naive baseline (previous 31-day mean per source). Rerun section 4 with your model residuals once you have them.
