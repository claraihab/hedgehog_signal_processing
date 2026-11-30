'''
running a survival analysis 
'''

import pandas as pd
import numpy as np

events = pd.read_csv("arousal_intervals.csv", sep="\t", parse_dates=["Start", "End"])
events = events.sort_values("Start").reset_index(drop=True)

recording_start = pd.Timestamp("2026-01-28 16:49:22")  # your actual sensor start
recording_end   = pd.Timestamp("2026-03-25 16:00:00")  # your actual sensor end

bouts = []
prev_end = recording_start
for i, row in events.iterrows():
    bouts.append({
        "id": "H1",
        "bout_id": i,
        "tstart": prev_end,
        "tstop": row["Start"],
        "event": 1,
        "peak_co2": row["Peak CO2 (ppm)"]
    })
    prev_end = row["End"]

# final bout: from last arousal end to end of recording, censored
bouts.append({
    "id": "H1", "bout_id": len(events),
    "tstart": prev_end, "tstop": recording_end,
    "event": 0, "peak_co2": np.nan
})

bouts = pd.DataFrame(bouts)
bouts["time_hr"] = (bouts["tstop"] - bouts["tstart"]).dt.total_seconds() / 3600
bouts["short_bout_flag"] = bouts["time_hr"] < 0.5  # flag excursions to review


raw = pd.read_csv("D:/igel/SD-Card - ohne/H-BOX.csv")
raw["datetime"] = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d.%m.%Y %H:%M:%S")
raw = raw.sort_values("datetime").set_index("datetime")

raw["temp_smooth"] = raw["Temp"].rolling(3, center=True, min_periods=1).median()

# expected diurnal rate at each time-of-day (minute-of-day resolution)
raw["minute_of_day"] = raw.index.hour * 60 + raw.index.minute
typical_rate = raw.groupby("minute_of_day")["temp_smooth"].apply(
    lambda x: x.diff().mean()
)
raw["expected_rate"] = raw["minute_of_day"].map(typical_rate)
raw["actual_rate"] = raw["temp_smooth"].diff()
raw["temp_rate_anomaly"] = raw["actual_rate"] - raw["expected_rate"]  # your key covariate

temp_series = raw[["temp_smooth", "temp_rate_anomaly"]].reset_index()


def expand_bout(bout, temp_series):
    seg = temp_series[(temp_series["datetime"] >= bout["tstart"]) &
                       (temp_series["datetime"] <  bout["tstop"])].copy()
    if seg.empty:
        return pd.DataFrame([{
            "id": bout["id"], "bout_id": bout["bout_id"],
            "tstart": bout["tstart"], "tstop": bout["tstop"],
            "event": bout["event"],
            "temp": np.nan, "temp_rate_anomaly": np.nan
        }])
    times = [bout["tstart"]] + seg["datetime"].tolist() + [bout["tstop"]]
    rows = []
    for j in range(len(times) - 1):
        t0, t1 = times[j], times[j+1]
        row_vals = seg.iloc[j-1] if j > 0 else seg.iloc[0]
        rows.append({
            "id": bout["id"], "bout_id": bout["bout_id"],
            "tstart": t0, "tstop": t1,
            "event": bout["event"] if j == len(times) - 2 else 0,
            "temp": row_vals["temp_smooth"],
            "temp_rate_anomaly": row_vals["temp_rate_anomaly"]
        })
    return pd.DataFrame(rows)

bouts_tv = pd.concat([expand_bout(b, temp_series) for _, b in bouts.iterrows()],
                      ignore_index=True)
bouts_tv["dur_hr"] = (bouts_tv["tstop"] - bouts_tv["tstart"]).dt.total_seconds() / 3600
bouts_tv = bouts_tv[bouts_tv["dur_hr"] > 0]  # drop zero-length rows

from lifelines import CoxTimeVaryingFitter

ctv = CoxTimeVaryingFitter()
bouts_tv["tstart_num"] = (bouts_tv["tstart"] - recording_start).dt.total_seconds() / 3600
bouts_tv["tstop_num"]  = (bouts_tv["tstop"]  - recording_start).dt.total_seconds() / 3600

ctv.fit(bouts_tv.dropna(subset=["temp", "temp_rate_anomaly"]),
        id_col="bout_id", start_col="tstart_num", stop_col="tstop_num",
        event_col="event")
ctv.print_summary()


