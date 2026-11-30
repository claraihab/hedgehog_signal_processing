import sys
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

sys.path.append(r"C:\Users\Clara Guindy\Documents\GitHub\hedgehog_signal_processing")

# Date range definition
start_date = "2026-02-20"
end_date = "2026-03-27 10:00:00"

# INDOOR DATASET (H-BOX)
env = pd.read_csv(r"D:/igel/SD-Card - ohne/H-BOX.csv") 

# Combine Date + Time into datetime
env['datetime'] = pd.to_datetime(env['Date'] + ' ' + env['Time'], format="%d.%m.%Y %H:%M:%S")

# Filter DataFrame immediately starting Feb 20
mask = (env["datetime"] >= start_date) & (env["datetime"] <= end_date)
env = env.loc[mask].reset_index(drop=True)

# Summary table starting from Feb 20
stats = env[["Temp", "CO2", "Hum"]].agg(["mean", "std", "min", "max", "count"])
print("--- Indoor Summary Table (Starting Feb 20) ---")
print(stats.round(2))

# Spearman correlation
spearman_corr = env[['Temp', 'CO2', 'Hum']].corr(method='spearman')
print("\n--- Indoor Spearman Correlation ---")
print(spearman_corr.round(2))

# Detect CO2 peaks on filtered data
peaks, _ = find_peaks(env['CO2'], height=2000, distance=100) 

## 
import pandas as pd
from scipy.signal import find_peaks

# Ensure datetime column is properly parsed
env['datetime'] = pd.to_datetime(env['datetime'])

# Find peak indices
peaks, _ = find_peaks(env['CO2'], height=2000, distance=100)
arousal_times = env['datetime'].iloc[peaks] 

# Plotting
special_days = ["2026-02-20", "2026-02-27", "2026-03-01", "2026-03-10", "2026-03-12"]
line_color = "darkorange"

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

axes[0].plot(env['datetime'], env['CO2'], color='black')
axes[0].set_ylabel('CO2 level [ppm]')

axes[1].plot(env['datetime'], env['Temp'], color='red')
axes[1].set_ylabel('Temperature [°C]')

axes[2].plot(env['datetime'], env['Hum'], color='blue')
axes[2].set_ylabel('Relative Humidity [%]')
axes[2].set_xlabel('Date')

# Vertical lines for peaks
for peak_time in arousal_times:
    for ax in axes:
        ax.axvline(x=peak_time, color="gray", linestyle="-", linewidth=2.5, alpha=0.3)

# Vertical lines for special intervention days
for day_str in special_days:
    day_dt = pd.to_datetime(day_str)
    for ax in axes:
        ax.axvline(x=day_dt, color=line_color, linestyle="--", linewidth=2.0, alpha=0.85)

fig.tight_layout(pad=3)
plt.show()

# OUTDOOR DATASET

outside_env = pd.read_csv(r"D:/igel/Igel-Außentemp.csv") 

# Combine Date + Time into datetime
outside_env['datetime'] = pd.to_datetime(outside_env['Datum'] + ' ' + outside_env['Zeit'], format="%d.%m.%Y %H:%M:%S")

# Filter DataFrame immediately starting Feb 20
mask_out = (outside_env["datetime"] >= start_date) & (outside_env["datetime"] <= end_date)
outside_env = outside_env.loc[mask_out].reset_index(drop=True)

# Summary table starting from Feb 20
outside_stats = outside_env[["Temperatur[°C]", "rel.Feuchte[%]", "Barom.Druck[hPa]", "Beleuch.Stärke[lx]"]].agg(
    ["mean", "std", "min", "max", "count"]
)
print("\n--- Outdoor Summary Table (Starting Feb 20) ---")
print(outside_stats.round(2))

# Spearman correlation
spearman_corr_out = outside_env[["Temperatur[°C]", "rel.Feuchte[%]", "Barom.Druck[hPa]", "Beleuch.Stärke[lx]"]].corr(method='spearman')
print("\n--- Outdoor Spearman Correlation ---")
print(spearman_corr_out.round(2))

# Plotting
fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)

axes[0].plot(outside_env['datetime'], outside_env['Barom.Druck[hPa]'], color='black')
axes[0].set_ylabel('Air Pressure [hPa]')

axes[1].plot(outside_env['datetime'], outside_env['Temperatur[°C]'], color='red')
axes[1].set_ylabel('Temperature [°C]')

axes[2].plot(outside_env['datetime'], outside_env['rel.Feuchte[%]'], color='blue')
axes[2].set_ylabel('Relative Humidity [%]')

axes[3].plot(outside_env['datetime'], outside_env['Beleuch.Stärke[lx]'], color='orange')
axes[3].set_ylabel('Light Intensity [lx]')
axes[3].set_xlabel('Date')

fig.tight_layout(pad=3)
plt.show()

import pandas as pd

env['datetime'] = pd.to_datetime(env['datetime'])
baseline_threshold = 1500

# Create a boolean mask where CO2 exceeds threshold
above_thresh = env['CO2'] > baseline_threshold

# Assign a unique ID to each continuous block above threshold
bout_ids = (above_thresh != above_thresh.shift()).cumsum()
env_above = env[above_thresh].copy()
env_above['bout_id'] = bout_ids

# Aggregate each continuous block
arousals = env_above.groupby('bout_id').apply(lambda g: pd.Series({
    'peak_time': g.loc[g['CO2'].idxmax(), 'datetime'],
    'start_time': g['datetime'].min(),
    'end_time': g['datetime'].max(),
    'co2_peak_ppm': g['CO2'].max()
})).reset_index(drop=True)

# Filter out bouts that never reached your minimum peak criteria (e.g., 2000 ppm)
arousals = arousals[arousals['co2_peak_ppm'] >= 2000].reset_index(drop=True)

# Calculate duration
arousals['duration'] = arousals['end_time'] - arousals['start_time']
arousals['duration_minutes'] = arousals['duration'].dt.total_seconds() / 60

print(arousals)