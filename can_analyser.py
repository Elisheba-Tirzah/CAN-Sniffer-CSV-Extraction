import pandas as pd
import numpy as np

FILE = "canlog.csv"

print("\nLoading CAN log...")
df = pd.read_csv(FILE)

df = df.rename(columns={
    "HW_Timestamp_us": "time",
    "CAN_ID": "id"
})

df["time"] = pd.to_numeric(df["time"], errors="coerce")
df["id"] = df["id"].astype(str).str.lower()

df = df.sort_values("time").reset_index(drop=True)

SYNC = "0x080"

sync_times = df.loc[df.id == SYNC, "time"].to_numpy()
rpdo_anchor = df.loc[df.id == "0x201", "time"].to_numpy()

print("SYNC frames:", len(sync_times))
print("RPDO cycles:", len(rpdo_anchor))

sync_period = np.diff(sync_times)
freq = 1e6 / np.median(sync_period)

print("\nControl Frequency:", round(freq,2), "Hz")


def first_time(window, canid):
    rows = window[window.id == canid]
    return rows.time.iloc[0] if len(rows) else np.nan


records = []

for i in range(len(rpdo_anchor) - 1):

    start = rpdo_anchor[i]
    end   = rpdo_anchor[i+1]

    cycle = df[(df.time >= start) & (df.time < end)]

    r201 = first_time(cycle,"0x201")
    r202 = first_time(cycle,"0x202")
    r205 = first_time(cycle,"0x205")
    r206 = first_time(cycle,"0x206")

    sync_candidates = sync_times[sync_times > start]
    sync = sync_candidates[0] if len(sync_candidates) else np.nan

    if len(sync_candidates) > 1:
        next_sync = sync_candidates[1]
        sync_to_sync = next_sync - sync
    else:
        next_sync = np.nan
        sync_to_sync = np.nan

    tpdo_window = cycle[cycle.time >= sync] if pd.notna(sync) else pd.DataFrame()

    t181 = first_time(tpdo_window,"0x181")
    t182 = first_time(tpdo_window,"0x182")
    t185 = first_time(tpdo_window,"0x185")
    t186 = first_time(tpdo_window,"0x186")

    def pack(metric, t1, t2):
        if pd.notna(t1) and pd.notna(t2):
            return {
                "metric": metric,
                "delta_us": t2 - t1,
                "t_start": t1,
                "t_end": t2
            }
        return None

    candidates = [
        pack("SYNC → SYNC period", sync, next_sync),
        pack("RPDO → SYNC latency", r201, sync),
        pack("Travel RPDO 201→205", r201, r205),
        pack("Steering RPDO 202→206", r202, r206),
        pack("Travel TPDO after SYNC", sync, t185),
        pack("Steering TPDO after SYNC", sync, t186),
    ]

    for c in candidates:
        if c:
            records.append(c)

trace = pd.DataFrame(records)

summary = trace.groupby("metric")["delta_us"].agg(
    Average="mean",
    StdDev="std",
    Worst="max",
    Best="min"
)

print("\n=========== CONTROL LOOP METRICS ===========\n")
print(summary.round(1))

print("\n=========== WORST TIMESTAMP TRACE ===========\n")

worst_rows = []

for metric in summary.index:

    worst_val = summary.loc[metric,"Worst"]

    row = trace[
        (trace.metric==metric) &
        (trace.delta_us==worst_val)
    ].iloc[0]

    print(metric)
    print("Start:", round(row.t_start,1),"us")
    print("End  :", round(row.t_end,1),"us")
    print("Delta:", round(row.delta_us,1),"us\n")

    frames = df[
        (df.time>=row.t_start-200) &
        (df.time<=row.t_end+200)
    ].copy()

    frames["metric"] = metric
    frames["delta_us"] = row.delta_us

    worst_rows.append(frames)


worst_df = pd.concat(worst_rows)
worst_df.to_excel("worst_case_timestamps.xlsx",index=False)

summary.to_excel("cycle_summary_FINAL.xlsx")

print("Saved -> worst_case_timestamps.xlsx")
