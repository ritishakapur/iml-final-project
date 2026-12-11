# Phase 1 (free version): download the data from Jolpica

**Why Jolpica:** FastF1's detailed timing data now needs a paid F1TV subscription. FastF1 also has a built-in free source called **Jolpica**, the F1 results database, which needs no login. This code was tested on 2022 Bahrain (1,123 lap rows, 20 drivers, 58 pit stops).

**What you get:** per-lap position and lap time for every driver, pit stops, and official results (final position = your label, grid position, team, status).
**What you don't get:** tyre compound, tyre age and sector times. Write this in the report as a data limitation. Tyre age can be estimated later as "laps since the last pit stop".

**Time needed:** FastF1 allows 200 Jolpica requests an hour, and one race takes about 14 requests. All 68 races take **about 5 hours**, mostly waiting. Leave it running, or split the seasons between your group (step 5).

---

## Step 1: Open a notebook in the project folder
In PowerShell:
```powershell
cd "C:\Users\Administrator\Desktop\ritisha\sem 5\iml final project"
```
```powershell
jupyter notebook
```
In the browser window that opens, click **New → Python 3** and rename the notebook to `01_extract`.

## Step 2: Setup cell (paste and run)
```python
import time
from pathlib import Path
import pandas as pd
import fastf1
from fastf1.ergast import Ergast
from fastf1.exceptions import RateLimitExceededError

Path("cache").mkdir(exist_ok=True)               # saved downloads, so nothing is downloaded twice
Path("data/raw").mkdir(parents=True, exist_ok=True)
fastf1.Cache.configure(cache_dir="cache")
ergast = Ergast(result_type="pandas", auto_cast=True, limit=100)
```
✅ No output and no error means it worked.

## Step 3: Helper functions cell (paste and run)
```python
from fastf1.exceptions import ErgastInvalidRequestError

def fetch(func, **kwargs):
    """Download one table from Jolpica.
    Jolpica sends at most 100 rows per request, so keep asking for the next page until we have everything.
    Wait 1 second between requests so the server isn't overloaded.
    If a speed limit is hit (FastF1's or Jolpica's 'Too Many Requests'), wait 5 minutes and try again."""
    while True:
        try:
            resp = func(**kwargs)
            frames = list(resp.content)
            h = resp._response_headers
            while int(h["offset"]) + int(h["limit"]) < int(h["total"]):
                time.sleep(1)
                resp = resp.get_next_result_page()
                h = resp._response_headers
                frames += list(resp.content)
            time.sleep(1)
            return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        except (RateLimitExceededError, ErgastInvalidRequestError) as err:
            if isinstance(err, ErgastInvalidRequestError) and "Too Many Requests" not in str(err):
                raise                       # a real error, not a speed limit: stop and show it
            print("  download limit reached - waiting 5 minutes (don't stop the cell)")
            time.sleep(300)

def to_seconds(df):
    """Turn time columns like '0 days 00:01:39.07' into plain seconds (99.07)."""
    for col in df.columns:
        if df[col].dtype.kind == "m":
            df[col] = df[col].dt.total_seconds()
    return df
```

## Step 4: Test on one race
```python
laps = to_seconds(fetch(ergast.get_lap_times, season=2022, round=1))
results = fetch(ergast.get_race_results, season=2022, round=1)
pits = fetch(ergast.get_pit_stops, season=2022, round=1)
print(len(laps), "lap rows |", len(results), "drivers |", len(pits), "pit stops")
laps.head()
```
✅ You should see **1123 lap rows | 20 drivers | 58 pit stops**. Look at the tables:
```python
results[["driverCode", "constructorName", "grid", "position", "status", "laps"]]
```
✅ LEC (Leclerc) has `position` 1.

**What the columns mean:**

| Table | Column | Meaning |
|---|---|---|
| laps | `number` | lap number |
| laps | `driverId` | driver, e.g. `leclerc`, `max_verstappen` |
| laps | `position` | position at the end of that lap |
| laps | `time` | lap time in seconds |
| pits | `lap`, `stop`, `duration` | which lap they pitted on, 1st/2nd stop, seconds spent in the pit lane |
| results | `grid` | starting position (0 = started from the pit lane). Known before the race, **OK as input** |
| results | `position` | **final position = the LABEL. Never use it as an input** |
| results | `status`, `laps` | "Finished" / "+1 Lap" / reason for retiring, laps completed |
| results | `constructorName` | team |

## Step 5: Download every race (the long one)
This saves each race as three CSV files in `data/raw/`. If it stops for any reason, **just run the cell again**: it skips races already saved.

**To share the work in your group:** each person sets `YEARS` to one season, e.g. `[2023]`, and sends their CSVs to the others. Each season takes about 1.5–2 hours.
```python
YEARS = [2022, 2023, 2024]

for year in YEARS:
    schedule = ergast.get_race_schedule(year)
    print(f"=== {year}: {len(schedule)} races ===")
    for _, race in schedule.iterrows():
        rnd = int(race["round"])
        name = f"data/raw/{year}_{rnd:02d}"
        if Path(f"{name}_laps.csv").exists():
            continue                                   # already downloaded
        laps = to_seconds(fetch(ergast.get_lap_times, season=year, round=rnd))
        results = to_seconds(fetch(ergast.get_race_results, season=year, round=rnd))
        pits = to_seconds(fetch(ergast.get_pit_stops, season=year, round=rnd))
        laps = laps.rename(columns={"number": "lap", "time": "lap_time"})
        for df in (laps, results, pits):
            df.insert(0, "Year", year)
            df.insert(1, "Round", rnd)
            df.insert(2, "RaceName", race["raceName"])
        laps.to_csv(f"{name}_laps.csv", index=False)
        results.to_csv(f"{name}_results.csv", index=False)
        pits.to_csv(f"{name}_pits.csv", index=False)
        print(year, rnd, race["raceName"], "|", len(laps), "lap rows |", len(pits), "pit stops")
```
✅ One line per race. 2022 and 2023 have 22 races each, 2024 has 24.

## Step 6: Combine everything and count rows
```python
from glob import glob
laps = pd.concat(pd.read_csv(f) for f in sorted(glob("data/raw/*_laps.csv")))
results = pd.concat(pd.read_csv(f) for f in sorted(glob("data/raw/*_results.csv")))
pits = pd.concat(pd.read_csv(f) for f in sorted(glob("data/raw/*_pits.csv")))

laps.to_csv("data/laps_all.csv", index=False)
results.to_csv("data/results_all.csv", index=False)
pits.to_csv("data/pits_all.csv", index=False)

print(results.groupby("Year")["Round"].nunique())   # expect 22, 22, 24
print(laps.groupby("Year").size())                  # lap rows per year
print("TOTAL lap rows:", len(laps))
```
✅ 68 races and roughly 70,000–75,000 lap rows. **Write these numbers down: they're your "extracted row counts" for the report.**

## Step 7: Races that ended early (note this for the report)
Jolpica doesn't store the *planned* number of laps, so the winner's laps stand in for it. These 2022 races were cut short, so they need their planned distance written in by hand (from the earlier FastF1 download):

| Race | Planned laps | Laps run | Why |
|---|---|---|---|
| 2022 Round 7, Monaco | 77 | 64 | time limit after rain |
| 2022 Round 17, Singapore | 61 | 59 | time limit |
| 2022 Round 18, Japan | 53 | 28–29 | rain |

```python
scheduled = results[results["position"] == 1][["Year", "Round", "RaceName", "laps"]].rename(columns={"laps": "ScheduledLaps"})
fix = {(2022, 7): 77, (2022, 17): 61, (2022, 18): 53}
for (y, r), n in fix.items():
    scheduled.loc[(scheduled.Year == y) & (scheduled.Round == r), "ScheduledLaps"] = n
scheduled.to_csv("data/races.csv", index=False)
scheduled
```
Check 2023 and 2024 for any race whose `ScheduledLaps` looks short for that circuit.

---

**Next:** Phase 2 (cleaning). Some steps in PLAN.md change for Jolpica data: no sector times, track status or tyre columns, and the race clock comes from adding up lap times. Ask Claude to update Phase 2 once this download finishes.
