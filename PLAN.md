# F1 Race Outcome Prediction: a step-by-step plan you can follow

**The project in one sentence:** while a race is still going (10%, 25%, 50% or 75% done), use the laps so far to predict every driver's **final position**, and show whether a sequence model (RNN, LSTM, Transformer) does better than simply saying "everyone finishes where they are now".

**How to use this file:** work top to bottom. Each step says **what** to do, **why**, the **code** to type, and a **✅ check** that tells you it worked. Don't move on until the check passes. Use one Jupyter notebook per phase (`01_extract.ipynb`, `02_clean.ipynb`, and so on).

```
Phase 0 Setup → 1 Extract → 2 Clean → 3 Cutoffs + features → 4 Baselines + evaluation → 5 Models → 6 Experiments → 7 Report
```
Each phase needs the one before it. **Phase 4 comes before the models on purpose**: if the evaluation code is wrong, every model result is wrong.

---

## Phase 0: Setup (about 15 minutes)

**0.1** Open PowerShell in the project folder. The packages are installed in your main Python (`python` in any terminal), so you don't need a separate environment.

**0.2** Install the tools for every phase:
```powershell
pip install fastf1 pandas pyarrow jupyter matplotlib scipy scikit-learn torch
```

**0.3** Start Jupyter and create `01_extract.ipynb`:
```powershell
jupyter notebook
```
✅ **Check:** `import fastf1, torch` runs in a cell without errors.

---

## Phase 1: Extract the data (about 1–2 hours, mostly waiting)

> ⚠ **Switched to the free Jolpica source** (FastF1 timing data now needs paid F1TV). **Follow [PHASE1_JOLPICA.md](PHASE1_JOLPICA.md) instead of the steps below.** The steps below only work with an F1TV subscription.

**Background:** FastF1 doesn't hand you a CSV. You ask it for one **session** (one race) at a time, it downloads the official timing data, and gives you two tables:
- `session.laps`: **one row per driver per lap**. These are your model **inputs**.
- `session.results`: **one row per driver**, with the final position. These are your **labels**.

**1.1 Turn on the cache.** It saves every download in the `cache/` folder so nothing is downloaded twice. The folder must exist first, so the code creates it.
```python
import fastf1
import pandas as pd
from pathlib import Path

Path("cache").mkdir(exist_ok=True)
Path("data/my_raw").mkdir(parents=True, exist_ok=True)
fastf1.Cache.configure(cache_dir="cache")
```

**1.2 Load one race and look at it.** Use 2022 round 1 (Bahrain). **Do the F1 login in step 1.4 first**, because every download needs it now.
```python
s = fastf1.get_session(2022, 1, "R")          # year, round, "R" = race (not sprint/qualifying)
s.load(laps=True, telemetry=False, weather=False, messages=True)   # telemetry = slow car sensor data, not needed

laps = s.laps
results = s.results
print(len(laps), "lap rows")
laps[["Driver", "LapNumber", "Time", "LapTime", "Position", "Compound", "TyreLife", "PitInTime", "PitOutTime", "TrackStatus"]].head(10)
```
```python
results[["Abbreviation", "TeamName", "GridPosition", "Position", "ClassifiedPosition", "Status"]]
```
✅ **Check:** about 1,125 lap rows, and Leclerc (LEC) has Position 1.

**The columns you'll use:**

| Column | Meaning |
|---|---|
| `Driver` | 3-letter code (LEC, VER…); matches `Abbreviation` in results |
| `LapNumber` | 1, 2, 3, … |
| `Time` | **the session clock when this lap ended**. Used for the cutoffs |
| `LapStartTime` | the session clock when this lap started |
| `LapTime` | how long the lap took (sometimes missing) |
| `Sector1Time`, `Sector2Time`, `Sector3Time` | each lap is split into 3 timed parts |
| `Position` | running position at the end of this lap |
| `Compound` | tyre type: SOFT / MEDIUM / HARD / INTERMEDIATE / WET |
| `TyreLife` | how many laps this set of tyres has done |
| `Stint` | 1 for the first set of tyres, 2 after the first pit stop, … |
| `PitInTime` / `PitOutTime` | filled in only on laps where the car entered or left the pits |
| `TrackStatus` | codes for what happened during the lap: 1 green, 2 yellow flag, 4 safety car, 5 red flag, 6/7 virtual safety car. `"124"` means all three happened |
| `IsAccurate` | FastF1's own check of whether the timing for the lap is reliable |
| `GridPosition` (results) | starting position. Known before the race, so it can be an input |
| `Position` (results) | **final position. This is the label, and it must never be used as an input** |

**1.3 Convert times to seconds.** Time columns come as `0 days 00:01:35.6`; models need plain numbers.
```python
def to_seconds(df):
    df = pd.DataFrame(df).reset_index(drop=True)
    for col in df.columns:
        if df[col].dtype.kind == "m":          # "m" = timedelta column
            df[col] = df[col].dt.total_seconds()
    return df
```

**1.4 Log in to F1, once (needed for 2023 and 2024).** Since late 2026, F1's timing server refuses downloads without an F1 account (error 401). Run this in **PowerShell** (not the notebook) and type **your own** F1 account email and password:
```powershell
python -m fastf1 auth f1tv --authenticate
```
This needs an **F1TV Access (or higher) subscription**; a free F1 account doesn't work (FastF1's docs say so). Check that it worked with `python -m fastf1 auth f1tv --status`. The login lasts about 4 days. If nobody in your group has F1TV, ask your professor (question 1 at the bottom of this file).

**1.5 Write a function that loads one race.**
```python
def load_race(year, rnd):
    s = fastf1.get_session(year, rnd, "R")
    s.load(laps=True, telemetry=False, weather=False, messages=True)
    laps = to_seconds(s.laps)
    results = to_seconds(s.results)
    for df in (laps, results):
        df.insert(0, "Year", year)
        df.insert(1, "Round", rnd)
    info = {
        "Year": year, "Round": rnd, "EventName": s.event["EventName"],
        "ScheduledLaps": s.total_laps,                          # planned race length, needed for cutoffs
        "StartTime": s.session_start_time.total_seconds(),      # session clock when the race started
    }
    return laps, results, info
```

**1.6 Loop over all three seasons and save each race.** It skips races that are already saved, so if it crashes you just run the cell again.
```python
for year in [2022, 2023, 2024]:
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    for rnd in schedule["RoundNumber"]:
        rnd = int(rnd)
        name = f"data/my_raw/{year}_{rnd:02d}"
        if Path(f"{name}_laps.csv").exists():
            continue
        laps, results, info = load_race(year, rnd)
        laps.to_csv(f"{name}_laps.csv", index=False)
        results.to_csv(f"{name}_results.csv", index=False)
        pd.DataFrame([info]).to_csv(f"{name}_info.csv", index=False)
        print(year, rnd, info["EventName"], len(laps), "rows")
```
- **`RateLimitExceededError`:** FastF1 allows about 500 downloads an hour. Wait 30–60 minutes, then run the cell again.
- **`DataNotLoadedError`:** the download failed, usually because of the login. Repeat 1.4.

**1.7 Combine everything into three files.**
```python
from glob import glob
laps_all = pd.concat(pd.read_csv(f, dtype={"TrackStatus": str}) for f in sorted(glob("data/my_raw/*_laps.csv")))
results_all = pd.concat(pd.read_csv(f) for f in sorted(glob("data/my_raw/*_results.csv")))
races = pd.concat(pd.read_csv(f) for f in sorted(glob("data/my_raw/*_info.csv")))

laps_all.to_csv("data/laps_all.csv", index=False)
results_all.to_csv("data/results_all.csv", index=False)
races.to_csv("data/races.csv", index=False)

print(races.groupby("Year").size())          # expect 22, 22, 24
print(laps_all.groupby("Year").size())       # rows per year
print("TOTAL rows:", len(laps_all))
```
✅ **Check:** 68 races (22 + 22 + 24) and roughly 75,000 rows. 2022 alone should be 23,577 rows. **Write these numbers down: the report needs the exact extracted row counts.**

📝 **Note for the report:** races that finished short of the planned distance:
```python
races[races.ScheduledLaps > laps_all.groupby(["Year", "Round"]).LapNumber.max().values]
```
(2022 Japan ran 29 of 53 laps, and Monaco 64 of 77.)

---

## Phase 2: Clean (`02_clean.ipynb`, about 2–3 hours)

**The golden rule:** clean, but **never use information from later in the race** to fix an earlier lap. Filling a gap from the driver's *previous* lap is fine. Filling it with the race's average lap time is **not**, because that average includes laps that haven't happened yet.

Keep a table of row counts after every step; the report asks for it.

**2.1 Load and start the count log.**
```python
import pandas as pd, numpy as np
laps = pd.read_csv("data/laps_all.csv", dtype={"TrackStatus": str})
results = pd.read_csv("data/results_all.csv")
races = pd.read_csv("data/races.csv")
counts = [("extracted", len(laps))]
```

**2.2 Remove duplicates and FastF1's placeholder laps.** FastF1 invents a placeholder lap for drivers who crash on lap 1 (`FastF1Generated == True`).
```python
laps = laps.drop_duplicates(["Year", "Round", "Driver", "LapNumber"])
counts.append(("after duplicates", len(laps)))
laps = laps[laps["FastF1Generated"] != True]
counts.append(("after removing generated laps", len(laps)))
```

**2.3 Sort, so each driver's laps are in order.** Every later step depends on this.
```python
laps = laps.sort_values(["Year", "Round", "Driver", "LapNumber"]).reset_index(drop=True)
by_driver = laps.groupby(["Year", "Round", "Driver"])
```

**2.4 Fill in missing lap times.** Lap time = end time − start time, which is exact. Keep a flag so the model knows the value was filled in.
```python
print("missing LapTime before:", laps["LapTime"].isna().sum())
miss = laps["LapTime"].isna()
laps["LapTime_filled"] = miss
laps.loc[miss, "LapTime"] = laps.loc[miss, "Time"] - laps.loc[miss, "LapStartTime"]
print("missing LapTime after:", laps["LapTime"].isna().sum())
```

**2.5 Missing sector times and tyre age: copy the driver's previous lap** (forward-fill, which only looks backwards in time).
```python
for col in ["Sector1Time", "Sector2Time", "Sector3Time", "TyreLife"]:
    laps[col + "_missing"] = laps[col].isna()
    laps[col] = by_driver[col].ffill()
```

**2.6 Turn `TrackStatus` codes into yes/no columns.**
```python
ts = laps["TrackStatus"].fillna("1")
laps["is_yellow"] = ts.str.contains("2")
laps["is_sc"]     = ts.str.contains("4")      # safety car
laps["is_red"]    = ts.str.contains("5")
laps["is_vsc"]    = ts.str.contains("6|7")    # virtual safety car
```

**2.7 Pit-stop flags.**
```python
laps["pit_in"]  = laps["PitInTime"].notna()
laps["pit_out"] = laps["PitOutTime"].notna()
```

**2.8 Tyres.** One category for unknown tyres, then one 0/1 column per tyre type ("one-hot").
```python
laps["Compound"] = laps["Compound"].fillna("UNKNOWN").replace({"TEST_UNKNOWN": "UNKNOWN"})
laps = pd.get_dummies(laps, columns=["Compound"], prefix="tyre")
```

**2.9 Missing positions.** Forward-fill from the driver's previous lap, then drop any rows still missing.
```python
laps["Position"] = by_driver["Position"].ffill()
laps = laps.dropna(subset=["Position", "LapTime"])
counts.append(("after dropping rows with no position/lap time", len(laps)))
```

**2.10 Leave unreliable laps in, with a flag.** Laps with `IsAccurate == False` still happened, and deleting them would leave holes in a driver's sequence. Keep them; `IsAccurate` can be a feature.

**2.11 Labels: who has no usable label?** Drivers who never started have no laps, so there's nothing to predict from. List them for the report.
```python
has_laps = results.merge(laps[["Year", "Round", "Driver"]].drop_duplicates(),
                         left_on=["Year", "Round", "Abbreviation"], right_on=["Year", "Round", "Driver"], how="left", indicator=True)
no_laps = has_laps[has_laps["_merge"] == "left_only"]
no_laps[["Year", "Round", "Abbreviation", "Status", "Position"]]
```

**2.12 Save.**
```python
laps.to_csv("data/laps_clean.csv", index=False)
pd.DataFrame(counts, columns=["step", "rows"])
```
✅ **Check:** the counts table shrinks only a little, and `laps.isna().sum()` shows no gaps in the columns you plan to use.

---

## Phase 3: Cutoffs, features and tensors (`03_features.ipynb`, about 3–4 hours)

**3.1 What a cutoff is.** "25% of the race" means: the moment the **leader** finishes lap `ceil(0.25 × ScheduledLaps)`. At that moment, freeze everything and keep only laps that ended before it. Backmarkers will have done fewer laps, and that's realistic.
```python
import math
def cut_race(race_laps, scheduled_laps, p):
    k = math.ceil(p * scheduled_laps)
    lap_k = race_laps[race_laps["LapNumber"] == k]
    if lap_k.empty:
        return None                      # the race ended before this stage (e.g. Japan at 75%)
    t_cut = lap_k["Time"].min()          # when the leader finished lap k
    return race_laps[race_laps["Time"] <= t_cut]
```
✅ **Check:** on 2022 Bahrain (`ScheduledLaps` = 57) at p = 0.5, LEC (the leader) has 29 laps, most cars have 28, and HUL and NOR have 27. On 2022 Japan at p = 0.75 it returns `None`.

**3.2 Add features that describe the battle between cars.** A driver's lap time alone doesn't say whether they're winning. All of these only look at cars that crossed the line **earlier**, so they can't leak the future.
```python
laps = laps.sort_values(["Year", "Round", "LapNumber", "Time"])
same_lap = laps.groupby(["Year", "Round", "LapNumber"])["Time"]
laps["gap_to_leader"] = laps["Time"] - same_lap.transform("min")   # seconds behind the leader
laps["gap_ahead"] = same_lap.diff().fillna(0)                       # seconds behind the car in front
```
Add the starting position (known before the race starts) and how far through the race each lap is:
```python
grid = results[["Year", "Round", "Abbreviation", "GridPosition"]].rename(columns={"Abbreviation": "Driver"})
grid["GridPosition"] = grid["GridPosition"].replace(0, 20)          # 0 = pit-lane start
laps = laps.merge(grid, on=["Year", "Round", "Driver"], how="left")
laps = laps.merge(races[["Year", "Round", "ScheduledLaps"]], on=["Year", "Round"])
laps["race_fraction"] = laps["LapNumber"] / laps["ScheduledLaps"]
```

**3.3 Choose the feature list.** Keep the tyre/pit features in their own list, because RQ3 removes them.
```python
TYRE_PIT = ["TyreLife", "Stint", "pit_in", "pit_out"] + [c for c in laps.columns if c.startswith("tyre_")]
BASE = ["Position", "GridPosition", "race_fraction", "LapTime", "Sector1Time", "Sector2Time", "Sector3Time",
        "gap_to_leader", "gap_ahead", "is_sc", "is_vsc", "is_yellow", "is_red", "LapTime_filled"]
FEATURES = BASE + TYRE_PIT
```

**3.4 Scale the features using 2022 only.** The mean and standard deviation come from the training year alone, then get applied to every year. If 2023 or 2024 numbers went into the mean, test information would leak into training.
```python
laps[FEATURES] = laps[FEATURES].astype(float)
laps["Position_raw"] = laps["Position"]                   # unscaled copy, for the baseline
train = laps[laps.Year == 2022]
mu, sd = train[FEATURES].mean(), train[FEATURES].std().replace(0, 1)
laps[FEATURES] = (laps[FEATURES] - mu) / sd
```

**3.5 Turn tables into tensors.** One sequence per driver per race per stage. Sequences have different lengths, so pad the short ones with zeros and remember the real length.
```python
import torch
from torch.nn.utils.rnn import pad_sequence

labels = results.set_index(["Year", "Round", "Abbreviation"])
info = races.set_index(["Year", "Round"])

def build(years, p, features=FEATURES, last_k=None):
    X, y, race_id, cur_pos, n_laps = [], [], [], [], []
    for (year, rnd), race in laps[laps.Year.isin(years)].groupby(["Year", "Round"]):
        part = cut_race(race, info.loc[(year, rnd), "ScheduledLaps"], p)
        if part is None:
            continue
        for drv, d in part.groupby("Driver"):
            d = d.sort_values("LapNumber")
            if last_k:                                       # RQ3: only the last k laps
                d = d.tail(last_k)
            X.append(torch.tensor(d[features].values, dtype=torch.float32))
            y.append(labels.loc[(year, rnd, drv), "Position"])
            race_id.append(year * 100 + rnd)
            cur_pos.append(d["Position_raw"].iloc[-1])
            n_laps.append(d["LapNumber"].iloc[-1])
    lengths = torch.tensor([len(x) for x in X])
    return dict(X=pad_sequence(X, batch_first=True), lengths=lengths,
                y=torch.tensor(y, dtype=torch.float32), race_id=np.array(race_id),
                cur_pos=np.array(cur_pos), n_laps=np.array(n_laps))

data = {(split, p): build(years, p)
        for split, years in [("train", [2022]), ("val", [2023]), ("test", [2024])]
        for p in [0.10, 0.25, 0.50, 0.75]}
```
✅ **Check:** `data[("train", 0.5)]["X"].shape` prints `(N, T, F)`:
- N = number of driver sequences (about 22 races × 20 drivers ≈ 440)
- T = the longest sequence
- F = number of features

**Be ready to explain this shape in the viva.**

---

## Phase 4: Evaluation and baselines (`04_baselines.ipynb`, about 1–2 hours). Do this BEFORE models

**4.1 The scoring function.** A model gives every driver a score (lower = finishes higher). Inside each race, turn the scores into a ranking 1…n, compare it with the true finishing order, then average over races.
```python
from scipy.stats import spearmanr
def evaluate(scores, d):
    maes, rhos = [], []
    for r in np.unique(d["race_id"]):
        m = d["race_id"] == r
        pred_rank = pd.Series(scores[m]).rank(method="first").values
        true_rank = pd.Series(d["y"].numpy()[m]).rank(method="first").values
        maes.append(np.abs(pred_rank - true_rank).mean())
        rhos.append(spearmanr(pred_rank, true_rank).correlation)
    return np.mean(maes), np.mean(rhos)
```
- **MAE:** on average, how many places off the prediction is. Lower is better.
- **Spearman:** how similar the predicted order is to the real order, where 1 means identical. Higher is better.

**4.2 Baseline A, "current order".** This is the one the assignment asks for: predict that everyone finishes where they are at the cutoff. Drivers who already retired go to the back.
```python
def current_order(d):
    return d["cur_pos"] + 100 * (d["n_laps"].max() - d["n_laps"])
```
**4.3 Baseline B, "grid order":** predict that everyone finishes where they started (take `GridPosition` from the results).

**4.4 Make the baseline table.**
```python
rows = []
for split in ["val", "test"]:
    for p in [0.10, 0.25, 0.50, 0.75]:
        d = data[(split, p)]
        mae, rho = evaluate(current_order(d), d)
        rows.append((split, p, "current order", mae, rho))
pd.DataFrame(rows, columns=["split", "stage", "method", "MAE", "Spearman"])
```
✅ **Check:** MAE should **fall** from 10% to 75%, because the later you look, the more the current order already resembles the final result. If it doesn't fall, the cutoff code has a bug.

---

## Phase 5: Models (`05_models.ipynb`, about 4–6 hours)

**The idea:** all four models take the same input `(N, T, F)` and output **one number per driver** (the predicted position). Only how they read the sequence differs:

| Model | How it reads the laps |
|---|---|
| **FFNN** | Ignores history: only sees the **last** lap's features. This tests whether history helps at all |
| **RNN** | Reads lap by lap, carrying a memory vector forward |
| **LSTM** | Like the RNN, but gates decide what to remember and what to forget, so it copes better with long races |
| **Transformer** | Looks at all laps at once and learns which laps matter (attention) |

**5.1 The models.**
```python
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

def last_step(x, lengths):                       # the features of each driver's final real lap
    return x[torch.arange(len(x)), lengths - 1]

class FFNN(nn.Module):
    def __init__(self, f, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, 1))
    def forward(self, x, lengths):
        return self.net(last_step(x, lengths)).squeeze(-1)

class RecurrentModel(nn.Module):                  # cell = nn.RNN or nn.LSTM
    def __init__(self, f, h=64, cell=nn.LSTM):
        super().__init__()
        self.rnn = cell(f, h, batch_first=True)
        self.head = nn.Linear(h, 1)
    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)  # skip the padding
        _, hidden = self.rnn(packed)
        h = hidden[0] if isinstance(hidden, tuple) else hidden    # LSTM returns (h, c)
        return self.head(h[-1]).squeeze(-1)

class TransformerModel(nn.Module):
    def __init__(self, f, d=64, max_len=100):
        super().__init__()
        self.embed = nn.Linear(f, d)
        self.pos = nn.Embedding(max_len, d)      # tells the model which lap is which
        layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=128, dropout=0.2, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(d, 1)
    def forward(self, x, lengths):
        T = x.shape[1]
        pad_mask = torch.arange(T)[None, :] >= lengths[:, None]   # True where padded
        z = self.embed(x) + self.pos(torch.arange(T))[None]
        z = self.encoder(z, src_key_padding_mask=pad_mask)
        return self.head(last_step(z, lengths)).squeeze(-1)
```

**5.2 Training.** Train on 2022 with all four stages mixed together, which gives four times more examples. Stop when 2023 (validation) stops improving.
```python
def merge(split):
    ds = [data[(split, p)] for p in [0.10, 0.25, 0.50, 0.75]]
    T = max(d["X"].shape[1] for d in ds)
    pad = lambda X: torch.nn.functional.pad(X, (0, 0, 0, T - X.shape[1]))
    return dict(X=torch.cat([pad(d["X"]) for d in ds]), lengths=torch.cat([d["lengths"] for d in ds]),
                y=torch.cat([d["y"] for d in ds]))

def train(model, epochs=200, lr=1e-3, patience=20, seed=0):
    torch.manual_seed(seed)
    tr = merge("train")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, waited = 1e9, None, 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(tr["y"]))
        for i in range(0, len(perm), 64):                       # mini-batches of 64 drivers
            b = perm[i:i + 64]
            loss = nn.functional.mse_loss(model(tr["X"][b], tr["lengths"][b]), tr["y"][b] / 20)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            val_mae = np.mean([evaluate(model(data[("val", p)]["X"], data[("val", p)]["lengths"]).numpy(),
                                        data[("val", p)])[0] for p in [0.10, 0.25, 0.50, 0.75]])
        if val_mae < best:
            best, best_state, waited = val_mae, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return model, best
```
- **Loss:** MSE on `position / 20`, so the target sits between 0 and 1.
- **Early stopping:** keep the version of the model that scored best on 2023.

**5.3 Train each model.**
```python
F = len(FEATURES)
models = {"FFNN": FFNN(F), "RNN": RecurrentModel(F, cell=nn.RNN),
          "LSTM": RecurrentModel(F, cell=nn.LSTM), "Transformer": TransformerModel(F)}
for name, m in models.items():
    models[name], val = train(m)
    print(name, "best val MAE:", round(val, 3))
```
✅ **Check:** the validation MAE ends up below the "current order" baseline at the early stages at least. If a model is no better than random (MAE about 6–7), something is broken.

---

## Phase 6: Experiments (`06_experiments.ipynb`, about 3–4 hours)

**Rule:** make every choice (hyperparameters, which features to use) using **2023** results. Score **2024 only once**, at the very end.

**RQ1 + RQ2: does it beat the baseline, and how does that change over the race?**
For each model and each stage, run `evaluate` on test. Make one table (rows = method, columns = 10/25/50/75%) and one line plot of MAE vs. stage (one line per model, plus the baseline). Repeat with 3 different seeds and report mean ± std.

**RQ3: two controlled comparisons.** Change one thing, keep everything else identical:
- **(a) Sequence length:** full history vs. only the last 5 laps, using `build(..., last_k=5)`.
- **(b) Tyre/pit features:** `FEATURES` vs. `BASE` only, using `build(..., features=BASE)`. Rebuild `data` and retrain.

**Error analysis** (this is where the marks are):
- Which drivers does the model get most wrong? (Drivers who retire? Midfield?)
- Races with safety cars or rain vs. normal races
- One or two races: plot how the predicted finishing order changes from 10% to 75%

---

## Phase 7: Report, README and viva (about 1 day)

- **README.md:** how to install, then the order to run the notebooks in (01 → 06).
- **Report:**
  - data (extracted and cleaned row counts, missing values, retirements, non-starters, shortened races)
  - method (cutoffs, features, how leakage was prevented)
  - models and why you chose them
  - results tables and plots
  - error analysis
  - limitations (only 22 training races, car pace changes between seasons, crashes can't be predicted)
- **Viva practice:** explain out loud:
  - the shape of `X` and what N, T and F mean
  - why the padding mask and `pack_padded_sequence` are needed
  - what the LSTM gates do
  - what attention does
  - why the cutoff and the 2022-only scaling prevent leakage

---

## The big picture

**Critical path (anything late here delays everything):** extraction (needs the F1 login) → cleaning → cutoff function → evaluation function → models.

**Things most likely to go wrong:**
1. **The F1 login doesn't work, so there's no 2023/2024 data.** Ask the professor early (question 1).
2. **Small training set** (about 440 driver sequences). Keep models small (hidden size 64 or less), use dropout, and mix all four stages in training.
3. **The models don't beat "current order" at 75%.** That's normal, so report it honestly. The interesting part is *where* the model helps (early stages, races decided by strategy).

**Shortest path to a complete project:** get Phases 1–4 done, then the LSTM. Once the LSTM works end to end, adding the RNN, FFNN and Transformer is only a few lines each.

**Questions for the professor** (the answers change Phases 1–3):
1. FastF1 now needs an F1 account login. Is another data source (such as OpenF1) allowed, or can one person download the data for the group?
2. Races that ended early (2022 Japan: 29 of 53 laps): skip them at the stages they never reached, or drop them?
3. Drivers who retire: keep them ranked by official position, or exclude them from the metrics?
4. Is rank prediction alone enough, or is winner prediction also required?
5. After tuning on 2023, can we retrain on 2022 + 2023 before testing on 2024?
