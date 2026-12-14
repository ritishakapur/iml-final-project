# Formula 1 Race Outcome Prediction with Sequential Models

Final project for Introduction to Machine Learning (CS-3410 / MAT-3211), Ashoka University.

**Team:** Ritisha, Saanvi Gopalka, Savyamm

We predict each driver's finishing position while the race is still going on. Predictions are made at 10%, 25%, 50% and 75% of the scheduled race distance, using only the laps finished by that moment.

## Results

Scores on the 24 races of 2024, averaged over the four cutoffs. MAE is the average number of places a prediction is off, so lower is better. For Spearman, higher is better.

| Model | What it sees | MAE | Spearman |
|---|---|---|---|
| Current order | position at the cutoff | 2.04 | 0.835 |
| FFNN | last lap only | 1.93 | 0.848 |
| RNN | all laps so far | 1.94 | 0.847 |
| LSTM | all laps so far | 1.93 | 0.847 |
| **LSTM (change)**, main model | all laps so far | **1.92** | **0.848** |

- **Does a sequential model beat a simple baseline?** Yes. The main model beats current order by about 0.13 places. It performs about the same as the FFNN.
- **How does the stage matter?** The main model's MAE falls from 2.58 at 10% of the race to 1.11 at 75%. At 10% it does not beat current order.
- **Do pit features and sequence length matter?** Removing the pit features raises MAE from 1.92 to 1.99. Using only the last 5 laps gives 1.91, so a longer history does not help.

## Setup

You need Python 3.11 or newer.

```bash
git clone https://github.com/ritishakapur/iml-final-project.git
cd iml-final-project
pip install -r requirements.txt
jupyter notebook
```

All the data is already in the repository, so nothing has to be downloaded. To reproduce the results, run notebooks 02 to 05 in order. No GPU is needed.

## Notebooks

| Notebook | What it does | Main output |
|---|---|---|
| `01_dataextraction.ipynb` | downloads laps, results and pit stops | `data/raw/`, `data/*_all.csv` |
| `02_datacleaning.ipynb` | cleans and joins the tables | `data/laps_clean.csv`, `data/labels.csv` |
| `03_features.ipynb` | applies the cutoffs, builds features, fits the scaling | `data/stages.csv`, `data/scaling.csv` |
| `04_baselines.ipynb` | scores current order and the FFNN | `baseline_results.csv` |
| `05_models.ipynb` | trains the RNN and LSTMs, runs the ablation, scores 2024 | `results/` |

Notes on running them:

- **01 is optional.** A full download is slow because the data service limits requests.
- **04 saves its results in `data/`, but 05 reads `baseline_results.csv` from the main folder.** If you re-run 04, copy the new file to the main folder before running 05.
- **05 takes about 17 minutes** on a laptop CPU.

## Data

- **Source:** the Jolpica API, through the FastF1 Python package. FastF1's detailed timing data now needs a paid F1TV subscription.
- **Races:** all 68 Grands Prix from 2022 to 2024, without sprints.
- **Split:** train on 2022, validate on 2023, test on 2024.

| | Extracted | After cleaning |
|---|---|---|
| Driver laps | 74,489 | 74,489 |
| Driver results | 1,359 | 1,324 |

The 35 removed results are drivers who completed no laps. They are listed in `data/no_laps_for_report.csv`.

**Cleaning**

- Laps over 200 seconds (230) are flagged and capped, not deleted.
- Pit stops over 120 seconds (202) are flagged and capped.
- One missing pit duration is filled with the 2022 median.
- Grid position 0 (a pit-lane start) is changed to 20.

`data/races.csv` holds the planned number of laps per race. It was corrected by hand for the three 2022 races that were cut short: Monaco, Singapore and Japan.

## Method

**Cutoff.** The clock stops when the first car completes 10%, 25%, 50% or 75% of the scheduled laps. Only laps finished by then are kept, for every driver. The 2022 Japanese Grand Prix has no 75% cutoff because it ended at lap 28 of 53.

**Sequences.** One sequence is one driver, in one race, at one cutoff. There are 5,278 in total.

**Features (14)**

| Group | Features |
|---|---|
| Position | `current_position`, `grid_clean`, `cutoff_rank`, `laps_down` |
| Pace | `lap_time_capped`, `pace_vs_leader`, `gap_to_leader` |
| Events | `long_lap`, `race_fraction` |
| Pit stops | `pit_in`, `long_stop`, `pit_duration`, `stint`, `laps_since_pit` |

**Main model.** One LSTM layer with 32 hidden units, dropout of 0.2 and one linear output. It predicts the places gained or lost after the cutoff. This is added to the current position, and drivers are then sorted within each race to give final ranks.

**Training.** Mean squared error loss, Adam (learning rate 0.002, weight decay 0.0001), batch size 64, and early stopping on 2023 MAE. Scores for the RNN and LSTMs are averaged over 3 random seeds, and for the FFNN over 5.

**Preventing leakage**

- Scaling is fitted on 2022 only.
- No laps after the cutoff are used.
- Final position and race status are kept in `labels.csv` and are never model inputs.
- 2024 was not used to choose models or settings.

## Limitations

- The free data has no tyre compound, tyre age, sector times or safety car information. Laps since the last pit stop stands in for tyre age.
- Only 22 races are available for training.
- Retirements after the cutoff are hard to predict. At the 50% cutoff, the main model is off by about 3.1 places for drivers who did not finish and 1.5 for those who did.
- 2023 was used both for early stopping and for choosing the main model, so 2023 scores are slightly optimistic.

## Result files

| File | Contents |
|---|---|
| `results/model_results.csv` | MAE and Spearman for each model, year and cutoff |
| `results/ablation_results.csv` | the same for the four ablation setups |
| `results/test_predictions.csv` | predicted rank for every driver in 2024 |
| `results/training_history.csv` | training loss and 2023 MAE for each epoch |
| `results/lstm_change.pt` | weights of the main model (seed 0) |
