# F1 race winner predictor

[![tests](https://github.com/codyk2/f1-winner-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/codyk2/f1-winner-predictor/actions/workflows/tests.yml)

Gives every driver a chance of winning a Formula 1 Grand Prix, using only what is
known before the start: practice, qualifying, the sprint, the grid and earlier
races. Built with FastF1 and XGBoost.

**It does not beat "the pole sitter wins" at naming the winner.** Trained on
2019–2024 and tested once on 2025, it picked 15 of 24 winners and the pole sitter
won 16. One season cannot separate the two. Its probabilities look better: log loss
was 23% lower than a grid-only model's on the 68 validation races, and 9% lower on
2025, where the difference is within the noise.

## Results

The 2025 season, 24 races. The model was frozen and tagged `v1.0` before this was run.

<!-- results_2025:start -->
| Model | Picked the winner | 95% CI | vs pole sitter (95% CI) | Winner in top 3 | Hits when pole lost | Log loss | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 15 of 24 (62.5%) | 42.7% to 78.8% | -4.2% (-20.8% to +12.5%) | 24 of 24 (86.2% to 100.0%) | 2 of 8 | 0.0895 | 0.0285 |
| Pole sitter | 16 of 24 (66.7%) | 46.7% to 82.0% | baseline | 23 of 24 (79.8% to 99.3%) | 0 of 8 | n/a | n/a |
| Form leader | 7 of 24 (29.2%) | 14.9% to 49.2% | -37.5% (-62.5% to -8.3%) | 17 of 24 (50.8% to 85.1%) | 3 of 8 | n/a | n/a |
| Grid-only logistic regression | 16 of 24 (66.7%) | 46.7% to 82.0% | same hits and misses | 23 of 24 (79.8% to 99.3%) | 0 of 8 | 0.0985 | 0.0299 |
<!-- results_2025:end -->

![The model's pick for each 2025 race](reports/figures/race_strip_2025.png)

Two later checks, both run after the races had happened:

- **2026, rounds 1–17:** v1.0 picked 13 winners, the pole sitter 12.
- **Version 2:** better than v1.0 on the four seasons it was developed on (56 winners
  of 92 against 54), but not on 2026 (12 of 17 against 13).

No prediction has been published before a race yet, so there is no live record.

The [full report](docs/report.md) has the validation folds, ablations, calibration,
all nine misses explained, and every version 2 experiment, including the ones that failed.

## How it works

1. **Data.** FastF1 results, practice laps and weather for 152 races, 2019–2025.
2. **Features.** One row per driver per race: grid and qualifying, practice pace,
   sprint result and recent form. The frozen model uses 14 features.
3. **Model.** Gradient-boosted trees (depth 2), averaged over five seeds.
4. **Validation.** Train on past seasons, predict the next one: 2022, 2023, then 2024.
5. **Leakage tests.** Features must not change when later races are removed or when the
   target race's result is shuffled. Two deliberately leaky features confirm that the
   tests catch leaks.

## Run it

Needs Python 3.12 or newer. On macOS, run `brew install libomp` first for XGBoost.

```bash
make setup      # virtualenv and pinned requirements
make test       # leakage and pipeline tests
make app        # Streamlit demo of the 2025 predictions
```

To rebuild from raw data:

```bash
make data       # download every session: one to two hours the first time
make features   # build the feature table
make cv         # validation, tuning and ablations
make report     # rebuild tables and figures from saved predictions
```

To score a race after qualifying:

```bash
.venv/bin/python -m f1pred.predict <season> <round>
```

`make test-2025` is the locked test. It runs once, at the `v1.0` tag, and has already
been run here. `make help` lists the rest.

## Limitations

- **Small data.** 128 winners in training, and one race moves the 2025 hit rate by 4 points.
- **Form can mislead it.** In 2025 it backed an in-form driver over a pole sitter who
  then won, three times.
- **It can't see the race.** First-lap incidents, penalties and strategy decided four of its nine misses.
- **Version 2 is not a proven improvement.**

## Layout

```
src/f1pred/    ingest, features, training, evaluation, prediction
tests/         leakage, pipeline and version 2 tests
notebooks/     data exploration and results
config/        frozen features and parameters for v1.0 and v2.0
reports/       saved metrics, predictions and figures
predictions/   the 2026 re-score
docs/          full report
app.py         Streamlit demo
```

## License

[MIT](LICENSE). The raw timing data comes from [FastF1](https://docs.fastf1.dev) and is not included.
