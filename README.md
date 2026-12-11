# Forecasting EEG with a linear state-space model

Code for the ESE 5420 final project by Tingwei (University of Pennsylvania). The project asks how many
hidden states a linear state-space model, fitted by subspace identification, needs to forecast
64-channel EEG, and whether it then forecasts better than two autoregressive baselines: a per-channel
autoregression (AR) and PCA followed by a vector autoregression (PCA+VAR). Forecasts are scored 6 to
200 ms ahead by R², with 95% bootstrap intervals over subjects.

## Data

PhysioNet EEG Motor Movement/Imagery Dataset, v1.0.0:
https://physionet.org/content/eegmmidb/1.0.0/

The notebook downloads runs 4, 8, and 12 (imagined left or right fist) for all 109 subjects, about
0.8 GB, into `data_eeg/`. 105 subjects pass the quality check. See the dataset page for its license
and the citations it asks for (Schalk et al., 2004; Goldberger et al., 2000).

## Setup

```
conda env create -f environment.yml
conda activate statsproj
```

The environment includes `ipykernel`, so the notebook opens in VS Code with the `statsproj` kernel.
To use Jupyter instead, run `conda install -c conda-forge jupyterlab` in the environment.

## Running

Open `statsFinalProj.ipynb` from the project root and run it top to bottom. It produces every table,
figure, and number in the paper, in about the same order: data, simulation check, tuning on the
validation run, test run, number of states, and robustness checks.

- **Splits.** Every model is fitted on run 4 (training) and scored once on run 12 (test),
  separately for each subject. One setting per method and horizon, shared by all subjects, is
  chosen on run 8 (validation).
- **Runtime.** About 40 minutes on 6 cores the first time, plus the download. Results are cached
  in `results/` as CSV files, each with the settings that produced it. Later runs load them and
  take about 1 minute. Delete a CSV to recompute it.
- **Frozen settings.** Before scoring the test run, the notebook saves the settings chosen on the
  validation run to `results/frozen_settings.json`. If that file already exists, it checks that
  tuning still reproduces it.
- **Figures.** Written to `docs/` (`fig_test`, `fig_ext`, `fig_sim`, as PDF and PNG). They can also
  be drawn on their own with `python src/make_fig.py test | ext | sim`.
- **Reproducibility.** Bootstrap resamples use seed 0. Keep `N_JOBS = 6`: other thread counts change
  R² by about 1e-8.

## Code

| File | Contents |
|---|---|
| `statsFinalProj.ipynb` | The analysis, with saved outputs |
| `src/eeg_utils.py` | Download, quality check, loading, and caching |
| `src/forecast.py` | Horizons, bootstrap draws, R², persistence, AR, and PCA+VAR |
| `src/ssid.py` | Subspace identification, Kalman predictor, direct readout, and simulated systems |
| `src/pipeline.py` | Per-subject scoring, tuning, and the statistics (intervals and paired differences) |
| `src/make_fig.py` | The paper's figures |
