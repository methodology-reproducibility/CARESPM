# CARESPM

**Context-Augmented Representation Ensemble for Statistical Process Monitoring and Temporal Anomaly Detection**

CARESPM scores rolling windows of multivariate observations. This repository includes the detector, synthetic benchmarks, attribution experiments, financial illustration and HAI reporting code. Start with the small synthetic example. It uses local CPU computation and requires no dataset or API key.

## Quick start

From the repository root on Linux or macOS, use Python 3.11.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
~~~

On Windows, create the environment with `py -3.11 -m venv .venv` and activate it in PowerShell with `.venv\Scripts\Activate.ps1`. The pinned environment was tested on Linux.

The example fits a network to reference observations, scores 67 monitoring windows, flags four at the specified review budget and prints the variable weights for the first flag. It uses one epoch per stage to check the pipeline. Fitted scores may vary with hardware and software.

## Using the detector

- `CARESPM.py` exports the `CARESPM` class. Give `make_windows` a finite time-by-variable array in chronological order. It returns the input and realized forecast blocks with shapes (windows, past length, variables) and (windows, horizon, variables).
- Fit on a reference series with `fit(X_ref, Y_ref)`. The default chronological split reserves the final 20% of reference windows for calibration. Call `predict(X, Y, return_scores=True, return_parts=True)` to obtain flags, scores and six diagnostic components. Forecast errors require the realized future block.
- The rank rule uses the complete score sequence for retrospective review. For threshold experiments, use the corresponding benchmark driver and its history settings. The batch latent initialization borrows the first available lagged value. Live monitoring requires a separate warm-up and persistent history.
- `two_channel.py` implements the calibrated departure and reconstruction attribution in Section 2.5. Pass the same held-out calibration windows used by the fitted model. See `example.py`. The detector's original `factor_contribution` method uses gradient weighting. This distinction also applies to the financial illustration.
- The default network in `CARESPM.py` has embedding dimension 64, four heads and 16 LSTM units per direction. The sensitivity study uses its own baseline (128, six, 32) and fitting schedule. Keep the study-specific scripts and configuration files together.

## Reproduce the sensitivity summaries

~~~bash
python sensitivity/verify.py
~~~

This check needs only Python's standard library. It recomputes the five performance metrics in `sensitivity_marginal_summary.csv` from 3,072 architecture, 1,824 detector and 1,248 weight records. It also reports the baseline recall and AUROC for the two reference lengths. The CSVs contain simulation metrics, without fitted networks. The manifest records the design and uses a relative source path.

The sensitivity scripts retain their original ReGENTAD filenames and imports. For a small training run, use the following command. The complete study is much more expensive.

~~~bash
python sensitivity/ReGENTAD_sensitivity_no_refinement.py --fast --out-dir runs/sensitivity
~~~

## Synthetic detection and false alarms

Install the extra experiment dependencies first. The following commands restrict each study to one new result for a quick check.

~~~bash
python -m pip install -r requirements-experiments.txt
python synthetic_structural_simulations.py --models CARESPM_rank --iterations 1 --epochs 1 --stop-after-new-rows 1 --output-dir runs/structural --local-output-dir runs/structural-local
python synthetic_stocks_simulations.py --models CARESPM_rank --iterations 1 --epochs 1 --stop-after-new-rows 1 --output-dir runs/stocks
python main_synthetic_clean.py --models CARESPM_rank --iterations 1 --epochs 1 --stop-after-new-rows 1 --output-dir runs/clean
~~~

Use each driver's `--help` to select models, replication counts and evaluation options. Use fresh output directories when changing settings, since drivers can resume saved rows. The structural driver defaults to robust control charts. The examples explicitly request CARESPM. The `competitors/` modules and `HAI_benchmark.py` provide comparison models and control charts. `ReGENTAD.py` supports historical benchmark imports.

## Attribution recovery

~~~bash
python Attribution/run_attribution_simulations.py --config Attribution/config_smoke.json --output runs/attribution --resume
python Attribution/run_new_rule_only.py --source runs/attribution --output runs/two-channel
~~~

The first command generates fitted networks and perturbed windows. The second scores the same saved cases using the two-channel rule. Keep the directories separate. Use `config_full.json` with fresh directories for the full study. `Attribution/published_summaries/` contains aggregate tables from the stored runs. The two-channel rule was developed after examining earlier results and evaluated on the saved cases. Independent confirmation requires new replicates.

## HAI benchmark and contextual reporting

Download the [HAI data](https://github.com/icsdataset/hai) separately and point the benchmark at one extracted release. The manuscript uses 20.07, 21.03, 22.04 and 23.05. Adjust the training and test file options to the release layout.

~~~bash
python HAI_benchmark_new_modified.py --data-root data/hai-23.05 --out-dir runs/hai2305 --implementation CARESPM --include "CARESPM (rank)" "CARESPM (threshold)"
python hai_context/hai_context_study.py demo --out-dir runs/context-demo
~~~

The second command uses synthetic signals and local templates. The release-specific boiler descriptions and source notes are in `hai_context/context/`. Use `python hai_context/export_hai_evidence.py --help` and `python hai_context/hai_context_study.py --help` for evidence collection, preparation, reporting and evaluation. The reporting study keeps its own detector and helper modules in `hai_context/vendor/`.

## Financial illustration

~~~bash
cd financial
python figure4.py
~~~

This script downloads market data using yfinance, fits both models and writes `covid_2026.png` in the current directory. It uses the historical `ReGENTAD_C.py` implementation and gradient-weighted variable contributions at the first flagged window in each specified period. The script uses a moving end date capped at 31 December 2026. Set TEST_END to the desired data cutoff before running. Revised prices, ticker availability, random training and the cutoff can change the figure. No historical price snapshot is bundled.

## Optional external services

TimeGPT requires the optional `nixtla` package and NIXTLA_API_KEY. Model-based interpretation may use `openai` or `groq` with the corresponding environment variable OPENAI_API_KEY or GROQ_API_KEY. Keep credentials outside the repository. External calls can transmit data or evidence and incur charges. Review inputs before enabling them.

## Release notes

The upload copy uses the Keras callback setter for history cleanup and initializes the Keras sequence base class. The structural driver's model selector exposes the existing CARESPM and comparator branches. The financial script was extracted from the plotting cells without notebook outputs, credentials or language-model requests. This bundle omits the manuscript, author details, external datasets, raw reporting records and trained checkpoints.
