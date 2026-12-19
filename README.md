# Environment Setup

The project uses **[uv](https://docs.astral.sh/uv/)** as the standard way to manage Python and
packages, but everything also works with plain `python` + `pip`. Pick **one** option.

| File | Used by | What it is |
|---|---|---|
| `pyproject.toml` | uv | The project definition: Python version range and the packages we need. |
| `uv.lock` | uv | The exact version of *every* package (created by `uv sync`, commit it). |
| `.python-version` | uv, pyenv | The Python version to use: 3.13. |
| `requirements.txt` | pip | The same pinned packages, for people without uv. |

> **Why Python 3.13:** some packages (e.g. `catboost==1.2.10`) only publish ready-made installers
> ("wheels") up to Python 3.14. On a newer Python (3.15+), the install tries to compile them from
> source, which needs a C++ toolchain and usually fails with a long build error. With 3.13 every
> package installs without compiling. `pyproject.toml` refuses Python 3.15+ for that reason.

## Option A - with uv (recommended)

Install uv once ([instructions](https://docs.astral.sh/uv/getting-started/installation/)):
`curl -LsSf https://astral.sh/uv/install.sh | sh` on macOS / Linux, or
`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` on Windows.

Then, from the project root (same commands on macOS, Linux and Windows):

```bash
uv sync
```

That's the whole setup: uv downloads Python 3.13 if you don't have it, creates the environment in
a `.venv` folder, and installs the exact versions from `uv.lock` (it creates `uv.lock` the first
time). Run it again whenever someone changes `pyproject.toml` or `uv.lock`.

Run the project with `uv run` (no need to activate anything):

```bash
uv run python main.py train regression
```

Or activate `.venv` once and use the plain `python ...` commands from the Usage section:
`source .venv/bin/activate` (macOS / Linux), `.venv\Scripts\Activate.ps1` (PowerShell) or
`.venv\Scripts\activate.bat` (cmd.exe).

To add a package: `uv add <package>` (or `uv add --dev <package>` for notebook-only tools), then
refresh the file for pip users: `uv export --format requirements-txt --no-hashes -o requirements.txt`.

## Option B - without uv (Python 3.13 must already be installed)

Check your version with `python3 --version` (macOS / Linux) or `py --list` (Windows). If you don't
have 3.13, install it from [python.org](https://www.python.org/downloads/) (or
`brew install python@3.13` on macOS).

**macOS / Linux**
```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows -- PowerShell**
```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Windows -- cmd.exe**
```cmd
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Once the environment is active you'll see `(.venv)` at the start of your prompt. To leave it,
run `deactivate`. If you had an old `venv` folder from before, you can delete it.

## Check it worked

```bash
python --version
```

It should print `Python 3.13.x` (with uv: `uv run python --version`).

## Jupyter kernel (for the notebooks)

```bash
python -m ipykernel install --user --name ETAIProject --display-name "Python (ETAI Group Project)"
```
(with uv: `uv run python -m ipykernel install ...`). In your notebook application, select the
kernel `Python (ETAI Group Project)`.

## Coming back to the project

With uv there is nothing to do: just use `uv run ...`. With pip, activate the environment again
from the project root: `source .venv/bin/activate` (macOS / Linux), `.venv\Scripts\Activate.ps1`
(PowerShell) or `.venv\Scripts\activate.bat` (cmd.exe).

# Usage

The commands below assume the environment is active. With uv you can instead prefix them
with `uv run`, e.g. `uv run python main.py train classification`.

## Train Command

Train the classifier first: predicting spend needs both saved models (the regressor is only
applied to customers the classifier predicts as returning).

To train a classification model and tune the pipeline, run:

```cmd
python main.py train classification
```

To train the regression model (spend in the next 90 days, for customers who return), run:

```cmd
python main.py train regression
```

The algorithm comes from `regression -> models -> selected_model` in `config.yaml`. To compare algorithms without editing the config, pass `--model`:

```cmd
python main.py train regression --model random_forest
python main.py train regression --model hist_gradient_boosting
python main.py train regression --model xgboost
```

Every run writes a report to `results/` (`run_<id>.txt` for classification, `run_<id>_regression.txt` for regression) and adds a row to `results/runs.csv` (the scoreboard). Models are saved to `models/classification.joblib` and `models/regression.joblib` (paths set under `output:` in `config.yaml`). Add `--no-save` to skip saving the model.

## Predict Command

### Regression predictions
Writes `ID, repeat_purchase_90d, spend_next_90d` for the rows the classifier predicts as returning (the regressor is only applied to them):

```cmd
python main.py predict models/classification.joblib models/regression.joblib --output_prediction --output_regression --out results/regression_predictions.csv
```

Add `--output_probability` to any predict command to also write the probability of a repeat purchase.

### Kaggle Submission

To create a Kaggle submission, do:

```cmd
python main.py predict models/classification.joblib --output_prediction --out results/kaggle_submission.csv
```

or equivalently:

```cmd
python main.py predict models/classification.joblib --output_prediction --input data/test.csv --out results/kaggle_submission.csv
```

There is also a shortened version:

```cmd
python main.py p models/classification.joblib -oc -i data/test.csv -o results/kaggle_submission.csv
```

## Client Interface

For one new purchase, the client interface returns the probability and decision of a repeat
purchase within 90 days, the expected spend (with a likely range), the expected value
(probability x spend), a recommended commercial action and the reasons behind both predictions
(SHAP). It works for **returning customers** (their history is rebuilt from `train.csv`) and
**new customers** (no history). Train both models first (see Train Command); the client only
loads them and never retrains. The same commands work on macOS, Linux and Windows.

### In the terminal

A returning customer: give the `customer_id` and the amount of the purchase. The date defaults
to today; other basket values default to the customer's last basket, scaled to the amount.

```cmd
python main.py client --customer 519184 --payable 286.37 --date 2025-03-10
```

A new customer:

```cmd
python main.py client --new --payable 500 --date 2025-03-10
```

The same, from a JSON file (examples in `examples/`):

```cmd
python main.py client --input examples/returning_customer.json
python main.py client --input examples/new_customer.json
```

What-if analysis: `--set COLUMN=VALUE` (repeatable) overrides any column, history included. Use
it also when the customer bought after the end of `train.csv` (the output warns when this may be
the case). Changing a purchase count or the days since the last purchase updates the related counts and
spends, and two values that contradict each other are refused:

```cmd
python main.py client --customer 519184 --payable 286.37 --date 2025-03-10 --set purchase_count_365d=1
```

Basket flags (all optional): `--gross --net --tax --shipping --line-discount --global-discount
--cost --details --invoices --payment-type --salesperson --zone --transport --warehouse --series`.
Add `--no-explain` to skip the SHAP reasons. `python main.py client --help` lists everything.

### Call list for the commercial team

Scores every purchase of a CSV (`test.csv` schema) and writes a ranked call list: segment
(Protect (VIP), Nurture, Win back, Low priority), action, expected value, value at risk, whether
a retention incentive pays for itself, and the main reason:

```cmd
python main.py client --batch data/test.csv --out results/call_list.csv
```

The decision threshold, segment cut-off and incentive assumptions are in `client:` in
`config.yaml`. The call list gives the same probabilities and decisions as `main.py predict`.

### Web app

The same interface as a web app (single purchase with what-if sliders, customer profile, call
list with download):

```cmd
python main.py app
```

It opens in the browser at http://localhost:8501; press Ctrl+C in the terminal to stop it.

## Explainability Notebook

`notebooks/Explainability.ipynb` explains both models (SHAP globally and per customer, with LIME as a
cross-check) and checks the decisions the client interface builds on them on the held-out purchases:
probability calibration, spend-range coverage, a segment back-test, the threshold against campaign value,
and the incentive assumptions. It ends with the business discussion. Its helpers are in `src/analysis.py`.

It reads the saved models, so train both first:

```cmd
python main.py train classification
python main.py train regression
```

Then open the notebook in your notebook application (kernel `Python (ETAI Group Project)`, see the
setup above) and run all cells, or run it from the terminal (a few minutes):

```cmd
cd notebooks
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace Explainability.ipynb
```

(without uv: `pip install nbconvert`, then the same command without `uv run --with nbconvert`).

After retraining, rerun it and update its **What this means** cells, which quote the numbers of the
models they were written for.

## Tests

`tests/test_analysis.py` checks the explainability helpers (LIME directions, calibration bins,
coverage, segment back-test, seeded refits). `tests/test_explain.py` checks that the reasons name the
right column and value for every encoder and kind of model. `tests/test_history.py` checks that the client
rebuilds a customer's history the same way the dataset does: every `train.csv` purchase is rebuilt
from the customer's earlier purchases and compared with its recorded values.

```cmd
python -m pytest
```
