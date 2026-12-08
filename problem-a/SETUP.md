# Problem A — Setup & Execution (Offline Linux)

## Dependencies

**Zero external packages are required to run inference.**
The runtime pipeline (`run.sh` -> `src/matcher.py`) uses only the **Python 3 Standard Library** (`csv`, `math`, `re`, `sys`, `time`, `unicodedata`, `collections`, `dataclasses`, `pathlib`) and works offline on any clean Linux environment with Python 3.8 or newer.

## Run

```bash
chmod +x run.sh
./run.sh register_a.csv register_b.csv matches.csv
```

## Verify Output Format

```bash
python3 data/check_format.py matches.csv
```

## Optional: Re-running Cross-Validation / Training (`scripts/train_eval.py`)

Only needed if re-fitting weights from scratch (`scikit-learn` and `numpy` required for training):

```bash
python3 scripts/train_eval.py
```
