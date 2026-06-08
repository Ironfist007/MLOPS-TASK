# MLOps Batch Job — Rolling Mean Signal Pipeline

A minimal MLOps-style batch job that computes a rolling mean signal over OHLCV data.
Demonstrates reproducibility, observability, and deployment readiness.

---

## Project Structure

```
mlops-task/
├── run.py            # Main pipeline script
├── config.yaml       # Job configuration (seed, window, version)
├── data.csv          # Input OHLCV dataset (10,000 rows)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── metrics.json      # Sample output from a successful run
├── run.log           # Sample log from a successful run
└── README.md         # This file
```

---

## Local Run

### Prerequisites

- Python 3.9+
- pip

### Setup

```bash
pip install -r requirements.txt
```

### Run

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

The final metrics JSON is printed to stdout. `metrics.json` and `run.log` are written to disk.

---

## Docker Build & Run

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

- Exit code `0` = success
- Exit code `1` = failure (error details in metrics.json and stdout)

To retrieve output files from the container:

```bash
docker run --rm -v $(pwd)/output:/app/output mlops-task \
  python run.py \
    --input    data.csv \
    --config   config.yaml \
    --output   output/metrics.json \
    --log-file output/run.log
```

---

## Configuration (`config.yaml`)

| Field     | Type    | Description                              |
|-----------|---------|------------------------------------------|
| `seed`    | int     | Random seed for reproducibility          |
| `window`  | int     | Rolling mean window size                 |
| `version` | string  | Pipeline version tag written to output   |

---

## Signal Logic

For each row (after warm-up):

```
signal = 1  if close > rolling_mean(close, window)
signal = 0  otherwise
```

The first `window - 1` rows are excluded from signal computation (NaN rolling mean during warm-up).

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 16,
  "seed": 42,
  "status": "success"
}
```

### Error output format

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

---

## Validation & Error Handling

The pipeline handles the following gracefully (writes error `metrics.json`, exits non-zero):

- Missing input file or config file
- Empty or unparseable CSV
- Missing required `close` column
- Invalid or incomplete config (missing seed / window / version)
- Any unexpected runtime error

---

## Reproducibility

Results are fully deterministic given the same `config.yaml` and `data.csv`.
`numpy.random.seed(seed)` is set at startup before any processing.
