"""
MLOps Batch Job — Rolling Mean Signal Pipeline
Usage: python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Rolling mean signal pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path for log output")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_job")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler (stderr so stdout stays clean for JSON)
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


# ---------------------------------------------------------------------------
# Config loading + validation
# ---------------------------------------------------------------------------

def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file is empty or not a valid YAML mapping")

    required = {"seed", "window", "version"}
    missing = required - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required fields: {sorted(missing)}")

    if not isinstance(cfg["seed"], int):
        raise ValueError(f"Config 'seed' must be an integer, got: {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"Config 'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise ValueError("Config 'version' must be a non-empty string")

    logger.info(f"Config loaded — seed={cfg['seed']}, window={cfg['window']}, version={cfg['version']}")
    return cfg


# ---------------------------------------------------------------------------
# Dataset loading + validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if path.stat().st_size == 0:
        raise ValueError(f"Input file is empty: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("CSV parsed successfully but contains no data rows")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Columns present: {list(df.columns)}"
        )

    # Ensure close is numeric
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    n_invalid = df["close"].isna().sum()
    if n_invalid == len(df):
        raise ValueError("Column 'close' contains no valid numeric values")
    if n_invalid > 0:
        logger.warning(f"{n_invalid} non-numeric value(s) in 'close' — rows will be NaN in rolling calculation")

    logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")
    return df


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    """
    Computes rolling mean on 'close' with min_periods=window.
    The first (window-1) rows will have NaN rolling_mean and are excluded
    from signal computation to avoid misleading signals.
    """
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()
    nan_count = df["rolling_mean"].isna().sum()
    logger.info(
        f"Rolling mean computed (window={window}) — "
        f"{nan_count} warm-up rows excluded (NaN), {len(df) - nan_count} rows eligible for signal"
    )
    return df


def compute_signal(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    signal = 1 if close > rolling_mean, else 0.
    Only computed on rows where rolling_mean is not NaN.
    """
    df = df.copy()
    valid_mask = df["rolling_mean"].notna()
    df.loc[valid_mask, "signal"] = (
        df.loc[valid_mask, "close"] > df.loc[valid_mask, "rolling_mean"]
    ).astype(int)
    # Leave NaN for warm-up rows (not included in metrics)
    signal_rows = valid_mask.sum()
    logger.info(f"Signal generated — {signal_rows} rows with signal values")
    return df


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(df: pd.DataFrame, cfg: dict, latency_ms: float, logger: logging.Logger) -> dict:
    valid = df[df["rolling_mean"].notna()].copy()
    rows_processed = len(valid)
    signal_rate = round(float(valid["signal"].mean()), 4)

    metrics = {
        "version":        cfg["version"],
        "rows_processed": rows_processed,
        "metric":         "signal_rate",
        "value":          signal_rate,
        "latency_ms":     int(latency_ms),
        "seed":           cfg["seed"],
        "status":         "success",
    }
    logger.info(
        f"Metrics — rows_processed={rows_processed}, signal_rate={signal_rate}, "
        f"latency_ms={int(latency_ms)}"
    )
    return metrics


def write_metrics(metrics: dict, output_path: str, logger: logging.Logger):
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics written to {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    logger = setup_logging(args.log_file)

    logger.info("=" * 60)
    logger.info("Job start")
    logger.info(f"  input    : {args.input}")
    logger.info(f"  config   : {args.config}")
    logger.info(f"  output   : {args.output}")
    logger.info(f"  log-file : {args.log_file}")
    logger.info("=" * 60)

    start_time = time.time()
    version = "v1"  # fallback before config is loaded

    try:
        # 1) Config
        cfg = load_config(args.config, logger)
        version = cfg["version"]
        np.random.seed(cfg["seed"])
        logger.info(f"Random seed set to {cfg['seed']}")

        # 2) Dataset
        df = load_dataset(args.input, logger)

        # 3) Rolling mean
        df = compute_rolling_mean(df, cfg["window"], logger)

        # 4) Signal
        df = compute_signal(df, logger)

        # 5) Metrics
        latency_ms = (time.time() - start_time) * 1000
        metrics = compute_metrics(df, cfg, latency_ms, logger)

        write_metrics(metrics, args.output, logger)

        logger.info("Job completed — status=success")
        logger.info("=" * 60)

        # Print final metrics to stdout (required by Docker spec)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:
        latency_ms = (time.time() - start_time) * 1000
        logger.exception(f"Job failed: {exc}")

        error_metrics = {
            "version":       version,
            "status":        "error",
            "error_message": str(exc),
        }
        try:
            write_metrics(error_metrics, args.output, logger)
        except Exception as write_exc:
            logger.error(f"Also failed to write error metrics: {write_exc}")

        logger.info("Job completed — status=error")
        logger.info("=" * 60)

        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
