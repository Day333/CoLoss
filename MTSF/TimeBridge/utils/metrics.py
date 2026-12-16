import numpy as np


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))

def mae_2(forecast, target):
    return np.abs(forecast - target)

def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    mape = np.abs((pred - true) / true)
    mape = np.where(mape > 5, 0, mape)
    return np.mean(mape)

def mape_2(forecast, target):
    denom = np.abs(target)
    # divide by 1.0 instead of 0.0, in case when denom is zero the enumerator will be 0.0 anyway.
    denom[denom == 0.0] = 1.0
    return 100 * np.abs(forecast - target) / denom

def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    mae_ = mae_2(pred, true)
    mape_ = mape_2(pred, true)

    return mae, mse, rmse, mape, mspe


def symmetric_percentage_metrics(pred, true, epsilon=0.1):
    """Return sMAPE and modified sMAPE in percent, averaged over all elements.

    sMAPE = mean(200 * abs(pred-true) / (abs(pred)+abs(true))).
    A pair of exact zeros contributes zero, including in the mean count.
    msMAPE uses max(abs(pred)+abs(true)+epsilon, 0.5+epsilon).
    Definition: https://tfb-docs.readthedocs.io/en/latest/_modules/
    ts_benchmark/evaluation/metrics/regression_metrics.html
    """
    pred, true = np.asarray(pred), np.asarray(true)
    if pred.shape != true.shape or pred.size == 0:
        raise ValueError("Predictions and targets must have the same nonempty shape")
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("msMAPE epsilon must be finite and nonnegative")
    smape_sum = msmape_sum = 0.0
    # Bound temporary memory even for large, non-contiguous forecast arrays.
    for start in range(0, pred.size, 1_000_000):
        p = np.asarray(pred.flat[start:start + 1_000_000], dtype=np.float64)
        y = np.asarray(true.flat[start:start + 1_000_000], dtype=np.float64)
        if not (np.isfinite(p).all() and np.isfinite(y).all()):
            raise ValueError("Predictions and targets must be finite")
        absolute_error = np.abs(p - y)
        denominator = np.abs(p) + np.abs(y)
        ratio = np.divide(absolute_error, denominator, out=np.zeros_like(denominator),
                          where=denominator != 0)
        smape_sum += ratio.sum(dtype=np.float64)
        msmape_sum += (absolute_error / np.maximum(denominator + epsilon, 0.5 + epsilon)).sum(dtype=np.float64)
    return float(200 * smape_sum / pred.size), float(200 * msmape_sum / pred.size)


def SMAPE(pred, true):
    """Symmetric mean absolute percentage error, in percent."""
    return symmetric_percentage_metrics(pred, true)[0]


def MSMAPE(pred, true, epsilon=0.1):
    """Modified symmetric mean absolute percentage error, in percent."""
    return symmetric_percentage_metrics(pred, true, epsilon)[1]


def save_forecast_metrics(output_dir, pred, true, mse, mae, setting=None, epsilon=0.1):
    """Persist four comparison metrics without saving large prediction arrays."""
    import json
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    smape, msmape = symmetric_percentage_metrics(pred, true, epsilon)
    result = {
        "mse": float(mse), "mae": float(mae), "smape": smape, "msmape": msmape,
        "setting": setting, "test_elements": int(np.size(true)),
        "percentage_metrics": {
            "units": "percent", "scale": "same_as_mse_mae",
            "aggregation": "mean_over_all_test_elements",
            "smape_zero_zero_contribution": 0.0,
            "msmape_epsilon": epsilon, "msmape_denominator_floor": 0.5 + epsilon,
            "reference": "https://tfb-docs.readthedocs.io/en/latest/_modules/ts_benchmark/evaluation/metrics/regression_metrics.html",
        },
    }
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                            prefix=".metrics.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
    try:
        temporary.replace(directory / "metrics.json")
    finally:
        if temporary.exists():
            temporary.unlink()
    return result
