"""Fit smooth nonlinear cooling ratios with a spline basis and Elastic Net.

A trained model is fully described by a JSON-serialisable artifact so any worker
process can reproduce predictions without retraining. Artifacts are versioned in
``cooling_models`` and temperature-drop jobs pin the exact version they use.
"""
from hashlib import sha256
import json

import numpy as np
from scipy.interpolate import BSpline
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import SplineTransformer, StandardScaler

from core.errors import DomainError

MIN_TRAINING_ROWS = 40
MIN_TIME_LANDMARKS = 6
RESIDUAL_QUANTILE = 0.90
MIN_INTERVAL_HALF_WIDTH = 0.2


def digest_rows(rows) -> str:
    return sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def _validate_training(rows):
    ticks = sorted({item["minute_mark"] for item in rows})
    if len(rows) < MIN_TRAINING_ROWS or len(ticks) < MIN_TIME_LANDMARKS:
        raise DomainError(
            409,
            f"Cooling fit requires {MIN_TIME_LANDMARKS} timed landmarks across "
            f"{MIN_TRAINING_ROWS} reference observations",
        )
    return ticks


def fit_artifact(rows):
    """Train on reference rows and return (artifact, digest, fit details)."""
    ticks = _validate_training(rows)
    basis = SplineTransformer(n_knots=5, degree=2, include_bias=False).fit(
        [[tick] for tick in ticks]
    )
    spline = basis.bsplines_[0]

    def design(item_rows):
        transformed = basis.transform([[row[0]] for row in item_rows])
        return np.column_stack((transformed, [[row[1], row[2]] for row in item_rows]))

    train = design(
        [(item["minute_mark"], item["ambient_c"], item["start_rise"]) for item in rows]
    )
    scaler = StandardScaler().fit(train)
    expected = np.array([item["remaining_ratio"] for item in rows])
    model = ElasticNet(alpha=0.0015, l1_ratio=0.35, max_iter=4000).fit(
        scaler.transform(train), expected
    )
    residual = float(
        np.quantile(
            np.abs(model.predict(scaler.transform(train)) - expected), RESIDUAL_QUANTILE
        )
    )
    artifact = {
        "knots": spline.t.tolist(),
        "coeffs": spline.c.tolist(),
        "degree": int(spline.k),
        "extrapolate": bool(spline.extrapolate),
        "include_bias": False,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "model_coef": model.coef_.tolist(),
        "model_intercept": float(model.intercept_),
        "residual_p90": residual,
        "time_min": ticks[0],
        "time_max": ticks[-1],
        "training_row_count": len(rows),
    }
    details = {
        "reference_rows": len(rows),
        "basis_columns": len(model.coef_),
        "normalized_residual_p90": residual,
    }
    return artifact, digest_rows(rows), details


def _spline_basis(artifact, minutes):
    """Rebuild the exact SplineTransformer output from a stored artifact."""
    full = BSpline(
        artifact["knots"], artifact["coeffs"], artifact["degree"],
        extrapolate=artifact["extrapolate"],
    )(np.asarray(minutes, dtype=float))
    full = np.atleast_2d(full)
    if not artifact["include_bias"]:
        full = full[:, :-1]
    return full


def _design(artifact, rows):
    spline = _spline_basis(artifact, [row[0] for row in rows])
    return np.column_stack((spline, [[row[1], row[2]] for row in rows]))


def predict_ratio(artifact, minutes, ambient, increase):
    """Predict the remaining heat ratio for one rest landmark."""
    if not artifact["time_min"] <= minutes <= artifact["time_max"]:
        raise DomainError(409, "Rest is outside supported reference sampling times")
    scaled = (
        _design(artifact, [(minutes, ambient, increase)])
        - np.asarray(artifact["scaler_mean"])
    ) / np.asarray(artifact["scaler_scale"])
    ratio = (
        np.asarray(artifact["model_coef"]).dot(scaled[0])
        + artifact["model_intercept"]
    )
    return float(np.clip(ratio, 0, 1))


def predict_range(artifact, minutes, ambient, increase):
    """Return (center, lower, upper) Celsius envelope for one rest landmark."""
    ratio = predict_ratio(artifact, minutes, ambient, increase)
    center = ambient + increase * ratio
    room = max(MIN_INTERVAL_HALF_WIDTH, artifact["residual_p90"] * increase)
    return center, center - room, center + room


def calculate(conn, rest):
    """Legacy entry point: train on every reference row and predict one rest."""
    rows = conn.execute("SELECT * FROM rest_history ORDER BY code").fetchall()
    artifact, digest, _details = fit_artifact(rows)
    increase = rest["samples"][0]["measured_c"] - rest["ambient_c"]
    minutes = rest["samples"][-1]["minute"]
    center, lower, upper = predict_range(
        artifact, minutes, rest["ambient_c"], increase
    )
    ratio = predict_ratio(artifact, minutes, rest["ambient_c"], increase)
    details = {
        "reference_rows": len(rows),
        "basis_columns": len(artifact["model_coef"]),
        "sampled_minutes": minutes,
        "normalized_residual_p90": artifact["residual_p90"],
        "expected_ratio": ratio,
    }
    return center, lower, upper, digest, details
