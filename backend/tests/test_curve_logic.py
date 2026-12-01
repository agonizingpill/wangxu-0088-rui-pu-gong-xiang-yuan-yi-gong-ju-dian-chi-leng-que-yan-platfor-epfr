import json
from math import exp

import numpy as np
import pytest

import tests.env_setup  # noqa: F401
from core.errors import DomainError
from domain import curve
from domain.models import gate_decision


def make_rows(curve_count=8, ticks=(0, 5, 10, 15, 20, 30, 45), noise=0.01, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for profile in range(curve_count):
        ambient = 20 + profile
        rise = 12 + profile * 0.7
        for tick in ticks:
            ratio = min(1.0, max(0.0, exp(-tick * 0.075) + rng.uniform(-noise, noise)))
            rows.append({
                "code": f"C{profile:02d}-{tick:02d}",
                "curve_code": f"C{profile:02d}",
                "minute_mark": tick,
                "ambient_c": ambient,
                "start_rise": rise,
                "remaining_ratio": ratio,
            })
    return rows


def test_artifact_roundtrip_matches_live_fit():
    rows = make_rows()
    artifact, digest, details = curve.fit_artifact(rows)
    serialized = json.loads(json.dumps(artifact))
    assert digest == curve.digest_rows(rows)
    assert details["reference_rows"] == len(rows)
    minutes, ambient, rise = 30, 22.0, 15.0

    # Rebuild the original sklearn pipeline and compare against the stored artifact.
    from sklearn.linear_model import ElasticNet
    from sklearn.preprocessing import SplineTransformer, StandardScaler

    ticks = sorted({r["minute_mark"] for r in rows})
    basis = SplineTransformer(n_knots=5, degree=2, include_bias=False).fit(
        [[t] for t in ticks]
    )

    def design(rows_):
        spline = basis.transform([[r[0]] for r in rows_])
        return np.column_stack((spline, [[r[1], r[2]] for r in rows_]))

    scaler = StandardScaler().fit(
        design([(r["minute_mark"], r["ambient_c"], r["start_rise"]) for r in rows])
    )
    expected = np.array([r["remaining_ratio"] for r in rows])
    model = ElasticNet(alpha=0.0015, l1_ratio=0.35, max_iter=4000).fit(
        scaler.transform(design([(r["minute_mark"], r["ambient_c"], r["start_rise"]) for r in rows])),
        expected,
    )
    live = float(np.clip(model.predict(
        scaler.transform(design([(minutes, ambient, rise)]))
    )[0], 0, 1))

    stored = curve.predict_ratio(serialized, minutes, ambient, rise)
    assert stored == pytest.approx(live, abs=1e-12)


def test_predict_range_center_and_floor():
    rows = make_rows()
    artifact, _, _ = curve.fit_artifact(rows)
    center, lower, upper = curve.predict_range(artifact, 20, 21.0, 14.0)
    assert lower < center < upper
    # The 0.2 C minimum half-width is respected even for tiny rises.
    _, tiny_lower, tiny_upper = curve.predict_range(artifact, 20, 21.0, 0.5)
    assert tiny_upper - tiny_lower >= 0.2


def test_predict_rejects_times_outside_reference_domain():
    artifact, _, _ = curve.fit_artifact(make_rows())
    with pytest.raises(DomainError) as exc:
        curve.predict_ratio(artifact, 90, 20.0, 12.0)
    assert exc.value.status == 409


def test_legacy_calculate_uses_artifact_predictions():
    artifact, digest, _ = curve.fit_artifact(make_rows())
    rest = {
        "ambient_c": 23.0,
        "samples": [
            {"minute": 0, "measured_c": 38.0},
            {"minute": 15, "measured_c": 32.0},
            {"minute": 30, "measured_c": 29.0},
        ],
    }
    center, lower, upper, legacy_digest, details = curve.calculate(
        type("Conn", (), {"execute": lambda *a, **k: _Rows(make_rows())})(), rest
    )
    assert legacy_digest == digest
    rise = rest["samples"][0]["measured_c"] - rest["ambient_c"]
    expected_center, expected_lower, expected_upper = curve.predict_range(
        artifact, 30, rest["ambient_c"], rise
    )
    assert center == pytest.approx(expected_center)
    assert (lower, upper) == pytest.approx((expected_lower, expected_upper))
    assert details["sampled_minutes"] == 30
    assert details["expected_ratio"] == pytest.approx(
        curve.predict_ratio(artifact, 30, rest["ambient_c"], rise)
    )


class _Rows:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


def test_fit_artifact_enforces_minimum_sample_shape():
    thin = make_rows(curve_count=3, ticks=(0, 10, 20))
    with pytest.raises(DomainError) as exc:
        curve.fit_artifact(thin)
    assert exc.value.status == 409


def test_gate_decision_accepts_equal_and_rejects_regression():
    # Equal metrics pass both gates (MAE not up, coverage not down).
    assert gate_decision(1.0, 0.8, 1.0, 0.8) == (True, True)
    # Small improvements pass.
    assert gate_decision(0.9, 0.85, 1.0, 0.8) == (True, True)
    # MAE rises -> reject.
    assert gate_decision(1.1, 0.9, 1.0, 0.8) == (False, True)
    # Coverage falls -> reject.
    assert gate_decision(0.9, 0.7, 1.0, 0.8) == (True, False)
    # Both regress.
    assert gate_decision(1.1, 0.7, 1.0, 0.8) == (False, False)
