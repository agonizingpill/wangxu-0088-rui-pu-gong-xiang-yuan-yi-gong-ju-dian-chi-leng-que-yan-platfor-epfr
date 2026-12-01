from datetime import datetime, timedelta, timezone
from math import exp
from random import Random

import tests.env_setup  # noqa: F401
from tests.conftest import drain_jobs

TICKS = (0, 5, 10, 15, 20, 30, 45)


def add_curves(client, headers, prefix, count, *, noise=0.005, corrupt=False,
               rate=0.075, seed=2026):
    """Insert whole curves from one cooling regime (ambient/rise/decay families)."""
    rng = Random(seed + sum(ord(ch) for ch in prefix))
    codes = [f"{prefix}-{index:02d}" for index in range(1, count + 1)]
    profiles = [
        (rng.uniform(18, 27), rng.uniform(11, 23)) for _ in range(count)
    ]
    points_by_curve = {}
    for code, (ambient, rise) in zip(codes, profiles):
        points = []
        for tick in TICKS:
            ratio = exp(-tick * rate)
            ratio += rng.uniform(0.2, 0.35) if corrupt else rng.uniform(-noise, noise)
            points.append({
                "minute_mark": tick,
                "ambient_c": round(ambient, 4),
                "start_rise": round(rise, 4),
                "remaining_ratio": round(min(1.0, max(0.0, ratio)), 6),
            })
        points_by_curve[code] = points
    for code, points in points_by_curve.items():
        response = client.post(
            "/reference-curves",
            json={"curve_code": code, "points": points},
            headers=headers,
        )
        assert response.status_code == 201, response.text
    return codes


def add_curve(client, headers, code, **kwargs):
    return add_curves(client, headers, code, 1, **kwargs)[0]


def test_bootstrap_baseline_and_catalog(client, auth):
    active = client.get("/cooling-models/active", headers=auth["viewer"]).json()
    assert active["version"] == "v1"
    assert active["status"] == "active"
    assert len(active["training_curves"]) == 18
    assert active["artifact"]["training_row_count"] == 126

    catalog = client.get("/cooling-models", headers=auth["viewer"]).json()
    assert [row["version"] for row in catalog] == ["v1"]
    # Artifacts stay out of the list view.
    assert "artifact" not in catalog[0]

    curves = client.get("/reference-curves", headers=auth["viewer"]).json()
    assert len(curves) == 18
    assert curves[0]["point_rows"] == 7


def test_viewer_cannot_submit_calibration(client, auth):
    response = client.post(
        "/cooling-models/calibrations",
        json={"training_curves": ["COOL-00"]},
        headers=auth["viewer"],
    )
    assert response.status_code == 403


def test_calibration_requires_whole_curves_unused_by_both_models(client, auth):
    add_curves(client, auth["operator"], "HOLD", 2)

    # Overlap with the active model's training curves is rejected.
    overlap = client.post(
        "/cooling-models/calibrations",
        json={"training_curves": ["COOL-00", "HOLD-01"]},
        headers=auth["operator"],
    )
    assert overlap.status_code == 409
    assert "active model never trained" in overlap.json()["detail"]

    # Both untouched curves consumed by training leaves no two-model holdout set.
    no_holdout = client.post(
        "/cooling-models/calibrations",
        json={"training_curves": ["HOLD-01", "HOLD-02"]},
        headers=auth["operator"],
    )
    assert no_holdout.status_code == 409

    # Unknown curve code.
    missing = client.post(
        "/cooling-models/calibrations",
        json={"training_curves": ["NOPE-01", "HOLD-01"]},
        headers=auth["operator"],
    )
    assert missing.status_code == 404

    # Duplicate entries.
    duplicate = client.post(
        "/cooling-models/calibrations",
        json={"training_curves": ["HOLD-01", "HOLD-01"]},
        headers=auth["operator"],
    )
    assert duplicate.status_code == 422


def test_successful_calibration_activates_and_supersedes(client, auth):
    # New sampling regime (faster decay) that the v1 baseline never saw.
    training = add_curves(client, auth["operator"], "TRAIN", 6, rate=0.10)
    add_curves(client, auth["operator"], "HOLD", 2, rate=0.10)

    submitted = client.post(
        "/cooling-models/calibrations",
        json={"training_curves": training},
        headers=auth["operator"],
    )
    assert submitted.status_code == 202
    body = submitted.json()
    job_id = body["job"]["id"]
    candidate_id = body["model"]["id"]
    assert body["model"]["status"] == "calibrating"
    assert body["model"]["baseline_model_id"] == 1
    assert set(body["model"]["holdout_curves"]) == {"HOLD-01", "HOLD-02"}

    drained = drain_jobs("calibrate_model")
    assert drained == 1
    job = client.get(f"/jobs/{job_id}", headers=auth["viewer"]).json()
    assert job["status"] == "succeeded"

    candidate = next(
        row for row in client.get("/cooling-models", headers=auth["viewer"]).json()
        if row["id"] == candidate_id
    )
    assert candidate["status"] == "active"
    metrics = candidate["metrics"]
    assert metrics["endpoint_mae_c"] <= metrics["baseline_endpoint_mae_c"]
    assert metrics["interval_coverage"] >= metrics["baseline_interval_coverage"]

    active = client.get("/cooling-models/active", headers=auth["viewer"]).json()
    assert active["id"] == candidate_id
    catalog = client.get("/cooling-models", headers=auth["viewer"]).json()
    by_status = {row["version"]: row["status"] for row in catalog}
    assert by_status["v1"] == "rejected"


def test_failed_gate_keeps_active_model_unchanged_and_allows_retry(client, auth):
    add_curves(client, auth["operator"], "HOLD", 2, rate=0.10)
    # Corrupted training curves produce a biased candidate that fails the gates.
    bad_training = add_curves(
        client, auth["operator"], "BAD", 6, corrupt=True, rate=0.10
    )

    submitted = client.post(
        "/cooling-models/calibrations",
        json={"training_curves": bad_training},
        headers=auth["operator"],
    ).json()
    drain_jobs("calibrate_model")
    candidate_id = submitted["model"]["id"]
    candidate = client.get("/cooling-models", headers=auth["viewer"]).json()
    bad = next(row for row in candidate if row["id"] == candidate_id)
    assert bad["status"] == "rejected"
    assert "gates failed" in bad["decision_reason"]
    active = client.get("/cooling-models/active", headers=auth["viewer"]).json()
    assert active["version"] == "v1"

    # Retry with the original samples: same curve set, a fresh calibration row.
    retried = client.post(
        f"/cooling-models/{candidate_id}/retry", headers=auth["operator"]
    )
    assert retried.status_code == 202
    retry_model = retried.json()["model"]
    assert retry_model["id"] != candidate_id
    assert retry_model["training_curves"] == bad["training_curves"]
    drain_jobs("calibrate_model")
    still = client.get("/cooling-models/active", headers=auth["viewer"]).json()
    assert still["version"] == "v1"


def test_earlier_submission_cannot_overwrite_newer_activated_batch(client, auth):
    first_training = add_curves(client, auth["operator"], "TRAIN-A", 6, rate=0.10)
    second_training = add_curves(client, auth["operator"], "TRAIN-B", 6, rate=0.10)
    add_curves(client, auth["operator"], "HOLD", 2, rate=0.10)

    # Two people submit calibrations; both are still "calibrating" (queued jobs).
    first = client.post(
        "/cooling-models/calibrations",
        json={"training_curves": first_training},
        headers=auth["operator"],
    ).json()
    second = client.post(
        "/cooling-models/calibrations",
        json={"training_curves": second_training},
        headers=auth["operator"],
    ).json()
    assert first["model"]["id"] < second["model"]["id"]

    # The later-submitted batch finishes first and becomes active.
    from domain import tasks
    from core.db import transaction

    with transaction() as conn:
        tasks.run(conn, "calibrate_model", {"model_id": second["model"]["id"]})
    # Now the earlier batch finishes: it must not overwrite the newer active model.
    with transaction() as conn:
        tasks.run(conn, "calibrate_model", {"model_id": first["model"]["id"]})

    catalog = {row["id"]: row for row in
               client.get("/cooling-models", headers=auth["viewer"]).json()}
    assert catalog[second["model"]["id"]]["status"] == "active"
    assert catalog[first["model"]["id"]]["status"] == "rejected"
    assert "cannot overwrite" in catalog[first["model"]["id"]]["decision_reason"]
    # v1 was superseded exactly once, by the second batch.
    assert catalog[1]["status"] == "rejected"
    active = client.get("/cooling-models/active", headers=auth["viewer"]).json()
    assert active["id"] == second["model"]["id"]


def _create_sweep(client, auth, code="SWEEP-01"):
    now = datetime.now(timezone.utc)
    client.post(
        "/packs/PACK-MINT/cycles",
        json={
            "code": "CYCLE-01",
            "charge_ref": "CHG-0001",
            "discharge_ref": "DSG-0001",
            "charged_at": (now - timedelta(hours=2)).isoformat(),
            "unloaded_at": (now - timedelta(minutes=50)).isoformat(),
        },
        headers=auth["operator"],
    )
    return client.post(
        "/cycles/CYCLE-01/rest-sweeps",
        json={
            "code": code,
            "ambient_c": 22.0,
            "trace_ref": "TRACE-0001",
            "no_load": True,
            "samples": [
                {"minute": 0, "measured_c": 38.0},
                {"minute": 15, "measured_c": 32.0},
                {"minute": 30, "measured_c": 29.0},
                {"minute": 45, "measured_c": 27.5},
            ],
        },
        headers=auth["operator"],
    )


def test_range_job_pins_model_version_at_queue_time(client, auth):
    training = add_curves(client, auth["operator"], "TRAIN", 6, rate=0.10)
    add_curves(client, auth["operator"], "HOLD", 2, rate=0.10)

    created = _create_sweep(client, auth)
    assert created.status_code == 201, created.text

    # Queue the range job while v1 is active; leave it waiting in the queue.
    queued = client.post("/rest-sweeps/SWEEP-01/range", headers=auth["operator"])
    assert queued.status_code == 202
    jobs_before = queued.json()["job"]

    # Activate v2 while the temperature-drop job is still queued.
    client.post(
        "/cooling-models/calibrations",
        json={"training_curves": training},
        headers=auth["operator"],
    )
    drain_jobs("calibrate_model")  # only the calibration job runs first
    active = client.get("/cooling-models/active", headers=auth["viewer"]).json()
    assert active["version"] != "v1"

    # Now the queued range job runs and must still use v1.
    drain_jobs("fit_rest")
    fitted = client.get("/rest-sweeps/SWEEP-01/range", headers=auth["viewer"]).json()
    assert fitted["model_version"] == "v1"
    assert fitted["metrics"]["model_version"] == "v1"
    job = client.get(f"/jobs/{jobs_before['id']}", headers=auth["viewer"]).json()
    assert job["payload"]["model_id"] == 1
    assert job["status"] == "succeeded"


def test_range_result_reports_model_version_for_verification(client, auth):
    created = _create_sweep(client, auth, code="SWEEP-02")
    assert created.status_code == 201, created.text
    client.post("/rest-sweeps/SWEEP-02/range", headers=auth["operator"])
    drain_jobs()
    fitted = client.get("/rest-sweeps/SWEEP-02/range", headers=auth["viewer"]).json()
    assert fitted["model_version"] == "v1"
    assert fitted["training_digest"] == (
        client.get("/cooling-models/active", headers=auth["viewer"]).json()["training_digest"]
    )


def test_failed_calibration_can_retry_with_original_samples(client, auth):
    # Only two curves (14 rows) cannot satisfy the 40-row training minimum.
    add_curves(client, auth["operator"], "THIN", 2, rate=0.10)
    add_curves(client, auth["operator"], "HOLD", 2, rate=0.10)
    submitted = client.post(
        "/cooling-models/calibrations",
        json={"training_curves": ["THIN-01", "THIN-02"]},
        headers=auth["operator"],
    ).json()
    model_id = submitted["model"]["id"]
    drain_jobs("calibrate_model")

    catalog = {row["id"]: row for row in
               client.get("/cooling-models", headers=auth["viewer"]).json()}
    failed = catalog[model_id]
    assert failed["status"] == "failed"
    # A failed calibration legitimately has no trained digest (CHECK constraint).
    from core.db import transaction

    with transaction() as conn:
        digest = conn.execute(
            "SELECT training_digest FROM cooling_models WHERE id=%s", (model_id,)
        ).fetchone()["training_digest"]
    assert digest is None
    # The job ran to completion; its outcome is recorded on the model row.
    job = client.get(f"/jobs/{submitted['job']['id']}", headers=auth["viewer"]).json()
    assert job["status"] == "succeeded"
    assert job["result"]["status"] == "failed"
    # Cooling work is unaffected while a calibration is failed.
    created = _create_sweep(client, auth, code="SWEEP-FAIL")
    assert created.status_code == 201
    client.post("/rest-sweeps/SWEEP-FAIL/range", headers=auth["operator"])
    assert drain_jobs("fit_rest") == 1
    fitted = client.get("/rest-sweeps/SWEEP-FAIL/range", headers=auth["viewer"]).json()
    assert fitted["model_version"] == "v1"

    # Retry reuses the exact original sample set in a fresh calibration row.
    retried = client.post(
        f"/cooling-models/{model_id}/retry", headers=auth["operator"]
    ).json()
    assert retried["model"]["training_curves"] == failed["training_curves"]
    assert retried["model"]["id"] != model_id


def test_reference_curve_must_be_whole_and_ordered(client, auth):
    bad = client.post(
        "/reference-curves",
        json={
            "curve_code": "BROKEN-1",
            "points": [
                {"minute_mark": 5, "ambient_c": 20.0, "start_rise": 12.0, "remaining_ratio": 0.9},
                {"minute_mark": 10, "ambient_c": 20.0, "start_rise": 12.0, "remaining_ratio": 0.8},
                {"minute_mark": 15, "ambient_c": 20.0, "start_rise": 12.0, "remaining_ratio": 0.7},
                {"minute_mark": 20, "ambient_c": 20.0, "start_rise": 12.0, "remaining_ratio": 0.6},
            ],
        },
        headers=auth["operator"],
    )
    assert bad.status_code == 422
