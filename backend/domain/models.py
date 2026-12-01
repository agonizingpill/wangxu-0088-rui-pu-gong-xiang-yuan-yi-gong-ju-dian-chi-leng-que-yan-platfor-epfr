"""Versioned cooling models, whole-curve calibration samples, and activation gates.

Calibration swaps training samples using *whole* reference curves. A candidate is
only activated when, on curves used by neither the active model nor the candidate,
its endpoint mean absolute error does not rise and its interval coverage does not
fall. Two submissions racing each other are decided independently: an earlier
submission that finishes later can never replace a newer model already activated.
"""
from pydantic import BaseModel, Field, field_validator
from psycopg.types.json import Jsonb

from core.errors import DomainError
from core.jobs import enqueue
from domain import curve
from domain.stock import Ref

# Serializes every calibration decision so activation order follows commit order.
CALIBRATION_LOCK = 884302
MIN_TRAINING_CURVES = 2
MIN_HOLDOUT_CURVES = 2
CALIBRATING = "calibrating"
ACTIVE = "active"
REJECTED = "rejected"
FAILED = "failed"


class CalibrationForm(BaseModel):
    training_curves: list[Ref] = Field(min_length=MIN_TRAINING_CURVES)

    @field_validator("training_curves")
    @classmethod
    def distinct(cls, values):
        if len(set(values)) != len(values):
            raise ValueError("Each reference curve can be listed only once")
        return values


class ReferencePoint(BaseModel):
    minute_mark: int = Field(ge=0, le=240)
    ambient_c: float = Field(ge=5, le=45)
    start_rise: float = Field(gt=0, le=60)
    remaining_ratio: float = Field(ge=0, le=1)


class ReferenceCurveForm(BaseModel):
    curve_code: Ref
    points: list[ReferencePoint] = Field(min_length=4, max_length=30)

    @field_validator("points")
    @classmethod
    def ordered(cls, points):
        marks = [point.minute_mark for point in points]
        if marks[0] != 0 or any(b <= a for a, b in zip(marks, marks[1:])):
            raise ValueError("Reference points start at minute zero and keep ordered times")
        return points


def get_model(conn, model_id: int, *, lock=False):
    row = conn.execute(
        "SELECT * FROM cooling_models WHERE id=%s" + (" FOR UPDATE" if lock else ""),
        (model_id,),
    ).fetchone()
    if row is None:
        raise DomainError(404, "Cooling model version not found")
    return row


def active_model(conn, *, lock=False):
    row = conn.execute(
        "SELECT * FROM cooling_models WHERE status='active'"
        + (" FOR UPDATE" if lock else "")
    ).fetchone()
    if row is None:
        raise DomainError(409, "No active cooling model is available")
    return row


def list_catalog(conn):
    return conn.execute(
        "SELECT id, version, status, training_curves, holdout_curves, metrics, "
        "decision_reason, created_by, created_at, decided_at "
        "FROM cooling_models ORDER BY id"
    ).fetchall()


def reference_curves(conn):
    return conn.execute(
        "SELECT curve_code, count(*) AS point_rows, min(minute_mark) AS starts_at, "
        "max(minute_mark) AS ends_at, jsonb_agg(code ORDER BY minute_mark) AS row_codes "
        "FROM rest_history GROUP BY curve_code ORDER BY curve_code"
    ).fetchall()


def _curve_rows(conn, curve_codes):
    if not curve_codes:
        return []
    return conn.execute(
        "SELECT * FROM rest_history WHERE curve_code = ANY(%s) ORDER BY code",
        (list(curve_codes),),
    ).fetchall()


def _known_curves(conn):
    return {
        row["curve_code"]
        for row in conn.execute("SELECT DISTINCT curve_code FROM rest_history")
    }


def submit_calibration(conn, form, actor):
    known = _known_curves(conn)
    requested = form.training_curves
    unknown = sorted(set(requested) - known)
    if unknown:
        raise DomainError(404, f"Unknown reference curve: {', '.join(unknown)}")
    incumbent = active_model(conn)
    overlap = sorted(set(requested) & set(incumbent["training_curves"]))
    if overlap:
        raise DomainError(
            409,
            "Training swap needs curves the active model never trained on: "
            + ", ".join(overlap),
        )
    holdout = sorted(
        known - set(requested) - set(incumbent["training_curves"])
    )
    if len(holdout) < MIN_HOLDOUT_CURVES:
        raise DomainError(
            409,
            f"At least {MIN_HOLDOUT_CURVES} whole reference curves unused by both "
            "models are required to compare them",
        )
    # Insert first so the identity value can compose a human-readable version.
    row = conn.execute(
        "INSERT INTO cooling_models(version,status,baseline_model_id,"
        "training_curves,holdout_curves,created_by) "
        "VALUES (%s,%s,%s,%s,%s,%s) RETURNING *",
        ("pending", CALIBRATING, incumbent["id"], list(requested), holdout, actor),
    ).fetchone()
    row = conn.execute(
        "UPDATE cooling_models SET version=%s WHERE id=%s RETURNING *",
        (f"v{row['id']}", row["id"]),
    ).fetchone()
    job = enqueue(conn, "calibrate_model", {"model_id": row["id"]})
    return {"model": row, "job": job}


def _gate_metrics(conn, artifact, holdout_codes):
    """Endpoint MAE (Celsius) and interval coverage over untouched holdout curves."""
    rows = _curve_rows(conn, holdout_codes)
    grouped: dict[str, list] = {}
    for row in rows:
        grouped.setdefault(row["curve_code"], []).append(row)
    endpoint_errors, covered, total = [], 0, 0
    per_curve = {}
    for code, curve_rows in grouped.items():
        curve_rows.sort(key=lambda item: item["minute_mark"])
        start = curve_rows[0]
        increase = start["start_rise"]
        ambient = start["ambient_c"]
        for item in curve_rows:
            center, lower, upper = curve.predict_range(
                artifact, item["minute_mark"], ambient, increase
            )
            observed = ambient + increase * item["remaining_ratio"]
            total += 1
            if lower <= observed <= upper:
                covered += 1
        endpoint = curve_rows[-1]
        center, _lower, _upper = curve.predict_range(
            artifact, endpoint["minute_mark"], ambient, increase
        )
        observed_end = ambient + increase * endpoint["remaining_ratio"]
        endpoint_errors.append(abs(center - observed_end))
        per_curve[code] = {
            "landmarks": len(curve_rows),
            "endpoint_observed_c": observed_end,
            "endpoint_predicted_c": center,
        }
    return {
        "holdout_curves": list(sorted(grouped)),
        "endpoint_mae_c": sum(endpoint_errors) / len(endpoint_errors),
        "interval_coverage": covered / total,
        "holdout_landmarks": total,
        "per_curve": per_curve,
    }


def gate_decision(candidate_mae, candidate_coverage, baseline_mae, baseline_coverage):
    """Pure acceptance rule: endpoint MAE must not rise, coverage must not fall."""
    passes_mae = candidate_mae <= baseline_mae
    passes_coverage = candidate_coverage >= baseline_coverage
    return passes_mae, passes_coverage


def _activate(conn, candidate, artifact, digest, metrics, reason):
    # Retire the incumbent first: a partial unique index allows only one active row.
    conn.execute(
        "UPDATE cooling_models SET status=%s, decision_reason=%s, decided_at=now() "
        "WHERE status='active' AND id<>%s",
        (REJECTED, "Superseded by a newer activated cooling model", candidate["id"]),
    )
    conn.execute(
        "UPDATE cooling_models SET status='active', artifact=%s, training_digest=%s, "
        "metrics=%s, decision_reason=%s, decided_at=now() WHERE id=%s",
        (Jsonb(artifact), digest, Jsonb(metrics), reason, candidate["id"]),
    )


def run_calibration(conn, model_id):
    # The advisory lock makes activation order equal to decision commit order.
    conn.execute("SELECT pg_advisory_xact_lock(%s)", (CALIBRATION_LOCK,))
    candidate = get_model(conn, model_id, lock=True)
    if candidate["status"] != CALIBRATING:
        return get_model(conn, model_id)
    incumbent = active_model(conn, lock=True)
    try:
        # Training failures roll back to this savepoint so the failed status below
        # can persist in the same worker transaction.
        with conn.transaction():
            training_rows = _curve_rows(conn, candidate["training_curves"])
            artifact, digest, _details = curve.fit_artifact(training_rows)
            metrics = _gate_metrics(conn, artifact, candidate["holdout_curves"])
    except DomainError as exc:
        mark_failed(
            conn, model_id,
            f"Calibration training failed; retry with the original samples ({exc.detail})",
        )
        return get_model(conn, model_id)
    baseline = get_model(conn, candidate["baseline_model_id"])
    baseline_metrics = baseline["metrics"] or {}
    baseline_mae = baseline_metrics.get("endpoint_mae_c")
    baseline_coverage = baseline_metrics.get("interval_coverage")
    if baseline_mae is None or baseline_coverage is None:
        # The baseline predates gate accounting: score it on the same holdout set.
        baseline_metrics = _gate_metrics(
            conn, baseline["artifact"], candidate["holdout_curves"]
        )
        baseline_mae = baseline_metrics["endpoint_mae_c"]
        baseline_coverage = baseline_metrics["interval_coverage"]
    candidate_mae = metrics["endpoint_mae_c"]
    candidate_coverage = metrics["interval_coverage"]
    metrics["baseline_model_id"] = baseline["id"]
    metrics["baseline_version"] = baseline["version"]
    metrics["baseline_endpoint_mae_c"] = baseline_mae
    metrics["baseline_interval_coverage"] = baseline_coverage
    passes_mae, passes_coverage = gate_decision(
        candidate_mae, candidate_coverage, baseline_mae, baseline_coverage
    )
    # A newer batch already activated after this submission: the earlier batch
    # can never overwrite it, regardless of when its worker finishes.
    if incumbent["id"] != baseline["id"]:
        reason = (
            f"A newer cooling model ({incumbent['version']}) was activated after "
            "this submission; the earlier batch cannot overwrite it"
        )
        status = REJECTED
    elif passes_mae and passes_coverage:
        reason = (
            f"Gates passed on {len(metrics['holdout_curves'])} holdout curves: "
            f"endpoint MAE {candidate_mae:.4f}<={baseline_mae:.4f}, "
            f"coverage {candidate_coverage:.4f}>={baseline_coverage:.4f}"
        )
        status = ACTIVE
    else:
        failures = []
        if not passes_mae:
            failures.append(f"endpoint MAE {candidate_mae:.4f}>{baseline_mae:.4f}")
        if not passes_coverage:
            failures.append(f"coverage {candidate_coverage:.4f}<{baseline_coverage:.4f}")
        reason = "Calibration gates failed: " + "; ".join(failures)
        status = REJECTED
    if status == ACTIVE:
        _activate(conn, candidate, artifact, digest, metrics, reason)
    else:
        conn.execute(
            "UPDATE cooling_models SET status=%s, artifact=%s, training_digest=%s, "
            "metrics=%s, decision_reason=%s, decided_at=now() WHERE id=%s",
            (status, Jsonb(artifact), digest, Jsonb(metrics), reason, model_id),
        )
    return get_model(conn, model_id)


def mark_failed(conn, model_id, reason):
    conn.execute(
        "UPDATE cooling_models SET status=%s, decision_reason=%s, decided_at=now() "
        "WHERE id=%s AND status=%s",
        (FAILED, reason, model_id, CALIBRATING),
    )


def retry_calibration(conn, model_id, actor):
    source = get_model(conn, model_id)
    if source["status"] not in (FAILED, REJECTED):
        raise DomainError(409, "Only failed or rejected calibrations can be retried")
    form = CalibrationForm(training_curves=list(source["training_curves"]))
    return submit_calibration(conn, form, actor)


def add_reference_curve(conn, form: ReferenceCurveForm):
    known = _known_curves(conn)
    if form.curve_code in known:
        raise DomainError(409, "Reference curve code already exists")
    rows = [
        (
            f"{form.curve_code}-{point.minute_mark:03d}",
            form.curve_code,
            point.minute_mark,
            point.ambient_c,
            point.start_rise,
            point.remaining_ratio,
        )
        for point in form.points
    ]
    with conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO rest_history(code,curve_code,minute_mark,ambient_c,"
            "start_rise,remaining_ratio) VALUES (%s,%s,%s,%s,%s,%s)",
            rows,
        )
    return conn.execute(
        "SELECT curve_code, count(*) AS point_rows, min(minute_mark) AS starts_at, "
        "max(minute_mark) AS ends_at FROM rest_history WHERE curve_code=%s "
        "GROUP BY curve_code",
        (form.curve_code,),
    ).fetchone()


def ensure_baseline(conn):
    """Register the model trained on every seeded reference curve as v1.

    Idempotent and equivalent to the pre-versioning fit, so existing
    ``fitted_rests.training_digest`` values keep matching the active version.
    """
    existing = conn.execute("SELECT 1 FROM cooling_models LIMIT 1").fetchone()
    if existing is not None:
        return None
    rows = conn.execute("SELECT * FROM rest_history ORDER BY code").fetchall()
    if len(rows) < curve.MIN_TRAINING_ROWS:
        return None
    artifact, digest, details = curve.fit_artifact(rows)
    training_curves = sorted({row["curve_code"] for row in rows})
    return conn.execute(
        "INSERT INTO cooling_models(version,status,training_curves,holdout_curves,"
        "training_digest,artifact,metrics,decision_reason,created_by,decided_at) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,now()) RETURNING *",
        (
            "v1", ACTIVE, training_curves, [], digest, Jsonb(artifact),
            Jsonb({"note": "Baseline model fitted on every seeded reference curve"}),
            "Baseline activation on first provisioning", "admin",
        ),
    ).fetchone()
