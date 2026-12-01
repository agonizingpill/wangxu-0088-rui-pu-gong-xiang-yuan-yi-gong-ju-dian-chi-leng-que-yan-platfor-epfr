"""Build and store the fitted envelope for one physical rest sweep.

The cooling model version is pinned when the range job is queued: even if a newer
model is activated while the job waits, the calculation still runs on the version
that was current at submission time.
"""
from psycopg.types.json import Jsonb

from core.errors import DomainError
from core.jobs import enqueue
from domain import curve
from domain.models import active_model, get_model
from domain.stock import pack
from domain.sweeps import cycle, sweep


def result(conn, code, *, required=True):
    row = conn.execute(
        "SELECT f.*, m.version AS model_version FROM fitted_rests f "
        "LEFT JOIN cooling_models m ON m.id=f.model_id WHERE f.sweep_code=%s",
        (code,),
    ).fetchone()
    if required and row is None:
        raise DomainError(409, "Actual rest sweep still needs an evaluated range")
    return row


def queue(conn, code):
    sweep(conn, code)
    model = active_model(conn)
    return enqueue(
        conn, "fit_rest", {"code": code, "model_id": model["id"]}
    )


def evaluate(conn, code, model_id):
    measurements = sweep(conn, code)
    source = cycle(conn, measurements["log_code"])
    pack(conn, source["pack_code"], lock=True)
    prior = result(conn, code, required=False)
    if prior is not None:
        return prior
    if not measurements["no_load"]:
        raise DomainError(409, "Only witnessed no-load traces can establish a cooling range")
    model = get_model(conn, model_id)
    artifact = model["artifact"]
    if artifact is None:
        raise DomainError(409, f"Model {model['version']} has no trained artifact")
    ambient = measurements["ambient_c"]
    increase = measurements["samples"][0]["measured_c"] - ambient
    minutes = measurements["samples"][-1]["minute"]
    center, lower, upper = curve.predict_range(artifact, minutes, ambient, increase)
    ratio = curve.predict_ratio(artifact, minutes, ambient, increase)
    details = {
        "reference_rows": artifact["training_row_count"],
        "basis_columns": len(artifact["model_coef"]),
        "sampled_minutes": minutes,
        "normalized_residual_p90": artifact["residual_p90"],
        "expected_ratio": ratio,
        "model_version": model["version"],
        "model_id": model["id"],
    }
    actual = measurements["samples"][-1]["measured_c"]
    return conn.execute(
        "INSERT INTO fitted_rests(sweep_code,expected_c,lower_c,upper_c,observed_c,"
        "metrics,training_digest,model_id) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *",
        (code, center, lower, upper, actual, Jsonb(details),
         model["training_digest"], model["id"]),
    ).fetchone()
