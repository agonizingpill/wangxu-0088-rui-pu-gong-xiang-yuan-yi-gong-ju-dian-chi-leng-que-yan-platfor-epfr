"""Run cooling curve regression and model calibration on durable worker jobs."""
from core.errors import DomainError
from domain.evaluations import evaluate
from domain.models import run_calibration


def run(conn, kind, payload):
    if kind == "fit_rest":
        return evaluate(conn, payload["code"], payload["model_id"])
    if kind == "calibrate_model":
        # run_calibration owns the failed/rejected bookkeeping; raising here would
        # roll back that status change inside the worker's transaction.
        decided = run_calibration(conn, payload["model_id"])
        # Job results must be JSON-safe; the full model row carries timestamps.
        return {
            "id": decided["id"],
            "version": decided["version"],
            "status": decided["status"],
            "decision_reason": decided["decision_reason"],
        }
    raise DomainError(422, "Unknown cooling model task")
