"""Expose reference curves, calibration submissions, and the model catalog."""
from fastapi import APIRouter, Depends

from core.access import allow
from core.db import transaction
from domain import models

router = APIRouter(tags=["Cooling model versions"])


@router.get("/cooling-models")
def catalog(_actor=Depends(allow())):
    with transaction() as conn:
        return models.list_catalog(conn)


@router.get("/cooling-models/active")
def current(_actor=Depends(allow())):
    with transaction() as conn:
        return models.active_model(conn)


@router.get("/reference-curves")
def curves(_actor=Depends(allow())):
    with transaction() as conn:
        return models.reference_curves(conn)


@router.post("/reference-curves", status_code=201)
def add_curve(form: models.ReferenceCurveForm, _actor=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return models.add_reference_curve(conn, form)


@router.post("/cooling-models/calibrations", status_code=202)
def calibrate(form: models.CalibrationForm, actor=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return models.submit_calibration(conn, form, actor["username"])


@router.post("/cooling-models/{model_id}/retry", status_code=202)
def retry_calibration(model_id: int, actor=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return models.retry_calibration(conn, model_id, actor["username"])
