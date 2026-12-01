-- Whole reference curves and versioned cooling models.

ALTER TABLE rest_history ADD COLUMN curve_code text NOT NULL DEFAULT '';
UPDATE rest_history SET curve_code = substring(code FROM '^[A-Z]+-[0-9]+') WHERE curve_code = '';
ALTER TABLE rest_history ALTER COLUMN curve_code DROP DEFAULT;
ALTER TABLE rest_history ADD CONSTRAINT rest_history_curve_present CHECK (length(curve_code) BETWEEN 3 AND 35);
CREATE INDEX rest_history_curves ON rest_history(curve_code, minute_mark);

CREATE TABLE cooling_models (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    version text NOT NULL UNIQUE,
    status text NOT NULL CHECK (status IN ('calibrating', 'active', 'rejected', 'failed')),
    baseline_model_id bigint REFERENCES cooling_models(id),
    training_curves text[] NOT NULL DEFAULT '{}',
    holdout_curves text[] NOT NULL DEFAULT '{}',
    training_digest text CHECK (status IN ('calibrating', 'failed') OR length(training_digest) = 64),
    artifact jsonb,
    metrics jsonb,
    decision_reason text,
    created_by text NOT NULL REFERENCES users(username),
    created_at timestamptz NOT NULL DEFAULT now(),
    decided_at timestamptz
);
CREATE UNIQUE INDEX cooling_models_one_active ON cooling_models((1)) WHERE status = 'active';

ALTER TABLE fitted_rests ADD COLUMN model_id bigint REFERENCES cooling_models(id);
UPDATE fitted_rests f SET model_id = m.id
FROM cooling_models m
WHERE f.training_digest = m.training_digest AND m.status = 'active';
