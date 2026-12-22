CREATE TABLE series (
    series_id   serial PRIMARY KEY,
    name        text NOT NULL UNIQUE,
    description text,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE observation (
    series_id  integer NOT NULL REFERENCES series ON DELETE CASCADE,
    ts         timestamp NOT NULL,
    value      double precision,
    is_anomaly boolean,
    PRIMARY KEY (series_id, ts)
);

CREATE TABLE detection_run (
    run_id      serial PRIMARY KEY,
    series_id   integer NOT NULL REFERENCES series ON DELETE CASCADE,
    method      text NOT NULL CHECK (method IN ('ma', 'zscore', 'ewma')),
    params      jsonb NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    duration_ms numeric
);

CREATE TABLE detection_result (
    run_id     integer NOT NULL REFERENCES detection_run ON DELETE CASCADE,
    ts         timestamp NOT NULL,
    baseline   double precision,
    score      double precision,
    is_anomaly boolean,
    PRIMARY KEY (run_id, ts)
);
