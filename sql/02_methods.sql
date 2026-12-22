CREATE FUNCTION detect_ma(p_series integer, p_w integer, p_delta double precision)
RETURNS TABLE (ts timestamp, value double precision, true_anomaly boolean,
               baseline double precision, score double precision, is_anomaly boolean)
LANGUAGE sql STABLE AS $$
    WITH hist AS (
        SELECT o.ts,
               AVG(o.value)   OVER w AS mu,
               COUNT(o.value) OVER w AS n
        FROM observation o
        WHERE o.series_id = p_series
          AND o.value IS NOT NULL
        WINDOW w AS (ORDER BY o.ts ROWS BETWEEN p_w PRECEDING AND 1 PRECEDING)
    )
    SELECT o.ts, o.value, o.is_anomaly,
           h.mu,
           abs(o.value - h.mu),
           CASE WHEN h.n = p_w
                THEN abs(o.value - h.mu) > p_delta END
    FROM observation o
    LEFT JOIN hist h ON h.ts = o.ts
    WHERE o.series_id = p_series
    ORDER BY o.ts;
$$;

CREATE FUNCTION detect_zscore(p_series integer, p_w integer, p_k double precision)
RETURNS TABLE (ts timestamp, value double precision, true_anomaly boolean,
               baseline double precision, score double precision, is_anomaly boolean)
LANGUAGE sql STABLE AS $$
    WITH hist AS (
        SELECT o.ts,
               AVG(o.value)         OVER w AS mu,
               STDDEV_SAMP(o.value) OVER w AS s,
               COUNT(o.value)       OVER w AS n
        FROM observation o
        WHERE o.series_id = p_series
          AND o.value IS NOT NULL
        WINDOW w AS (ORDER BY o.ts ROWS BETWEEN p_w PRECEDING AND 1 PRECEDING)
    )
    SELECT o.ts, o.value, o.is_anomaly,
           h.mu,
           (o.value - h.mu) / NULLIF(h.s, 0),
           CASE WHEN h.n IS NULL OR h.n < p_w THEN NULL
                WHEN h.s = 0 THEN o.value <> h.mu
                ELSE abs(o.value - h.mu) / h.s > p_k END
    FROM observation o
    LEFT JOIN hist h ON h.ts = o.ts
    WHERE o.series_id = p_series
    ORDER BY o.ts;
$$;

CREATE OR REPLACE FUNCTION detect_ewma(p_series integer, p_alpha double precision,
                            p_h double precision, p_warmup integer DEFAULT 20)
RETURNS TABLE (ts timestamp, value double precision, true_anomaly boolean,
               baseline double precision, score double precision, is_anomaly boolean)
LANGUAGE sql STABLE AS $$
    WITH RECURSIVE
    warm AS (
        SELECT o.ts, o.value, o.is_anomaly
        FROM observation o
        WHERE o.series_id = p_series
        ORDER BY o.ts
        LIMIT p_warmup
    ),
    ew (ts, value, is_anomaly, s_prev, s) AS (
        (SELECT ts, value, is_anomaly,
                NULL::double precision,
                (SELECT AVG(value) FROM warm)
         FROM warm
         ORDER BY ts DESC
         LIMIT 1)
      UNION ALL
        SELECT nx.ts, nx.value, nx.is_anomaly,
               e.s,
               CASE WHEN nx.value IS NULL THEN e.s
                    ELSE p_alpha * nx.value + (1 - p_alpha) * e.s END
        FROM ew e
        CROSS JOIN LATERAL (
            SELECT o.ts, o.value, o.is_anomaly
            FROM observation o
            WHERE o.series_id = p_series AND o.ts > e.ts
            ORDER BY o.ts
            LIMIT 1
        ) nx
    )
    SELECT ts, value, is_anomaly, NULL::double precision, NULL::double precision, NULL::boolean
    FROM warm
    UNION ALL
    SELECT ts, value, is_anomaly,
           s_prev,
           abs(value - s_prev),
           CASE WHEN value IS NOT NULL THEN abs(value - s_prev) > p_h END
    FROM ew

    WHERE ts > (SELECT max(ts) FROM warm)
    ORDER BY ts;
$$;

CREATE FUNCTION detect(p_series integer, p_method text, p_w integer,
                       p_threshold double precision, p_alpha double precision DEFAULT 0.3)
RETURNS TABLE (ts timestamp, value double precision, true_anomaly boolean,
               baseline double precision, score double precision, is_anomaly boolean)
LANGUAGE plpgsql STABLE AS $$
BEGIN
    IF p_method = 'ma' THEN
        RETURN QUERY SELECT * FROM detect_ma(p_series, p_w, p_threshold);
    ELSIF p_method = 'zscore' THEN
        RETURN QUERY SELECT * FROM detect_zscore(p_series, p_w, p_threshold);
    ELSIF p_method = 'ewma' THEN
        RETURN QUERY SELECT * FROM detect_ewma(p_series, p_alpha, p_threshold);
    ELSE
        RAISE EXCEPTION 'Неизвестный метод: %', p_method;
    END IF;
END;
$$;

CREATE FUNCTION detection_metrics(p_series integer, p_method text, p_w integer,
                                  p_threshold double precision, p_alpha double precision DEFAULT 0.3,
                                  p_from timestamp DEFAULT NULL, p_to timestamp DEFAULT NULL)
RETURNS TABLE (tp bigint, fp bigint, fn bigint, tn bigint,
               "precision" numeric, recall numeric, f1 numeric)
LANGUAGE sql STABLE AS $$
    WITH r AS (
        SELECT * FROM detect(p_series, p_method, p_w, p_threshold, p_alpha) d
        WHERE d.is_anomaly IS NOT NULL
          AND d.true_anomaly IS NOT NULL
          AND (p_from IS NULL OR d.ts >= p_from)
          AND (p_to   IS NULL OR d.ts <  p_to)
    ),
    c AS (
        SELECT COUNT(*) FILTER (WHERE is_anomaly AND true_anomaly)         AS tp,
               COUNT(*) FILTER (WHERE is_anomaly AND NOT true_anomaly)     AS fp,
               COUNT(*) FILTER (WHERE NOT is_anomaly AND true_anomaly)     AS fn,
               COUNT(*) FILTER (WHERE NOT is_anomaly AND NOT true_anomaly) AS tn
        FROM r
    )
    SELECT tp, fp, fn, tn,
           round(tp::numeric / NULLIF(tp + fp, 0), 3),
           round(tp::numeric / NULLIF(tp + fn, 0), 3),
           round(2 * tp::numeric / NULLIF(2 * tp + fp + fn, 0), 3)
    FROM c;
$$;
