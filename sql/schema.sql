-- =============================================================
-- RetentionX — PostgreSQL Database Schema
-- Production-grade schema for the customer retention platform
-- =============================================================

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ─── Customers ──────────────────────────────────────────────
CREATE TABLE customers (
    customer_id         VARCHAR(20) PRIMARY KEY,
    join_date           DATE NOT NULL,
    tenure_days         INTEGER,
    segment             VARCHAR(50),
    plan                VARCHAR(30),
    mrr                 NUMERIC(10, 2),
    region              VARCHAR(60),
    acquisition_channel VARCHAR(50),
    industry            VARCHAR(60),
    company_size        INTEGER,
    contract_type       VARCHAR(20),
    plan_tier           SMALLINT,
    contract_tier       SMALLINT,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    updated_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_customers_segment  ON customers(segment);
CREATE INDEX idx_customers_plan     ON customers(plan);
CREATE INDEX idx_customers_region   ON customers(region);

-- ─── Transactions ───────────────────────────────────────────
CREATE TABLE transactions (
    transaction_id      UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    customer_id         VARCHAR(20) NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    transaction_date    DATE NOT NULL,
    amount              NUMERIC(12, 2) NOT NULL,
    transaction_type    VARCHAR(30),
    payment_status      VARCHAR(20),
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_txn_customer  ON transactions(customer_id);
CREATE INDEX idx_txn_date      ON transactions(transaction_date);
CREATE INDEX idx_txn_status    ON transactions(payment_status);

-- ─── Support Tickets ────────────────────────────────────────
CREATE TABLE support_tickets (
    ticket_id           UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    customer_id         VARCHAR(20) NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    ticket_date         DATE NOT NULL,
    category            VARCHAR(40),
    priority            VARCHAR(20),
    resolution_hours    NUMERIC(8, 2),
    sentiment           VARCHAR(20),
    csat_score          SMALLINT CHECK (csat_score BETWEEN 1 AND 5),
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_tickets_customer  ON support_tickets(customer_id);
CREATE INDEX idx_tickets_date      ON support_tickets(ticket_date);
CREATE INDEX idx_tickets_priority  ON support_tickets(priority);

-- ─── Login Events ───────────────────────────────────────────
CREATE TABLE login_events (
    event_id            UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    customer_id         VARCHAR(20) NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    login_date          DATE NOT NULL,
    session_duration_min NUMERIC(8, 2),
    features_used       SMALLINT,
    device              VARCHAR(20),
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_logins_customer ON login_events(customer_id);
CREATE INDEX idx_logins_date     ON login_events(login_date);

-- ─── Feature Store ──────────────────────────────────────────
CREATE TABLE feature_store (
    customer_id              VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id),
    recency_days             NUMERIC(8,1),
    purchase_frequency       INTEGER,
    total_revenue            NUMERIC(12,2),
    avg_order_value          NUMERIC(10,2),
    max_order_value          NUMERIC(10,2),
    revenue_last_90d         NUMERIC(12,2),
    failed_payment_count     INTEGER,
    ticket_count             INTEGER,
    high_priority_tickets    INTEGER,
    avg_resolution_hours     NUMERIC(8,2),
    negative_sentiment_count INTEGER,
    avg_csat                 NUMERIC(4,2),
    billing_tickets          INTEGER,
    tickets_last_90d         INTEGER,
    days_since_last_login    NUMERIC(8,1),
    total_logins             INTEGER,
    avg_session_duration     NUMERIC(8,2),
    avg_features_used        NUMERIC(6,2),
    unique_days_active       INTEGER,
    logins_last_90d          INTEGER,
    engagement_score         NUMERIC(6,2),
    revenue_per_day          NUMERIC(10,4),
    complaint_rate           NUMERIC(8,4),
    avg_monthly_logins       NUMERIC(8,2),
    churned                  SMALLINT DEFAULT 0,
    computed_at              TIMESTAMPTZ DEFAULT NOW()
);

-- ─── Churn Predictions ──────────────────────────────────────
CREATE TABLE churn_predictions (
    prediction_id       UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    customer_id         VARCHAR(20) NOT NULL REFERENCES customers(customer_id),
    model_version       VARCHAR(30) NOT NULL,
    churn_probability   NUMERIC(5,2),
    churn_risk          VARCHAR(10) CHECK (churn_risk IN ('Low','Medium','High')),
    predicted_at        TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_preds_customer  ON churn_predictions(customer_id);
CREATE INDEX idx_preds_risk      ON churn_predictions(churn_risk);
CREATE INDEX idx_preds_date      ON churn_predictions(predicted_at);

-- ─── Customer Segments ──────────────────────────────────────
CREATE TABLE customer_segments (
    customer_id     VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id),
    r_score         SMALLINT,
    f_score         SMALLINT,
    m_score         SMALLINT,
    rfm_score       SMALLINT,
    rfm_segment     VARCHAR(40),
    cluster_id      SMALLINT,
    cluster_name    VARCHAR(40),
    segmented_at    TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_segs_rfm_segment ON customer_segments(rfm_segment);
CREATE INDEX idx_segs_cluster     ON customer_segments(cluster_name);

-- ─── Retention Recommendations ──────────────────────────────
CREATE TABLE retention_recommendations (
    recommendation_id   UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    customer_id         VARCHAR(20) NOT NULL REFERENCES customers(customer_id),
    churn_probability   NUMERIC(5,2),
    churn_risk          VARCHAR(10),
    recommendation_rank SMALLINT,
    action_id           VARCHAR(40),
    action_title        VARCHAR(100),
    action_description  TEXT,
    channel             VARCHAR(50),
    urgency             VARCHAR(20),
    category            VARCHAR(50),
    estimated_lift      NUMERIC(5,3),
    cost_fraction_mrr   NUMERIC(5,3),
    generated_at        TIMESTAMPTZ DEFAULT NOW(),
    actioned            BOOLEAN DEFAULT FALSE,
    actioned_at         TIMESTAMPTZ
);

CREATE INDEX idx_recs_customer  ON retention_recommendations(customer_id);
CREATE INDEX idx_recs_urgency   ON retention_recommendations(urgency);
CREATE INDEX idx_recs_risk      ON retention_recommendations(churn_risk);

-- ─── Strategy Simulations ────────────────────────────────────
CREATE TABLE strategy_simulations (
    simulation_id           UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    strategy_id             VARCHAR(50),
    strategy_name           VARCHAR(100),
    at_risk_customers       INTEGER,
    customers_targeted      INTEGER,
    customers_retained      INTEGER,
    cumulative_revenue_saved NUMERIC(14,2),
    total_cost              NUMERIC(14,2),
    net_revenue             NUMERIC(14,2),
    roi_percent             NUMERIC(8,2),
    baseline_churn_rate     NUMERIC(6,3),
    new_churn_rate          NUMERIC(6,3),
    churn_rate_improvement  NUMERIC(6,3),
    simulation_months       SMALLINT,
    risk_threshold          NUMERIC(5,2),
    simulated_at            TIMESTAMPTZ DEFAULT NOW()
);

-- ─── Model Registry ─────────────────────────────────────────
CREATE TABLE model_registry (
    model_id        UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_name      VARCHAR(60) NOT NULL,
    model_version   VARCHAR(30) NOT NULL,
    model_type      VARCHAR(40),
    accuracy        NUMERIC(6,4),
    precision_score NUMERIC(6,4),
    recall_score    NUMERIC(6,4),
    f1_score        NUMERIC(6,4),
    roc_auc         NUMERIC(6,4),
    cv_auc_mean     NUMERIC(6,4),
    cv_auc_std      NUMERIC(6,4),
    n_features      INTEGER,
    train_size      INTEGER,
    test_size       INTEGER,
    trained_at      TIMESTAMPTZ DEFAULT NOW(),
    is_active       BOOLEAN DEFAULT TRUE,
    notes           TEXT
);

-- ─── Audit Log ──────────────────────────────────────────────
CREATE TABLE audit_log (
    log_id      UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    entity_type VARCHAR(40),
    entity_id   VARCHAR(60),
    action      VARCHAR(40),
    performed_by VARCHAR(80),
    details     JSONB,
    logged_at   TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_audit_entity  ON audit_log(entity_type, entity_id);
CREATE INDEX idx_audit_date    ON audit_log(logged_at);

-- ─── Useful views ────────────────────────────────────────────
CREATE OR REPLACE VIEW v_customer_health AS
SELECT
    c.customer_id, c.segment, c.plan, c.mrr, c.region,
    f.engagement_score, f.days_since_last_login, f.ticket_count,
    f.failed_payment_count, f.total_revenue, f.churned,
    p.churn_probability, p.churn_risk,
    s.rfm_segment, s.cluster_name
FROM customers c
LEFT JOIN feature_store f         ON c.customer_id = f.customer_id
LEFT JOIN churn_predictions p     ON c.customer_id = p.customer_id
    AND p.predicted_at = (SELECT MAX(predicted_at) FROM churn_predictions WHERE customer_id = c.customer_id)
LEFT JOIN customer_segments s     ON c.customer_id = s.customer_id;

CREATE OR REPLACE VIEW v_revenue_at_risk AS
SELECT
    rfm_segment,
    COUNT(*)                                             AS customers,
    ROUND(AVG(churn_probability), 2)                     AS avg_churn_prob,
    ROUND(SUM(mrr), 2)                                   AS total_mrr_at_risk,
    ROUND(SUM(CASE WHEN churn_risk = 'High' THEN mrr ELSE 0 END), 2) AS high_risk_mrr
FROM v_customer_health
GROUP BY rfm_segment
ORDER BY high_risk_mrr DESC;

COMMENT ON TABLE customers                  IS 'Core customer profile and account information';
COMMENT ON TABLE transactions               IS 'Customer transaction and payment history';
COMMENT ON TABLE support_tickets            IS 'Customer support interactions and CSAT scores';
COMMENT ON TABLE login_events               IS 'Product engagement and session data';
COMMENT ON TABLE feature_store              IS 'Engineered ML features per customer';
COMMENT ON TABLE churn_predictions          IS 'XGBoost churn probability predictions with versioning';
COMMENT ON TABLE customer_segments          IS 'RFM and K-Means cluster assignments';
COMMENT ON TABLE retention_recommendations  IS 'Rule-based personalised retention actions';
COMMENT ON TABLE strategy_simulations       IS 'What-if scenario simulation results';
COMMENT ON TABLE model_registry             IS 'ML model version tracking and performance metrics';
