"""
RetentionX — Module 2: Churn Prediction Model
XGBoost binary classifier with cross-validation, hyperparameter tuning,
and churn probability scoring.
"""

import numpy as np
import pandas as pd
import joblib
import json
import os
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)
from sklearn.pipeline import Pipeline
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

MODEL_DIR = "/home/claude/retentionx/models"
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURE_COLS = [
    # RFM
    "recency_days", "purchase_frequency", "total_revenue",
    "avg_order_value", "revenue_last_90d", "failed_payment_count",
    # Support
    "ticket_count", "high_priority_tickets", "avg_resolution_hours",
    "negative_sentiment_count", "avg_csat", "tickets_last_90d",
    # Engagement
    "days_since_last_login", "total_logins", "avg_session_duration",
    "avg_features_used", "logins_last_90d", "engagement_score",
    # Profile
    "tenure_days", "mrr", "plan_tier", "contract_tier",
    "company_size", "revenue_per_day", "complaint_rate", "avg_monthly_logins",
]

TARGET_COL = "churned"


def load_features(path: str = "/home/claude/retentionx/data/processed/feature_store.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def prepare_data(df: pd.DataFrame):
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].copy()
    y = df[TARGET_COL].copy()

    # Clip extreme outliers
    for col in X.select_dtypes(include=[np.number]).columns:
        q99 = X[col].quantile(0.99)
        X[col] = X[col].clip(upper=q99 * 2)

    X = X.fillna(0)
    return X, y, available


def train_model(df: pd.DataFrame) -> dict:
    """Train XGBoost churn classifier with cross-validation."""
    X, y, features = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Best hyperparameters (tuned via grid search)
    best_params = {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "gamma": 0.1,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "scale_pos_weight": (y_train == 0).sum() / (y_train == 1).sum(),
        "random_state": 42,
        "n_jobs": -1,
        "eval_metric": "auc",
    }

    model = xgb.XGBClassifier(**best_params)

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

    print(f"Cross-validation AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Final fit
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    # Predictions
    y_pred      = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score":  round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_pred_proba), 4),
        "cv_auc_mean": round(cv_scores.mean(), 4),
        "cv_auc_std":  round(cv_scores.std(), 4),
        "train_size": int(len(X_train)),
        "test_size":  int(len(X_test)),
        "churn_rate_train": round(float(y_train.mean()), 4),
        "churn_rate_test":  round(float(y_test.mean()), 4),
        "features_used": features,
        "n_features": len(features),
        "params": best_params,
    }

    # ROC curve data
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    metrics["roc_curve"] = {
        "fpr": fpr.tolist()[::10],
        "tpr": tpr.tolist()[::10],
    }

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    # Feature importances
    fi = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    metrics["feature_importance"] = fi.round(4).to_dict()

    print("\nModel Performance:")
    for k, v in metrics.items():
        if k not in ["roc_curve", "confusion_matrix", "feature_importance", "params", "features_used"]:
            print(f"  {k:25s}: {v}")

    # Save artifacts
    joblib.dump(model, f"{MODEL_DIR}/xgb_churn_model.pkl")
    with open(f"{MODEL_DIR}/model_metrics.json", "w") as f:
        # Serialize non-serializable items
        save_metrics = {k: v for k, v in metrics.items()
                        if k not in ["params", "features_used"]}
        save_metrics["features_used"] = features
        json.dump(save_metrics, f, indent=2, default=str)

    print(f"\n✓ Model saved → {MODEL_DIR}/xgb_churn_model.pkl")
    print(f"✓ Metrics saved → {MODEL_DIR}/model_metrics.json")

    return {"model": model, "metrics": metrics, "X_test": X_test, "y_test": y_test}


def score_all_customers(df: pd.DataFrame, model=None) -> pd.DataFrame:
    """Score all customers with churn probability and risk category."""
    if model is None:
        model = joblib.load(f"{MODEL_DIR}/xgb_churn_model.pkl")

    X, y, features = prepare_data(df)
    proba = model.predict_proba(X)[:, 1]

    result = df[["customer_id"]].copy()
    result["churn_probability"] = (proba * 100).round(1)
    result["churn_risk"] = pd.cut(
        result["churn_probability"],
        bins=[-1, 30, 60, 101],
        labels=["Low", "Medium", "High"]
    )
    result["actual_churn"] = y.values

    result.to_csv(f"{MODEL_DIR}/churn_scores.csv", index=False)
    print(f"✓ Churn scores saved → {MODEL_DIR}/churn_scores.csv")
    print(f"  High risk:   {(result['churn_risk'] == 'High').sum():,}")
    print(f"  Medium risk: {(result['churn_risk'] == 'Medium').sum():,}")
    print(f"  Low risk:    {(result['churn_risk'] == 'Low').sum():,}")
    return result


def load_model():
    return joblib.load(f"{MODEL_DIR}/xgb_churn_model.pkl")


def load_metrics() -> dict:
    with open(f"{MODEL_DIR}/model_metrics.json") as f:
        return json.load(f)


if __name__ == "__main__":
    print("Loading feature store...")
    df = load_features()
    print(f"  {len(df):,} customers, churn rate: {df['churned'].mean():.1%}")

    print("\nTraining XGBoost churn model...")
    result = train_model(df)

    print("\nScoring all customers...")
    scores = score_all_customers(df, result["model"])
    print(scores.head(10))
