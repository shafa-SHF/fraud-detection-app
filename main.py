from collections import OrderedDict
from datetime import datetime, timezone
import io
import math
from pathlib import Path
import re
import sqlite3
from typing import Annotated, Any
from urllib.parse import quote
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "fraud_model.joblib"
ENCODER_PATH = BASE_DIR / "encoder.joblib"
TEMPLATES_DIR = BASE_DIR / "templates"
DB_PATH = BASE_DIR / "fraud_audit.db"

FEATURE_COLUMNS = [
    "step",
    "type_encoded",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

REQUIRED_CSV_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

NUMERIC_CSV_COLUMNS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

NON_NEGATIVE_AMOUNT_COLUMNS = (
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)

ALLOWED_TRANSACTION_TYPES: tuple[str, ...] = (
    "CASH_OUT",
    "PAYMENT",
    "CASH_IN",
    "TRANSFER",
    "DEBIT",
)

MAX_BATCH_ROWS = 100_000
MAX_DISPLAY_ROWS = 500
MAX_STORED_REPORTS = 20

DEFAULT_FRAUD_THRESHOLD = 30.0
MIN_FRAUD_THRESHOLD = 1.0
MAX_FRAUD_THRESHOLD = 99.0

STATUS_PENDING = "Pending Review"
STATUS_CONFIRMED = "Confirmed Fraud"
STATUS_FALSE_POSITIVE = "False Positive"
VALID_AUDIT_STATUSES = {STATUS_PENDING, STATUS_CONFIRMED, STATUS_FALSE_POSITIVE}

# Quick-fill sample transactions for the dashboard preset buttons
PRESETS: dict[str, dict[str, Any]] = {
    "normal_payment": {
        "step": 1,
        "type": "PAYMENT",
        "amount": 9839.64,
        "oldbalanceOrg": 170136.0,
        "newbalanceOrig": 160296.36,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    },
    "fraudulent_transfer": {
        "step": 450,
        "type": "TRANSFER",
        "amount": 850000.0,
        "oldbalanceOrg": 850000.0,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    },
}

# Sample PaySim-formatted rows for the optional sample CSV download
SAMPLE_BATCH_ROWS: list[dict[str, Any]] = [
    {"step": 1, "type": "PAYMENT", "amount": 9839.64, "oldbalanceOrg": 170136.0, "newbalanceOrig": 160296.36, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    {"step": 1, "type": "TRANSFER", "amount": 181.0, "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    {"step": 10, "type": "PAYMENT", "amount": 1250.5, "oldbalanceOrg": 45000.0, "newbalanceOrig": 43749.5, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    {"step": 42, "type": "CASH_IN", "amount": 15420.0, "oldbalanceOrg": 12000.0, "newbalanceOrig": 27420.0, "oldbalanceDest": 80000.0, "newbalanceDest": 64580.0},
    {"step": 128, "type": "DEBIT", "amount": 430.75, "oldbalanceOrg": 5100.0, "newbalanceOrig": 4669.25, "oldbalanceDest": 2000.0, "newbalanceDest": 2430.75},
    {"step": 212, "type": "TRANSFER", "amount": 1250000.0, "oldbalanceOrg": 1250000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    {"step": 260, "type": "PAYMENT", "amount": 3210.0, "oldbalanceOrg": 88400.0, "newbalanceOrig": 85190.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    {"step": 340, "type": "CASH_OUT", "amount": 420000.0, "oldbalanceOrg": 420000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 420000.0},
    {"step": 450, "type": "TRANSFER", "amount": 850000.0, "oldbalanceOrg": 850000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    {"step": 510, "type": "PAYMENT", "amount": 640.2, "oldbalanceOrg": 19500.0, "newbalanceOrig": 18859.8, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
]

# Bounded in-memory store for downloadable fraud CSV reports: report_id -> (filename, csv_bytes)
BATCH_REPORTS: OrderedDict[str, tuple[str, bytes]] = OrderedDict()


def load_artifacts() -> tuple[Any, Any]:
    """Load the trained fraud detection model and transaction type encoder."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    if not ENCODER_PATH.exists():
        raise FileNotFoundError(f"Encoder file not found at {ENCODER_PATH}")

    loaded_model = joblib.load(MODEL_PATH)
    loaded_encoder = joblib.load(ENCODER_PATH)
    return loaded_model, loaded_encoder


# ---------------------------------------------------------------------------
# SQLite Audit Persistence Layer
# ---------------------------------------------------------------------------


def _get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize the persistent SQLite database for fraud audit logs."""
    with _get_db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                step INTEGER NOT NULL,
                type TEXT NOT NULL,
                amount REAL NOT NULL,
                oldbalanceOrg REAL NOT NULL,
                newbalanceOrig REAL NOT NULL,
                oldbalanceDest REAL NOT NULL,
                newbalanceDest REAL NOT NULL,
                prediction INTEGER NOT NULL,
                label TEXT NOT NULL,
                fraud_probability REAL NOT NULL,
                risk_level TEXT NOT NULL,
                risk_reasons TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending Review'
            )
            """
        )
        conn.commit()


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def generate_risk_reasons(
    *,
    tx_type: str,
    amount: float,
    oldbalanceOrg: float,
    newbalanceOrig: float,
    oldbalanceDest: float,
    newbalanceDest: float,
    fraud_probability: float,
) -> list[str]:
    """Generate human-readable risk indicators for analyst triage."""
    reasons: list[str] = []

    if (
        tx_type in ("TRANSFER", "CASH_OUT")
        and oldbalanceOrg > 0
        and newbalanceOrig == 0.0
        and abs(amount - oldbalanceOrg) <= max(1.0, 0.01 * oldbalanceOrg)
    ):
        reasons.append("Full origin account drain")

    if tx_type == "TRANSFER" and amount > 0 and oldbalanceDest == 0.0 and newbalanceDest == 0.0:
        reasons.append("Destination balance unchanged at $0.00")

    if amount >= 200_000.0:
        reasons.append("High-value transaction (>= $200,000)")

    if tx_type in ("TRANSFER", "CASH_OUT"):
        reasons.append(f"High-risk channel ({tx_type})")

    if tx_type in ("TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT") and oldbalanceOrg > 0:
        expected_new = max(0.0, oldbalanceOrg - amount)
        if abs(newbalanceOrig - expected_new) > 1.0:
            reasons.append("Origin balance discrepancy")

    if fraud_probability >= 70.0:
        reasons.append(f"High model risk score ({fraud_probability:.2f}%)")
    elif fraud_probability >= 30.0:
        reasons.append(f"Elevated model risk score ({fraud_probability:.2f}%)")

    if not reasons:
        reasons.append("Normal transaction pattern")

    return reasons


def log_audit_entries(entries: list[dict[str, Any]]) -> list[int]:
    """Persist one or more audit entries into SQLite and return inserted IDs."""
    if not entries:
        return []

    init_db()
    inserted_ids: list[int] = []
    with _get_db_connection() as conn:
        cursor = conn.cursor()
        for entry in entries:
            reasons_val = entry["risk_reasons"]
            if isinstance(reasons_val, list):
                reasons_str = "; ".join(reasons_val)
            else:
                reasons_str = str(reasons_val)

            cursor.execute(
                """
                INSERT INTO audit_logs (
                    timestamp, source, step, type, amount,
                    oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest,
                    prediction, label, fraud_probability, risk_level, risk_reasons, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.get("timestamp") or _utc_timestamp(),
                    entry.get("source", "Single Check"),
                    int(entry["step"]),
                    str(entry["type"]),
                    float(entry["amount"]),
                    float(entry["oldbalanceOrg"]),
                    float(entry["newbalanceOrig"]),
                    float(entry["oldbalanceDest"]),
                    float(entry["newbalanceDest"]),
                    int(entry["prediction"]),
                    str(entry["label"]),
                    float(entry["fraud_probability"]),
                    str(entry["risk_level"]),
                    reasons_str,
                    entry.get("status", STATUS_PENDING),
                ),
            )
            inserted_ids.append(int(cursor.lastrowid))
        conn.commit()
    return inserted_ids


def log_single_prediction(result: dict[str, Any], source: str = "Single Check") -> int:
    """Log a single transaction check result to SQLite."""
    tx = result["transaction"]
    ids = log_audit_entries(
        [
            {
                "source": source,
                "step": tx["step"],
                "type": tx["type"],
                "amount": tx["amount"],
                "oldbalanceOrg": tx["oldbalanceOrg"],
                "newbalanceOrig": tx["newbalanceOrig"],
                "oldbalanceDest": tx["oldbalanceDest"],
                "newbalanceDest": tx["newbalanceDest"],
                "prediction": result["prediction"],
                "label": result["label"],
                "fraud_probability": result["fraud_probability"],
                "risk_level": result["risk_level"],
                "risk_reasons": result["risk_reasons"],
                "status": STATUS_PENDING,
            }
        ]
    )
    return ids[0]


def update_audit_status(record_id: int, new_status: str) -> bool:
    """Update the review status of a saved audit alert."""
    if new_status not in VALID_AUDIT_STATUSES:
        raise ValueError(
            f"Invalid status '{new_status}'. Expected one of: {', '.join(sorted(VALID_AUDIT_STATUSES))}."
        )
    init_db()
    with _get_db_connection() as conn:
        cursor = conn.execute(
            "UPDATE audit_logs SET status = ? WHERE id = ?",
            (new_status, record_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def clear_audit_logs() -> int:
    """Delete all saved rows from the audit log table."""
    init_db()
    with _get_db_connection() as conn:
        cursor = conn.execute("DELETE FROM audit_logs")
        conn.commit()
        return int(cursor.rowcount)


def get_audit_queue(status_filter: str = "All", limit: int = 500) -> dict[str, Any]:
    """Fetch audit summary statistics and saved records from SQLite."""
    init_db()
    with _get_db_connection() as conn:
        summary_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_alerts,
                COALESCE(SUM(CASE WHEN status = ? THEN 1 ELSE 0 END), 0) AS pending_count,
                COALESCE(SUM(CASE WHEN status = ? THEN 1 ELSE 0 END), 0) AS confirmed_count,
                COALESCE(SUM(CASE WHEN status = ? THEN 1 ELSE 0 END), 0) AS false_positive_count,
                COALESCE(
                    SUM(
                        CASE
                            WHEN status = ? OR (prediction = 1 AND status = ?)
                            THEN amount
                            ELSE 0.0
                        END
                    ),
                    0.0
                ) AS total_blocked_amount
            FROM audit_logs
            """,
            (
                STATUS_PENDING,
                STATUS_CONFIRMED,
                STATUS_FALSE_POSITIVE,
                STATUS_CONFIRMED,
                STATUS_PENDING,
            ),
        ).fetchone()

        if status_filter in VALID_AUDIT_STATUSES:
            rows = conn.execute(
                "SELECT * FROM audit_logs WHERE status = ? ORDER BY id DESC LIMIT ?",
                (status_filter, limit),
            ).fetchall()
        else:
            status_filter = "All"
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()

    records: list[dict[str, Any]] = []
    for r in rows:
        raw_reasons = str(r["risk_reasons"] or "")
        reasons_list = [part.strip() for part in raw_reasons.split(";") if part.strip()]
        records.append(
            {
                "id": int(r["id"]),
                "timestamp": str(r["timestamp"]),
                "source": str(r["source"]),
                "step": int(r["step"]),
                "type": str(r["type"]),
                "amount": float(r["amount"]),
                "oldbalanceOrg": float(r["oldbalanceOrg"]),
                "newbalanceOrig": float(r["newbalanceOrig"]),
                "oldbalanceDest": float(r["oldbalanceDest"]),
                "newbalanceDest": float(r["newbalanceDest"]),
                "prediction": int(r["prediction"]),
                "label": str(r["label"]),
                "fraud_probability": float(r["fraud_probability"]),
                "risk_level": str(r["risk_level"]),
                "risk_reasons": raw_reasons,
                "risk_reasons_list": reasons_list,
                "status": str(r["status"]),
            }
        )

    return {
        "total_alerts": int(summary_row["total_alerts"]),
        "pending_count": int(summary_row["pending_count"]),
        "confirmed_count": int(summary_row["confirmed_count"]),
        "false_positive_count": int(summary_row["false_positive_count"]),
        "total_blocked_amount": round(float(summary_row["total_blocked_amount"]), 2),
        "status_filter": status_filter,
        "records": records,
    }


model, encoder = load_artifacts()
TRANSACTION_TYPES: list[str] = [str(cls) for cls in encoder.classes_]
init_db()

app = FastAPI(
    title="Mobile Money Fraud Detection",
    description="Standalone web dashboard for detecting fraudulent mobile money transactions.",
    version="1.2.0",
)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _normalize_threshold(value: float) -> float:
    """Normalize a fraud threshold (1-99% or 0.01-0.99 decimal) into a percentage."""
    if math.isnan(value) or math.isinf(value):
        raise ValueError("Field 'threshold' must be a finite number.")
    pct = value * 100.0 if 0.0 < value < 1.0 else value
    if pct < MIN_FRAUD_THRESHOLD or pct > MAX_FRAUD_THRESHOLD:
        raise ValueError(
            f"Field 'threshold' must be between {int(MIN_FRAUD_THRESHOLD)}% and "
            f"{int(MAX_FRAUD_THRESHOLD)}% (received {value})."
        )
    return round(float(pct), 2)


class TransactionInput(BaseModel):
    step: int = Field(..., ge=0, description="Time step of the transaction")
    type: str = Field(
        ...,
        description="Transaction type (CASH_OUT, PAYMENT, CASH_IN, TRANSFER, or DEBIT)",
    )
    amount: float = Field(..., description="Transaction amount (non-negative)")
    oldbalanceOrg: float = Field(..., description="Origin account initial balance (non-negative)")
    newbalanceOrig: float = Field(..., description="Origin account new balance (non-negative)")
    oldbalanceDest: float = Field(..., description="Destination account initial balance (non-negative)")
    newbalanceDest: float = Field(..., description="Destination account new balance (non-negative)")
    threshold: float = Field(
        default=DEFAULT_FRAUD_THRESHOLD,
        description="Fraud probability cutoff percentage (1-99% or 0.01-0.99, default 30%)",
    )

    @field_validator("type")
    @classmethod
    def validate_transaction_type(cls, value: str) -> str:
        normalized = str(value).strip().upper()
        if normalized not in ALLOWED_TRANSACTION_TYPES:
            raise ValueError(
                f"Invalid transaction type '{value}'. "
                f"Must be one of: {', '.join(ALLOWED_TRANSACTION_TYPES)}."
            )
        return normalized

    @field_validator(
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    )
    @classmethod
    def validate_non_negative_finite(cls, value: float, info: ValidationInfo) -> float:
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"Field '{info.field_name}' must be a finite number.")
        if value < 0.0:
            raise ValueError(
                f"Field '{info.field_name}' cannot be negative (received {value})."
            )
        return value

    @field_validator("threshold")
    @classmethod
    def validate_threshold(cls, value: float) -> float:
        return _normalize_threshold(value)


class AuditStatusUpdate(BaseModel):
    status: str = Field(..., description="New status: Pending Review, Confirmed Fraud, or False Positive")


def _format_validation_error(exc: Exception) -> str:
    """Format Pydantic or numeric parsing errors into a clear, readable message."""
    if isinstance(exc, ValidationError):
        messages: list[str] = []
        for err in exc.errors():
            msg = str(err.get("msg", "Invalid value")).removeprefix("Value error, ")
            loc = err.get("loc")
            field = str(loc[-1]) if loc else ""
            if field and field not in msg:
                messages.append(f"{field}: {msg}")
            else:
                messages.append(msg)
        return "; ".join(messages)
    return str(exc)


def _check_artifacts_health() -> dict[str, Any]:
    """Verify fraud_model.joblib and encoder.joblib are loaded and ready for inference."""
    model_file_exists = MODEL_PATH.exists()
    encoder_file_exists = ENCODER_PATH.exists()
    model_loaded = (
        model is not None
        and hasattr(model, "predict")
        and hasattr(model, "predict_proba")
        and hasattr(model, "classes_")
    )
    encoder_loaded = (
        encoder is not None
        and hasattr(encoder, "transform")
        and hasattr(encoder, "classes_")
    )

    ready = False
    error_detail: str | None = None

    if not model_loaded or not encoder_loaded:
        missing = []
        if not model_loaded:
            missing.append("fraud_model.joblib")
        if not encoder_loaded:
            missing.append("encoder.joblib")
        error_detail = f"Artifact(s) not loaded: {', '.join(missing)}."
    else:
        try:
            encoder_classes = {str(c) for c in encoder.classes_}
            missing_types = set(ALLOWED_TRANSACTION_TYPES) - encoder_classes
            if missing_types:
                raise RuntimeError(
                    f"Encoder missing expected classes: {', '.join(sorted(missing_types))}."
                )
            _ = encoder.transform(["PAYMENT"])
            expected_n = getattr(model, "n_features_in_", len(FEATURE_COLUMNS))
            if int(expected_n) != len(FEATURE_COLUMNS):
                raise RuntimeError(
                    f"Model expects {expected_n} features, application provides {len(FEATURE_COLUMNS)}."
                )
            ready = True
        except Exception as exc:
            error_detail = f"Artifact readiness check failed: {exc}"

    payload: dict[str, Any] = {
        "status": "ok" if ready else "unhealthy",
        "ready": ready,
        "model_loaded": model_loaded,
        "encoder_loaded": encoder_loaded,
        "model_file": MODEL_PATH.name,
        "encoder_file": ENCODER_PATH.name,
        "model_file_exists": model_file_exists,
        "encoder_file_exists": encoder_file_exists,
        "model_type": type(model).__name__ if model is not None else None,
        "expected_features": len(FEATURE_COLUMNS),
        "transaction_types": list(ALLOWED_TRANSACTION_TYPES),
        "default_fraud_threshold": DEFAULT_FRAUD_THRESHOLD,
        "max_batch_rows": MAX_BATCH_ROWS,
        "audit_db": str(DB_PATH.name),
    }
    if error_detail:
        payload["detail"] = error_detail
    return payload


def _ensure_artifacts_ready() -> None:
    status = _check_artifacts_health()
    if not status["ready"]:
        raise HTTPException(
            status_code=503,
            detail=status.get("detail", "Model artifacts are not ready."),
        )


def _fraud_class_index() -> int:
    classes = list(model.classes_)
    return classes.index(1) if 1 in classes else -1


def _risk_level(fraud_probability: float, threshold: float = DEFAULT_FRAUD_THRESHOLD) -> str:
    if fraud_probability >= max(70.0, threshold):
        return "High Risk"
    if fraud_probability >= threshold:
        return "Medium Risk"
    return "Low Risk"


def _store_report(filename: str, csv_bytes: bytes) -> str:
    """Persist a generated CSV report in a bounded in-memory cache."""
    report_id = uuid4().hex
    BATCH_REPORTS[report_id] = (filename, csv_bytes)
    while len(BATCH_REPORTS) > MAX_STORED_REPORTS:
        BATCH_REPORTS.popitem(last=False)
    return report_id


def _safe_report_filename(original_name: str) -> str:
    stem = Path(original_name or "transactions").stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "transactions"
    return f"fraud_report_{cleaned}.csv"


def predict_transaction(
    data: TransactionInput,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Run fraud inference on a validated single transaction using a configurable probability cutoff."""
    _ensure_artifacts_ready()
    threshold_pct = _normalize_threshold(data.threshold if threshold is None else threshold)
    tx_type = data.type.strip().upper()
    if tx_type not in ALLOWED_TRANSACTION_TYPES:
        raise ValueError(
            f"Invalid transaction type '{data.type}'. "
            f"Must be one of: {', '.join(ALLOWED_TRANSACTION_TYPES)}."
        )

    type_encoded = int(encoder.transform([tx_type])[0])

    features = pd.DataFrame(
        [
            {
                "step": data.step,
                "type_encoded": type_encoded,
                "amount": data.amount,
                "oldbalanceOrg": data.oldbalanceOrg,
                "newbalanceOrig": data.newbalanceOrig,
                "oldbalanceDest": data.oldbalanceDest,
                "newbalanceDest": data.newbalanceDest,
            }
        ],
        columns=FEATURE_COLUMNS,
    )

    probabilities = model.predict_proba(features)[0]
    raw_fraud_pct = float(probabilities[_fraud_class_index()]) * 100.0
    fraud_probability = round(raw_fraud_pct, 2)
    legit_probability = round(100.0 - fraud_probability, 2)

    is_fraud = raw_fraud_pct >= threshold_pct
    prediction = 1 if is_fraud else 0
    origin_delta = round(data.newbalanceOrig - data.oldbalanceOrg, 2)
    dest_delta = round(data.newbalanceDest - data.oldbalanceDest, 2)
    risk_reasons = generate_risk_reasons(
        tx_type=tx_type,
        amount=data.amount,
        oldbalanceOrg=data.oldbalanceOrg,
        newbalanceOrig=data.newbalanceOrig,
        oldbalanceDest=data.oldbalanceDest,
        newbalanceDest=data.newbalanceDest,
        fraud_probability=fraud_probability,
    )

    return {
        "prediction": prediction,
        "is_fraud": is_fraud,
        "label": "Fraudulent" if is_fraud else "Legitimate",
        "fraud_probability": fraud_probability,
        "legit_probability": legit_probability,
        "threshold": threshold_pct,
        "risk_level": _risk_level(fraud_probability, threshold=threshold_pct),
        "risk_reasons": risk_reasons,
        "origin_delta": origin_delta,
        "dest_delta": dest_delta,
        "transaction": {
            "step": data.step,
            "type": tx_type,
            "amount": data.amount,
            "oldbalanceOrg": data.oldbalanceOrg,
            "newbalanceOrig": data.newbalanceOrig,
            "oldbalanceDest": data.oldbalanceDest,
            "newbalanceDest": data.newbalanceDest,
        },
    }


def run_batch_audit(
    csv_bytes: bytes,
    filename: str = "uploaded.csv",
    *,
    threshold: float = DEFAULT_FRAUD_THRESHOLD,
    log_flagged_to_db: bool = True,
) -> dict[str, Any]:
    """Validate a PaySim CSV payload, run batch fraud inference, log flagged rows, and build a report."""
    _ensure_artifacts_ready()
    threshold_pct = _normalize_threshold(threshold)
    if not csv_bytes or not csv_bytes.strip():
        raise ValueError("The uploaded CSV file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(csv_bytes), nrows=MAX_BATCH_ROWS + 1)
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(csv_bytes), encoding="latin-1", nrows=MAX_BATCH_ROWS + 1)
    except Exception as exc:
        raise ValueError(f"Could not parse CSV file: {exc}") from exc

    df.columns = [str(col).strip() for col in df.columns]

    missing_cols = [col for col in REQUIRED_CSV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            "Missing required PaySim column(s): "
            f"{', '.join(missing_cols)}. "
            f"Expected at least: {', '.join(REQUIRED_CSV_COLUMNS)}."
        )

    if len(df) == 0:
        raise ValueError("The CSV file contains headers but no transaction rows.")

    if len(df) > MAX_BATCH_ROWS:
        raise ValueError(
            f"Batch CSV upload exceeds the maximum limit of {MAX_BATCH_ROWS:,} rows per upload. "
            "Please split the file into smaller batches."
        )

    work_df = df.copy()
    if work_df["type"].isna().any():
        missing_type_count = int(work_df["type"].isna().sum())
        raise ValueError(
            f"Column 'type' contains {missing_type_count} missing value(s). "
            f"Each row must be one of: {', '.join(ALLOWED_TRANSACTION_TYPES)}."
        )

    work_df["type"] = work_df["type"].astype(str).str.strip().str.upper()

    invalid_types = sorted(set(work_df["type"].unique()) - set(ALLOWED_TRANSACTION_TYPES))
    if invalid_types:
        preview = ", ".join(invalid_types[:5])
        raise ValueError(
            f"Invalid transaction type(s) found: {preview}. "
            f"Must be strictly one of: {', '.join(ALLOWED_TRANSACTION_TYPES)}."
        )

    missing_cells_handled = 0
    negative_violations: list[str] = []

    for col in NUMERIC_CSV_COLUMNS:
        numeric_series = pd.to_numeric(work_df[col], errors="coerce")
        numeric_series = numeric_series.replace([np.inf, -np.inf], np.nan)

        nan_count = int(numeric_series.isna().sum())
        if nan_count > 0:
            missing_cells_handled += nan_count
            numeric_series = numeric_series.fillna(0.0)

        negative_count = int((numeric_series < 0.0).sum())
        if negative_count > 0:
            negative_violations.append(f"{col} ({negative_count} negative row(s))")

        work_df[col] = numeric_series.astype(int) if col == "step" else numeric_series.astype(float)

    if negative_violations:
        raise ValueError(
            "Negative values are not allowed in numeric transaction fields: "
            + ", ".join(negative_violations)
            + "."
        )

    type_encoded = encoder.transform(work_df["type"])

    features = pd.DataFrame(
        {
            "step": work_df["step"],
            "type_encoded": type_encoded,
            "amount": work_df["amount"],
            "oldbalanceOrg": work_df["oldbalanceOrg"],
            "newbalanceOrig": work_df["newbalanceOrig"],
            "oldbalanceDest": work_df["oldbalanceDest"],
            "newbalanceDest": work_df["newbalanceDest"],
        },
        columns=FEATURE_COLUMNS,
    )

    probabilities = model.predict_proba(features)[:, _fraud_class_index()]
    predictions = ((probabilities * 100.0) >= threshold_pct).astype(int)
    fraud_probabilities = [round(float(p) * 100.0, 2) for p in probabilities]

    work_df["row_number"] = range(1, len(work_df) + 1)
    work_df["fraud_probability"] = fraud_probabilities
    work_df["risk_level"] = [_risk_level(p, threshold=threshold_pct) for p in fraud_probabilities]
    work_df["prediction_label"] = [
        "Fraudulent" if int(pred) == 1 else "Legitimate" for pred in predictions
    ]

    flagged_mask = predictions == 1
    flagged_df = work_df.loc[flagged_mask].copy()
    flagged_df = flagged_df.sort_values(
        by=["fraud_probability", "amount"],
        ascending=[False, False],
    )

    total_scanned = int(len(work_df))
    flagged_count = int(len(flagged_df))
    fraud_rate = round((flagged_count / total_scanned) * 100.0, 2) if total_scanned > 0 else 0.0
    total_money_saved = round(float(flagged_df["amount"].sum()), 2) if flagged_count > 0 else 0.0

    # Compute risk reasons for every flagged row and optionally persist to SQLite
    all_flagged_reasons: list[str] = []
    db_entries: list[dict[str, Any]] = []
    batch_ts = _utc_timestamp()
    source_label = f"Batch CSV ({filename})"

    for _, row in flagged_df.iterrows():
        reasons = generate_risk_reasons(
            tx_type=str(row["type"]),
            amount=float(row["amount"]),
            oldbalanceOrg=float(row["oldbalanceOrg"]),
            newbalanceOrig=float(row["newbalanceOrig"]),
            oldbalanceDest=float(row["oldbalanceDest"]),
            newbalanceDest=float(row["newbalanceDest"]),
            fraud_probability=float(row["fraud_probability"]),
        )
        reasons_joined = "; ".join(reasons)
        all_flagged_reasons.append(reasons_joined)
        if log_flagged_to_db:
            db_entries.append(
                {
                    "timestamp": batch_ts,
                    "source": source_label,
                    "step": int(row["step"]),
                    "type": str(row["type"]),
                    "amount": float(row["amount"]),
                    "oldbalanceOrg": float(row["oldbalanceOrg"]),
                    "newbalanceOrig": float(row["newbalanceOrig"]),
                    "oldbalanceDest": float(row["oldbalanceDest"]),
                    "newbalanceDest": float(row["newbalanceDest"]),
                    "prediction": 1,
                    "label": "Fraudulent",
                    "fraud_probability": float(row["fraud_probability"]),
                    "risk_level": str(row["risk_level"]),
                    "risk_reasons": reasons_joined,
                    "status": STATUS_PENDING,
                }
            )

    flagged_df["risk_reasons"] = all_flagged_reasons

    if log_flagged_to_db and db_entries:
        log_audit_entries(db_entries)

    # Export all flagged transactions (including optional identifier columns if present)
    extra_cols = [c for c in ("nameOrig", "nameDest") if c in flagged_df.columns]
    export_cols = (
        ["row_number"]
        + REQUIRED_CSV_COLUMNS
        + extra_cols
        + ["fraud_probability", "risk_level", "risk_reasons", "prediction_label"]
    )
    report_csv_bytes = flagged_df[export_cols].to_csv(index=False).encode("utf-8")
    download_filename = _safe_report_filename(filename)
    report_id = _store_report(download_filename, report_csv_bytes)

    display_df = flagged_df.head(MAX_DISPLAY_ROWS)
    flagged_rows = [
        {
            "row_number": int(row["row_number"]),
            "step": int(row["step"]),
            "type": str(row["type"]),
            "amount": float(row["amount"]),
            "oldbalanceOrg": float(row["oldbalanceOrg"]),
            "newbalanceOrig": float(row["newbalanceOrig"]),
            "oldbalanceDest": float(row["oldbalanceDest"]),
            "newbalanceDest": float(row["newbalanceDest"]),
            "fraud_probability": float(row["fraud_probability"]),
            "risk_level": str(row["risk_level"]),
            "risk_reasons": str(row["risk_reasons"]),
        }
        for _, row in display_df.iterrows()
    ]

    return {
        "filename": filename,
        "download_filename": download_filename,
        "report_id": report_id,
        "total_scanned": total_scanned,
        "flagged_count": flagged_count,
        "fraud_rate": fraud_rate,
        "total_money_saved": total_money_saved,
        "flagged_rows": flagged_rows,
        "displayed_count": len(flagged_rows),
        "truncated": flagged_count > MAX_DISPLAY_ROWS,
        "missing_cells_handled": missing_cells_handled,
        "max_batch_rows": MAX_BATCH_ROWS,
        "threshold": threshold_pct,
    }


def _default_form_data() -> dict[str, Any]:
    return {
        "step": "",
        "type": "PAYMENT",
        "amount": "",
        "oldbalanceOrg": "",
        "newbalanceOrig": "",
        "oldbalanceDest": "",
        "newbalanceDest": "",
    }


FEATURE_LABELS: dict[str, tuple[str, str]] = {
    "newbalanceDest": ("Recipient New Balance", "Detects funds failing to arrive or anomalous recipient balances"),
    "oldbalanceOrg": ("Sender Starting Balance", "Identifies full-balance account takeover drains"),
    "amount": ("Transaction Amount", "Flags unusually large transfers exceeding normal limits"),
    "step": ("Transaction Hour", "Captures off-peak and burst temporal attack windows"),
    "oldbalanceDest": ("Recipient Starting Balance", "Flags brand-new mule accounts starting at zero"),
    "type_encoded": ("Payment Channel", "Distinguishes high-risk transfer/cash-out channels"),
    "newbalanceOrig": ("Sender Remaining Balance", "Detects emptied accounts left at zero balance"),
}

CHANNEL_LABELS: dict[str, str] = {
    "TRANSFER": "Account Transfer",
    "CASH_OUT": "Cash Withdrawal",
    "PAYMENT": "Merchant Payment",
    "CASH_IN": "Cash Deposit",
    "DEBIT": "Direct Debit",
}


def get_fraud_analytics() -> dict[str, Any]:
    """Compute live channel fraud distribution (from SQLite or PaySim benchmark) and model decision drivers."""
    init_db()
    with _get_db_connection() as conn:
        channel_rows = conn.execute(
            """
            SELECT
                type,
                COUNT(*) AS total_checked,
                COALESCE(SUM(CASE WHEN prediction = 1 OR status = ? THEN 1 ELSE 0 END), 0) AS fraud_count,
                COALESCE(SUM(CASE WHEN prediction = 1 OR status = ? THEN amount ELSE 0.0 END), 0.0) AS fraud_volume
            FROM audit_logs
            GROUP BY type
            """,
            (STATUS_CONFIRMED, STATUS_CONFIRMED),
        ).fetchall()

    counts_by_type = {
        str(r["type"]): {
            "total_checked": int(r["total_checked"]),
            "fraud_count": int(r["fraud_count"]),
            "fraud_volume": round(float(r["fraud_volume"]), 2),
        }
        for r in channel_rows
    }

    total_live_fraud = sum(v["fraud_count"] for v in counts_by_type.values())
    is_live = total_live_fraud > 0

    # PaySim benchmark distribution when no live fraud alerts have been logged yet
    benchmark_shares = {
        "TRANSFER": 49.9,
        "CASH_OUT": 50.1,
        "PAYMENT": 0.0,
    }
    focus_channels = ("TRANSFER", "CASH_OUT", "PAYMENT")
    channel_breakdown: list[dict[str, Any]] = []

    for ch in focus_channels:
        stats = counts_by_type.get(ch, {"total_checked": 0, "fraud_count": 0, "fraud_volume": 0.0})
        if is_live:
            share = round((stats["fraud_count"] / total_live_fraud) * 100.0, 1)
        else:
            share = benchmark_shares[ch]

        channel_breakdown.append(
            {
                "channel": ch,
                "label": CHANNEL_LABELS.get(ch, ch),
                "fraud_count": stats["fraud_count"],
                "total_checked": stats["total_checked"],
                "fraud_volume": stats["fraud_volume"],
                "share_pct": share,
            }
        )

    # Extract real decision driver weights from the loaded Random Forest model
    model_drivers: list[dict[str, Any]] = []
    if model is not None and hasattr(model, "feature_importances_"):
        feature_names = list(getattr(model, "feature_names_in_", FEATURE_COLUMNS))
        importances = [float(v) for v in model.feature_importances_]
        pairs = sorted(zip(feature_names, importances), key=lambda item: item[1], reverse=True)
        for feat, imp in pairs[:5]:
            friendly_name, desc = FEATURE_LABELS.get(str(feat), (str(feat), ""))
            model_drivers.append(
                {
                    "feature": str(feat),
                    "label": friendly_name,
                    "description": desc,
                    "importance_pct": round(imp * 100.0, 1),
                }
            )
    else:
        fallback = [
            ("newbalanceDest", 26.7),
            ("oldbalanceOrg", 21.9),
            ("amount", 19.2),
            ("step", 17.4),
            ("oldbalanceDest", 9.3),
        ]
        for feat, pct in fallback:
            friendly_name, desc = FEATURE_LABELS[feat]
            model_drivers.append(
                {
                    "feature": feat,
                    "label": friendly_name,
                    "description": desc,
                    "importance_pct": pct,
                }
            )

    return {
        "is_live": is_live,
        "total_live_fraud": total_live_fraud,
        "channel_breakdown": channel_breakdown,
        "model_drivers": model_drivers,
    }


def _render_dashboard(
    request: Request,
    *,
    active_tab: str = "single",
    status_filter: str = "All",
    threshold: float = DEFAULT_FRAUD_THRESHOLD,
    form_data: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    error: str | None = None,
    batch_result: dict[str, Any] | None = None,
    batch_error: str | None = None,
    status_code: int = 200,
) -> HTMLResponse:
    audit_queue = get_audit_queue(status_filter=status_filter)
    analytics = get_fraud_analytics()
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "active_tab": active_tab,
            "transaction_types": list(ALLOWED_TRANSACTION_TYPES),
            "channel_labels": CHANNEL_LABELS,
            "required_csv_columns": REQUIRED_CSV_COLUMNS,
            "max_batch_rows": MAX_BATCH_ROWS,
            "default_threshold": DEFAULT_FRAUD_THRESHOLD,
            "threshold": threshold,
            "presets": PRESETS,
            "form_data": form_data or _default_form_data(),
            "result": result,
            "error": error,
            "batch_result": batch_result,
            "batch_error": batch_error,
            "audit_queue": audit_queue,
            "audit_statuses": [STATUS_PENDING, STATUS_CONFIRMED, STATUS_FALSE_POSITIVE],
            "analytics": analytics,
        },
        status_code=status_code,
    )


@app.get("/", response_class=HTMLResponse)
async def dashboard(
    request: Request,
    tab: str = "single",
    status: str = "All",
) -> HTMLResponse:
    """Render the main fraud detection dashboard."""
    active_tab = tab if tab in ("single", "batch", "audit") else "single"
    return _render_dashboard(request, active_tab=active_tab, status_filter=status)


@app.post("/predict", response_class=HTMLResponse)
async def predict_form(
    request: Request,
    step: str = Form(...),
    type: str = Form(...),
    amount: str = Form(...),
    oldbalanceOrg: str = Form(...),
    newbalanceOrig: str = Form(...),
    oldbalanceDest: str = Form(...),
    newbalanceDest: str = Form(...),
    threshold: Annotated[str, Form()] = str(DEFAULT_FRAUD_THRESHOLD),
) -> HTMLResponse:
    """Handle single-transaction form submissions, persist to SQLite, and render results."""
    raw_form = {
        "step": step,
        "type": type,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest,
    }
    selected_threshold = DEFAULT_FRAUD_THRESHOLD

    try:
        selected_threshold = _normalize_threshold(float(threshold))
        tx = TransactionInput(
            step=int(step),
            type=type,
            amount=float(amount),
            oldbalanceOrg=float(oldbalanceOrg),
            newbalanceOrig=float(newbalanceOrig),
            oldbalanceDest=float(oldbalanceDest),
            newbalanceDest=float(newbalanceDest),
            threshold=selected_threshold,
        )
        result = predict_transaction(tx, threshold=selected_threshold)
        audit_id = log_single_prediction(result, source="Single Check")
        result["audit_id"] = audit_id
        result["timestamp"] = _utc_timestamp()
        error = None
        response_status = 200
    except HTTPException:
        raise
    except (ValidationError, ValueError) as exc:
        result = None
        error = _format_validation_error(exc)
        response_status = 422

    return _render_dashboard(
        request,
        active_tab="single",
        threshold=selected_threshold,
        form_data=raw_form,
        result=result,
        error=error,
        status_code=response_status,
    )


@app.post("/batch/audit", response_class=HTMLResponse)
async def batch_audit_form(
    request: Request,
    file: UploadFile = File(...),
    threshold: Annotated[str, Form()] = str(DEFAULT_FRAUD_THRESHOLD),
) -> HTMLResponse:
    """Handle batch PaySim CSV uploads, log flagged alerts to SQLite, and render audit summary."""
    filename = file.filename or "uploaded.csv"
    selected_threshold = DEFAULT_FRAUD_THRESHOLD

    try:
        selected_threshold = _normalize_threshold(float(threshold))
        if not filename.lower().endswith(".csv"):
            raise ValueError("Please upload a valid .csv file.")
        contents = await file.read()
        batch_result = run_batch_audit(
            contents,
            filename=filename,
            threshold=selected_threshold,
            log_flagged_to_db=True,
        )
        batch_error = None
        response_status = 200
    except HTTPException:
        raise
    except ValueError as exc:
        batch_result = None
        batch_error = str(exc)
        response_status = 422

    return _render_dashboard(
        request,
        active_tab="batch",
        threshold=selected_threshold,
        batch_result=batch_result,
        batch_error=batch_error,
        status_code=response_status,
    )


@app.get("/batch/report/{report_id}")
async def download_fraud_report(report_id: str) -> Response:
    """Download the flagged fraudulent transactions as a CSV report."""
    entry = BATCH_REPORTS.get(report_id)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail="Fraud report not found or expired. Please re-run the batch audit.",
        )

    download_filename, csv_bytes = entry
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{download_filename}"',
        },
    )


@app.get("/batch/sample")
async def download_sample_csv() -> Response:
    """Provide a sample PaySim-formatted CSV for testing Batch CSV Upload & Audit."""
    sample_df = pd.DataFrame(SAMPLE_BATCH_ROWS, columns=REQUIRED_CSV_COLUMNS)
    csv_bytes = sample_df.to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="sample_paysim_transactions.csv"',
        },
    )


@app.post("/audit/{record_id}/status")
async def update_audit_status_form(
    record_id: int,
    status: str = Form(...),
    current_filter: str = Form("All"),
) -> RedirectResponse:
    """Analyst review action: mark an alert as Confirmed Fraud or False Positive."""
    try:
        updated = update_audit_status(record_id, status)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not updated:
        raise HTTPException(status_code=404, detail="Audit record not found.")

    target = "/?tab=audit"
    if current_filter in VALID_AUDIT_STATUSES:
        target = f"/?tab=audit&status={quote(current_filter)}"
    return RedirectResponse(url=target, status_code=303)


@app.post("/audit/clear")
async def clear_audit_log_form() -> RedirectResponse:
    """Clear all saved audit records from SQLite and return to the Audit History tab."""
    clear_audit_logs()
    return RedirectResponse(url="/?tab=audit", status_code=303)


@app.post("/api/predict")
async def predict_api(transaction: TransactionInput) -> dict[str, Any]:
    """JSON API endpoint for programmatic single-transaction fraud checks."""
    try:
        result = predict_transaction(transaction)
        audit_id = log_single_prediction(result, source="Single Check (API)")
        result["audit_id"] = audit_id
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/batch/audit")
async def batch_audit_api(
    file: UploadFile = File(...),
    threshold: Annotated[float, Form()] = DEFAULT_FRAUD_THRESHOLD,
) -> dict[str, Any]:
    """JSON API endpoint for batch CSV fraud auditing."""
    filename = file.filename or "uploaded.csv"
    try:
        if not filename.lower().endswith(".csv"):
            raise ValueError("Please upload a valid .csv file.")
        contents = await file.read()
        return run_batch_audit(
            contents,
            filename=filename,
            threshold=threshold,
            log_flagged_to_db=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/audit")
async def get_audit_api(status: str = "All") -> dict[str, Any]:
    """Return persistent audit queue summary and saved alerts as JSON."""
    return get_audit_queue(status_filter=status)


@app.patch("/api/audit/{record_id}")
async def update_audit_status_api(record_id: int, payload: AuditStatusUpdate) -> dict[str, Any]:
    """Update a saved audit alert's status via JSON API."""
    try:
        updated = update_audit_status(record_id, payload.status)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not updated:
        raise HTTPException(status_code=404, detail="Audit record not found.")

    return {"id": record_id, "status": payload.status, "updated": True}


@app.delete("/api/audit")
async def clear_audit_api() -> dict[str, Any]:
    """Delete all saved audit alerts via JSON API."""
    deleted = clear_audit_logs()
    return {"deleted": deleted}


@app.get("/health")
async def health() -> JSONResponse:
    """Verify fraud_model.joblib and encoder.joblib are loaded and ready for inference."""
    payload = _check_artifacts_health()
    status_code = 200 if payload["ready"] else 503
    return JSONResponse(content=payload, status_code=status_code)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
