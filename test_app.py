import asyncio
import io
import json
import sqlite3

from fastapi import HTTPException
import pandas as pd
from pydantic import ValidationError
import pytest
from starlette.datastructures import UploadFile
from starlette.requests import Request

import main


@pytest.fixture(autouse=True)
def isolated_audit_db(tmp_path, monkeypatch):
    """Point main.DB_PATH to an isolated temporary SQLite file for every test."""
    db_file = tmp_path / "fraud_audit_test.db"
    monkeypatch.setattr(main, "DB_PATH", db_file)
    main.init_db()
    return db_file


def _make_request(path: str = "/", method: str = "GET") -> Request:
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }
    return Request(scope)


def _make_upload(filename: str, content: bytes) -> UploadFile:
    return UploadFile(filename=filename, file=io.BytesIO(content))


def test_health_endpoint() -> None:
    response = asyncio.run(main.health())
    assert response.status_code == 200
    payload = json.loads(response.body.decode("utf-8"))
    assert payload["status"] == "ok"
    assert payload["ready"] is True
    assert payload["model_loaded"] is True
    assert payload["encoder_loaded"] is True
    assert payload["model_file"] == "fraud_model.joblib"
    assert payload["encoder_file"] == "encoder.joblib"
    assert payload["max_batch_rows"] == 100_000
    assert set(payload["transaction_types"]) == {
        "CASH_OUT",
        "PAYMENT",
        "CASH_IN",
        "TRANSFER",
        "DEBIT",
    }


def test_health_endpoint_returns_503_when_artifacts_unloaded(monkeypatch) -> None:
    monkeypatch.setattr(main, "model", None)
    response = asyncio.run(main.health())
    assert response.status_code == 503
    payload = json.loads(response.body.decode("utf-8"))
    assert payload["status"] == "unhealthy"
    assert payload["ready"] is False
    assert payload["model_loaded"] is False
    assert "fraud_model.joblib" in payload["detail"]


def test_dashboard_renders_all_fields_presets_and_tabs() -> None:
    response = asyncio.run(main.dashboard(_make_request("/")))
    assert response.status_code == 200
    html = response.body.decode("utf-8")

    for field in [
        'name="step"',
        'name="type"',
        'name="amount"',
        'name="oldbalanceOrg"',
        'name="newbalanceOrig"',
        'name="oldbalanceDest"',
        'name="newbalanceDest"',
    ]:
        assert field in html

    assert "Check Fraud" in html
    assert "Try Sample: Safe Merchant Payment" in html
    assert "Try Sample: Suspicious Account Drain" in html
    assert "Batch CSV Upload &amp; Audit" in html
    assert "Audit History &amp; Review" in html
    assert "Clear Audit Log" in html
    assert 'action="/batch/audit"' in html
    assert "USD ($)" in html
    assert "LKR (Rs)" in html
    assert "IDR (Rp)" not in html
    assert 'data-money="200000"' in html
    assert 'id="threshold-slider"' in html
    assert "AI Risk Score Threshold" in html
    assert "Fraud Distribution by Payment Channel" in html
    assert "Top Risk Engine Decision Drivers" in html
    assert "Transaction Security Receipt" in html


def test_normal_payment_preset_predicts_legitimate() -> None:
    preset = main.PRESETS["normal_payment"]
    result = main.predict_transaction(main.TransactionInput(**preset))
    assert result["label"] == "Legitimate"
    assert result["is_fraud"] is False
    assert 0.0 <= result["fraud_probability"] < 50.0
    assert len(result["risk_reasons"]) >= 1


def test_fraudulent_transfer_preset_predicts_fraudulent() -> None:
    preset = main.PRESETS["fraudulent_transfer"]
    result = main.predict_transaction(main.TransactionInput(**preset))
    assert result["label"] == "Fraudulent"
    assert result["is_fraud"] is True
    assert result["fraud_probability"] >= 50.0
    assert any("drain" in r.lower() or "high" in r.lower() for r in result["risk_reasons"])


def test_form_predict_renders_result_and_persists_to_sqlite(isolated_audit_db) -> None:
    preset = main.PRESETS["fraudulent_transfer"]
    response = asyncio.run(
        main.predict_form(
            request=_make_request("/predict", "POST"),
            step=str(preset["step"]),
            type=str(preset["type"]),
            amount=str(preset["amount"]),
            oldbalanceOrg=str(preset["oldbalanceOrg"]),
            newbalanceOrig=str(preset["newbalanceOrig"]),
            oldbalanceDest=str(preset["oldbalanceDest"]),
            newbalanceDest=str(preset["newbalanceDest"]),
        )
    )
    assert response.status_code == 200
    html = response.body.decode("utf-8")
    assert "BLOCKED" in html
    assert "Fraudulent" in html
    assert "%" in html

    # Verify direct SQLite persistence on disk
    with sqlite3.connect(str(isolated_audit_db)) as conn:
        rows = conn.execute(
            "SELECT type, amount, fraud_probability, risk_reasons, status FROM audit_logs"
        ).fetchall()

    assert len(rows) == 1
    tx_type, amount, fraud_prob, risk_reasons, status = rows[0]
    assert tx_type == "TRANSFER"
    assert amount == pytest.approx(850000.0)
    assert fraud_prob >= 50.0
    assert len(risk_reasons) > 0
    assert status == main.STATUS_PENDING


def test_form_predict_handles_invalid_type() -> None:
    response = asyncio.run(
        main.predict_form(
            request=_make_request("/predict", "POST"),
            step="1",
            type="INVALID_TYPE",
            amount="100",
            oldbalanceOrg="500",
            newbalanceOrig="400",
            oldbalanceDest="0",
            newbalanceDest="0",
        )
    )
    assert response.status_code == 422
    html = response.body.decode("utf-8")
    assert "Unable to evaluate transaction" in html
    assert "CASH_OUT, PAYMENT, CASH_IN, TRANSFER, DEBIT" in html
    assert main.get_audit_queue()["total_alerts"] == 0


@pytest.mark.parametrize(
    "bad_field",
    ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"],
)
def test_rejects_negative_balance_and_amount_fields(bad_field: str) -> None:
    payload = dict(main.PRESETS["normal_payment"])
    payload[bad_field] = -10.5

    # Pydantic model raises ValidationError (which FastAPI surfaces as HTTP 422)
    with pytest.raises(ValidationError) as exc_info:
        main.TransactionInput(**payload)
    assert bad_field in str(exc_info.value)
    assert "cannot be negative" in str(exc_info.value)

    # HTML form endpoint also returns HTTP 422 with clear error message
    form_kwargs = {k: str(v) for k, v in payload.items()}
    response = asyncio.run(
        main.predict_form(
            request=_make_request("/predict", "POST"),
            **form_kwargs,
        )
    )
    assert response.status_code == 422
    html = response.body.decode("utf-8")
    assert bad_field in html
    assert "cannot be negative" in html


def test_strict_transaction_type_validation() -> None:
    for allowed in ("CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"):
        tx = main.TransactionInput(
            step=1,
            type=allowed,
            amount=100.0,
            oldbalanceOrg=500.0,
            newbalanceOrig=400.0,
            oldbalanceDest=0.0,
            newbalanceDest=100.0,
        )
        assert tx.type == allowed

    with pytest.raises(ValidationError) as exc_info:
        main.TransactionInput(
            step=1,
            type="CRYPTO_SWAP",
            amount=100.0,
            oldbalanceOrg=500.0,
            newbalanceOrig=400.0,
            oldbalanceDest=0.0,
            newbalanceDest=100.0,
        )
    assert "CRYPTO_SWAP" in str(exc_info.value)
    assert "CASH_OUT, PAYMENT, CASH_IN, TRANSFER, DEBIT" in str(exc_info.value)


def test_api_predict_endpoint_logs_to_sqlite() -> None:
    tx = main.TransactionInput(**main.PRESETS["normal_payment"])
    result = asyncio.run(main.predict_api(tx))
    assert result["label"] == "Legitimate"
    assert "fraud_probability" in result
    assert isinstance(result["audit_id"], int)

    queue = main.get_audit_queue()
    assert queue["total_alerts"] == 1
    assert queue["records"][0]["id"] == result["audit_id"]
    assert queue["records"][0]["status"] == main.STATUS_PENDING
    # Legitimate Pending Review check should not inflate blocked fraud amount
    assert queue["total_blocked_amount"] == 0.0


def test_sample_csv_download_and_batch_audit_logs_only_flagged_rows() -> None:
    sample_resp = asyncio.run(main.download_sample_csv())
    assert sample_resp.status_code == 200
    assert "text/csv" in sample_resp.media_type

    audit = main.run_batch_audit(sample_resp.body, filename="sample.csv")
    assert audit["total_scanned"] == len(main.SAMPLE_BATCH_ROWS)
    assert audit["flagged_count"] > 0
    assert audit["fraud_rate"] == round(
        (audit["flagged_count"] / audit["total_scanned"]) * 100.0, 2
    )
    expected_saved = round(sum(r["amount"] for r in audit["flagged_rows"]), 2)
    assert audit["total_money_saved"] == expected_saved

    # Verify descending risk probability ordering
    probs = [r["fraud_probability"] for r in audit["flagged_rows"]]
    assert probs == sorted(probs, reverse=True)

    # Verify only batch-flagged fraud rows were logged into SQLite
    queue = main.get_audit_queue()
    assert queue["total_alerts"] == audit["flagged_count"]
    assert queue["pending_count"] == audit["flagged_count"]
    assert queue["total_blocked_amount"] == expected_saved

    # Verify downloadable CSV report contains exact flagged rows
    report_resp = asyncio.run(main.download_fraud_report(audit["report_id"]))
    assert report_resp.status_code == 200
    assert "attachment;" in report_resp.headers["content-disposition"]
    report_df = pd.read_csv(io.BytesIO(report_resp.body))
    assert len(report_df) == audit["flagged_count"]
    assert "fraud_probability" in report_df.columns
    assert "risk_reasons" in report_df.columns
    assert set(report_df["prediction_label"].unique()) == {"Fraudulent"}


def test_batch_audit_form_renders_cards_table_and_download_button() -> None:
    csv_text = (
        "step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest,isFraud\n"
        "1,PAYMENT,9839.64,C123,170136.0,160296.36,M456,0.0,0.0,0\n"
        "212,TRANSFER,1250000.0,C789,1250000.0,0.0,C999,0.0,0.0,1\n"
        "450,TRANSFER,850000.0,C555,850000.0,0.0,C888,0.0,0.0,1\n"
    ).encode("utf-8")

    response = asyncio.run(
        main.batch_audit_form(
            request=_make_request("/batch/audit", "POST"),
            file=_make_upload("paysim_mini.csv", csv_text),
        )
    )
    assert response.status_code == 200
    html = response.body.decode("utf-8")

    assert "Total Transactions Scanned" in html
    assert "Fraudulent Transactions Flagged" in html
    assert "Fraud Rate (%)" in html
    assert "Total Money Saved" in html
    assert "$2,100,000.00" in html
    assert "66.67%" in html
    assert "Download Fraud Report (.csv)" in html


def test_batch_audit_rejects_missing_columns() -> None:
    bad_csv = b"step,type,amount\n1,PAYMENT,50.0\n"
    response = asyncio.run(
        main.batch_audit_form(
            request=_make_request("/batch/audit", "POST"),
            file=_make_upload("bad.csv", bad_csv),
        )
    )
    assert response.status_code == 422
    html = response.body.decode("utf-8")
    assert "Batch CSV Audit Failed" in html
    assert "Missing required PaySim column(s)" in html


def test_batch_audit_handles_missing_and_nan_numeric_cells_gracefully() -> None:
    csv_with_nans = (
        "step,type,amount,oldbalanceOrg,newbalanceOrig,oldbalanceDest,newbalanceDest\n"
        "1,PAYMENT,9839.64,170136.0,,NaN,0.0\n"
        "450,TRANSFER,850000.0,850000.0,0.0,N/A,\n"
    ).encode("utf-8")

    audit = main.run_batch_audit(csv_with_nans, filename="with_nans.csv")
    assert audit["total_scanned"] == 2
    assert audit["missing_cells_handled"] == 4
    assert audit["flagged_count"] == 1

    # Also verify HTML form renders notice without crashing
    response = asyncio.run(
        main.batch_audit_form(
            request=_make_request("/batch/audit", "POST"),
            file=_make_upload("with_nans.csv", csv_with_nans),
        )
    )
    assert response.status_code == 200
    html = response.body.decode("utf-8")
    assert "missing or non-numeric (NaN) cell(s)" in html


def test_batch_audit_rejects_negative_numeric_values_with_422() -> None:
    neg_csv = (
        "step,type,amount,oldbalanceOrg,newbalanceOrig,oldbalanceDest,newbalanceDest\n"
        "1,PAYMENT,-500.0,1000.0,500.0,0.0,0.0\n"
    ).encode("utf-8")

    response = asyncio.run(
        main.batch_audit_form(
            request=_make_request("/batch/audit", "POST"),
            file=_make_upload("negative.csv", neg_csv),
        )
    )
    assert response.status_code == 422
    html = response.body.decode("utf-8")
    assert "Negative values are not allowed" in html
    assert "amount" in html

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(main.batch_audit_api(_make_upload("negative.csv", neg_csv)))
    assert exc_info.value.status_code == 422
    assert "Negative values are not allowed" in exc_info.value.detail


def test_batch_audit_enforces_100k_row_limit_with_422(monkeypatch) -> None:
    assert main.MAX_BATCH_ROWS == 100_000
    monkeypatch.setattr(main, "MAX_BATCH_ROWS", 3)

    rows = ["step,type,amount,oldbalanceOrg,newbalanceOrig,oldbalanceDest,newbalanceDest"]
    for i in range(4):
        rows.append(f"{i + 1},PAYMENT,100.0,500.0,400.0,0.0,0.0")
    oversized_csv = ("\n".join(rows) + "\n").encode("utf-8")

    form_resp = asyncio.run(
        main.batch_audit_form(
            request=_make_request("/batch/audit", "POST"),
            file=_make_upload("oversized.csv", oversized_csv),
        )
    )
    assert form_resp.status_code == 422
    assert "maximum limit of 3 rows" in form_resp.body.decode("utf-8")

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(main.batch_audit_api(_make_upload("oversized.csv", oversized_csv)))
    assert exc_info.value.status_code == 422
    assert "maximum limit of 3 rows" in exc_info.value.detail


def test_batch_audit_all_legitimate_csv() -> None:
    legit_csv = (
        "step,type,amount,oldbalanceOrg,newbalanceOrig,oldbalanceDest,newbalanceDest\n"
        "1,PAYMENT,9839.64,170136.0,160296.36,0.0,0.0\n"
        "10,PAYMENT,1250.5,45000.0,43749.5,0.0,0.0\n"
    ).encode("utf-8")
    audit = main.run_batch_audit(legit_csv, filename="clean.csv")
    assert audit["total_scanned"] == 2
    assert audit["flagged_count"] == 0
    assert audit["fraud_rate"] == 0.0
    assert audit["total_money_saved"] == 0.0
    assert audit["flagged_rows"] == []
    assert main.get_audit_queue()["total_alerts"] == 0


def test_analyst_review_queue_confirm_dismiss_and_clear() -> None:
    # Log 2 fraudulent transactions across single check + batch upload
    fraud_tx = main.TransactionInput(**main.PRESETS["fraudulent_transfer"])
    single_res = asyncio.run(main.predict_api(fraud_tx))
    first_id = single_res["audit_id"]

    csv_bytes = (
        "step,type,amount,oldbalanceOrg,newbalanceOrig,oldbalanceDest,newbalanceDest\n"
        "212,TRANSFER,1250000.0,1250000.0,0.0,0.0,0.0\n"
    ).encode("utf-8")
    main.run_batch_audit(csv_bytes, filename="session2.csv")

    queue_before = main.get_audit_queue()
    assert queue_before["total_alerts"] == 2
    assert queue_before["pending_count"] == 2
    assert queue_before["total_blocked_amount"] == pytest.approx(2100000.0)

    second_id = next(r["id"] for r in queue_before["records"] if r["id"] != first_id)

    # Confirm Fraud on first alert via form action
    confirm_resp = asyncio.run(
        main.update_audit_status_form(first_id, status=main.STATUS_CONFIRMED, current_filter="All")
    )
    assert confirm_resp.status_code == 303
    assert "tab=audit" in confirm_resp.headers["location"]

    # Dismiss second alert as False Positive via API
    dismiss_resp = asyncio.run(
        main.update_audit_status_api(
            second_id, main.AuditStatusUpdate(status=main.STATUS_FALSE_POSITIVE)
        )
    )
    assert dismiss_resp["updated"] is True

    # Re-query SQLite to verify persistent state & updated Total Blocked Amount
    queue_after = main.get_audit_queue()
    assert queue_after["total_alerts"] == 2
    assert queue_after["pending_count"] == 0
    assert queue_after["confirmed_count"] == 1
    assert queue_after["false_positive_count"] == 1
    # Only the confirmed $850,000 remains blocked; dismissed $1,250,000 is excluded
    assert queue_after["total_blocked_amount"] == pytest.approx(850000.0)

    # Verify Audit History & Review tab HTML renders saved alerts & action buttons
    audit_page = asyncio.run(main.dashboard(_make_request("/?tab=audit"), tab="audit"))
    html = audit_page.body.decode("utf-8")
    assert "Analyst Review Queue" in html
    assert "$850,000.00" in html
    assert "Confirmed Fraud" in html
    assert "False Positive" in html
    assert "Confirm Fraud" in html
    assert "Dismiss (False Positive)" in html

    # Verify status filtering works
    confirmed_only = main.get_audit_queue(status_filter=main.STATUS_CONFIRMED)
    assert len(confirmed_only["records"]) == 1
    assert confirmed_only["records"][0]["id"] == first_id

    # Clear Audit Log and verify SQLite table is empty
    clear_resp = asyncio.run(main.clear_audit_log_form())
    assert clear_resp.status_code == 303
    queue_cleared = main.get_audit_queue()
    assert queue_cleared["total_alerts"] == 0
    assert queue_cleared["total_blocked_amount"] == 0.0
    assert queue_cleared["records"] == []


class _StubModel:
    """Deterministic stub model returning a fixed fraud probability for threshold testing."""

    classes_ = [0, 1]
    n_features_in_ = 7

    def __init__(self, fraud_prob: float) -> None:
        self.fraud_prob = fraud_prob

    def predict(self, x):
        import numpy as np

        return np.array([1 if self.fraud_prob >= 0.5 else 0] * len(x))

    def predict_proba(self, x):
        import numpy as np

        return np.array([[1.0 - self.fraud_prob, self.fraud_prob]] * len(x))


def test_default_30_percent_threshold_flags_35_percent_as_fraudulent(monkeypatch) -> None:
    assert main.DEFAULT_FRAUD_THRESHOLD == 30.0
    monkeypatch.setattr(main, "model", _StubModel(0.35))

    tx = main.TransactionInput(**main.PRESETS["normal_payment"])
    # Default 30% cutoff flags 35% probability as Fraudulent (instead of waiting until 50%)
    res_default = main.predict_transaction(tx)
    assert res_default["fraud_probability"] == pytest.approx(35.0)
    assert res_default["threshold"] == pytest.approx(30.0)
    assert res_default["is_fraud"] is True
    assert res_default["label"] == "Fraudulent"
    assert res_default["prediction"] == 1

    # Raising the cutoff slider to 50% classifies the same 35% transaction as Legitimate
    res_50 = main.predict_transaction(tx, threshold=50.0)
    assert res_50["threshold"] == pytest.approx(50.0)
    assert res_50["is_fraud"] is False
    assert res_50["label"] == "Legitimate"
    assert res_50["prediction"] == 0

    # Decimal threshold (0.30) is normalized identically to 30%
    res_decimal = main.predict_transaction(tx, threshold=0.30)
    assert res_decimal["threshold"] == pytest.approx(30.0)
    assert res_decimal["is_fraud"] is True


def test_exact_30_percent_boundary_is_fraudulent_and_slider_form_works(monkeypatch) -> None:
    monkeypatch.setattr(main, "model", _StubModel(0.30))

    form_30 = asyncio.run(
        main.predict_form(
            request=_make_request("/predict", "POST"),
            step="1",
            type="TRANSFER",
            amount="10000",
            oldbalanceOrg="10000",
            newbalanceOrig="0",
            oldbalanceDest="0",
            newbalanceDest="0",
            threshold="30",
        )
    )
    assert form_30.status_code == 200
    html_30 = form_30.body.decode("utf-8")
    assert "BLOCKED" in html_30
    assert "Fraudulent" in html_30

    form_40 = asyncio.run(
        main.predict_form(
            request=_make_request("/predict", "POST"),
            step="1",
            type="TRANSFER",
            amount="10000",
            oldbalanceOrg="10000",
            newbalanceOrig="0",
            oldbalanceDest="0",
            newbalanceDest="0",
            threshold="40",
        )
    )
    assert form_40.status_code == 200
    html_40 = form_40.body.decode("utf-8")
    assert "APPROVED" in html_40
    assert "Legitimate" in html_40


def test_batch_audit_respects_custom_sensitivity_threshold(monkeypatch) -> None:
    monkeypatch.setattr(main, "model", _StubModel(0.35))
    csv_bytes = (
        "step,type,amount,oldbalanceOrg,newbalanceOrig,oldbalanceDest,newbalanceDest\n"
        "10,TRANSFER,50000.0,50000.0,0.0,0.0,0.0\n"
    ).encode("utf-8")

    audit_default = main.run_batch_audit(csv_bytes, filename="borderline.csv")
    assert audit_default["threshold"] == pytest.approx(30.0)
    assert audit_default["flagged_count"] == 1

    audit_strict_50 = main.run_batch_audit(csv_bytes, filename="borderline.csv", threshold=50.0)
    assert audit_strict_50["threshold"] == pytest.approx(50.0)
    assert audit_strict_50["flagged_count"] == 0


def test_invalid_threshold_rejected_with_422() -> None:
    with pytest.raises(ValidationError):
        main.TransactionInput(**main.PRESETS["normal_payment"], threshold=150.0)

    bad_resp = asyncio.run(
        main.predict_form(
            request=_make_request("/predict", "POST"),
            step="1",
            type="PAYMENT",
            amount="100",
            oldbalanceOrg="500",
            newbalanceOrig="400",
            oldbalanceDest="0",
            newbalanceDest="0",
            threshold="0",
        )
    )
    assert bad_resp.status_code == 422
    assert "threshold" in bad_resp.body.decode("utf-8").lower()
