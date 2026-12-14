"""
Financial forecast accuracy evaluation metrics and ground-truth comparison helpers.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from app.schemas.forecast import ForecastOutput

_VALUE_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def parse_metric_value(raw: Any) -> Tuple[Optional[float], bool]:
    """
    Parse a forecasted or reported metric string into (float_value, is_extrapolated).

    Examples:
        "~65,000"        -> (65000.0, True)
        "24.5%"          -> (24.5, False)
        "~64,000-65,000" -> (64500.0, True)
        None / "null"    -> (None, False)
    """
    if raw is None:
        return None, False
    if isinstance(raw, (int, float)):
        return float(raw), False

    text = str(raw).strip()
    if not text or text.lower() in {"null", "none", "n/a", "na", "—", "-"}:
        return None, False

    is_extrapolated = text.startswith("~")
    cleaned = text.lstrip("~").strip()

    # Handle numeric ranges like "64,000 - 65,000" or "24.0% to 24.5%"
    matches = _VALUE_RE.findall(cleaned)
    if not matches:
        return None, is_extrapolated

    nums = [float(m.replace(",", "")) for m in matches]
    if len(nums) >= 2 and ("-" in cleaned[1:] or "to" in cleaned.lower()):
        return round((nums[0] + nums[1]) / 2.0, 4), is_extrapolated

    return nums[0], is_extrapolated


def compute_ape(predicted: Optional[float], actual: Optional[float]) -> Optional[float]:
    """Absolute Percentage Error (%)."""
    if predicted is None or actual is None or actual == 0:
        return None
    return round(abs(predicted - actual) / abs(actual) * 100.0, 2)


def compute_bps_error(predicted_pct: Optional[float], actual_pct: Optional[float]) -> Optional[float]:
    """Basis-points error for percentage metrics (1.00% = 100 bps)."""
    if predicted_pct is None or actual_pct is None:
        return None
    return round(abs(predicted_pct - actual_pct) * 100.0, 1)


def evaluate_forecast(
    forecast_result: Dict[str, Any],
    actual_metrics: Dict[str, Any],
    mape_threshold_pct: float = 5.0,
    margin_bps_threshold: float = 150.0,
    min_completeness: float = 0.8,
) -> Dict[str, Any]:
    """
    Compare a ForecastAgent `result_json` dict against ground-truth `actual_metrics`.

    Returns a structured scorecard with per-metric errors, aggregate MAPE,
    margin MAE in basis points, schema validity, completeness, and pass/fail flags.
    """
    # 1. Schema compliance via Pydantic ForecastOutput
    schema_valid = True
    schema_errors: List[str] = []
    try:
        ForecastOutput.model_validate(forecast_result)
    except Exception as exc:
        schema_valid = False
        schema_errors.append(str(exc))

    fm = forecast_result.get("financial_metrics") or {}
    amount_fields = ("revenue_crore", "net_profit_crore", "eps")
    pct_fields = ("revenue_growth_yoy", "operating_margin", "ebitda_margin")
    all_fields = amount_fields + pct_fields

    metric_details: Dict[str, Dict[str, Any]] = {}
    apes: List[float] = []
    margin_bps_errors: List[float] = []
    non_null_count = 0
    extrapolated_count = 0

    for field in all_fields:
        pred_raw = fm.get(field)
        act_raw = actual_metrics.get(field)
        pred_val, is_extrap = parse_metric_value(pred_raw)
        act_val, _ = parse_metric_value(act_raw)

        if pred_val is not None:
            non_null_count += 1
            if is_extrap:
                extrapolated_count += 1

        entry: Dict[str, Any] = {
            "predicted_raw": pred_raw,
            "predicted": pred_val,
            "actual": act_val,
            "is_extrapolated": is_extrap,
        }

        if field in amount_fields:
            ape = compute_ape(pred_val, act_val)
            entry["ape_pct"] = ape
            if ape is not None:
                apes.append(ape)
        else:
            bps = compute_bps_error(pred_val, act_val)
            entry["error_bps"] = bps
            if field in ("operating_margin", "ebitda_margin") and bps is not None:
                margin_bps_errors.append(bps)

        metric_details[field] = entry

    completeness = round(non_null_count / len(all_fields), 2)
    extrapolation_rate = (
        round(extrapolated_count / non_null_count, 2) if non_null_count > 0 else 0.0
    )
    mape_pct = round(sum(apes) / len(apes), 2) if apes else None
    margin_mae_bps = (
        round(sum(margin_bps_errors) / len(margin_bps_errors), 1)
        if margin_bps_errors
        else None
    )

    passed = (
        schema_valid
        and completeness >= min_completeness
        and mape_pct is not None
        and mape_pct <= mape_threshold_pct
        and (margin_mae_bps is None or margin_mae_bps <= margin_bps_threshold)
    )

    return {
        "quarter_forecast": forecast_result.get("quarter_forecast"),
        "schema_valid": schema_valid,
        "schema_errors": schema_errors,
        "completeness": completeness,
        "extrapolation_rate": extrapolation_rate,
        "mape_pct": mape_pct,
        "margin_mae_bps": margin_mae_bps,
        "metrics": metric_details,
        "passed": passed,
    }
