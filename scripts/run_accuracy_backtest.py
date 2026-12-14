"""
Walk-Forward Hold-Out Backtest for TCS Financial Forecasting Agent.

How it works (zero data leakage):
  1. Holds out a target quarter (default: "Q4 FY26") and excludes all its PDFs
     from the agent's ingestion list.
  2. Ingests ONLY prior quarters (e.g. Q3 FY26, Q2 FY26, Q1 FY26) into an
     isolated temporary ChromaDB store.
  3. Runs ForecastAgent to generate a forecast for the hold-out quarter.
  4. Extracts actual reported ground-truth figures from the hold-out quarter's
     official PDFs in a separate isolated step.
  5. Compares predicted vs. actuals (MAPE %, margin bps error, completeness,
     extrapolation compliance) and prints a QA scorecard.

Usage:
  1. Ensure `.env` contains a valid `GOOGLE_API_KEY`.
  2. Run from repo root:
       python scripts/run_accuracy_backtest.py --target-quarter "Q4 FY26"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

# Ensure repo root is importable regardless of PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.agents.forecast_agent import ForecastAgent
from app.config import get_settings
from app.rag import chunker, document_loader, vector_store
from app.tools.financial_extractor_tool import EXTRACTION_PROMPT
from app.utils.llm_factory import invoke_with_fallback
from tests.accuracy.metrics import evaluate_forecast


def _reset_runtime_singletons(chroma_dir: str, collection: str) -> None:
    """Point Settings and ChromaDB singleton to an isolated temp directory."""
    os.environ["CHROMA_PERSIST_DIR"] = chroma_dir
    os.environ["CHROMA_COLLECTION"] = collection
    get_settings.cache_clear()
    vector_store._vector_store = None


def _extract_ground_truth(target_quarter: str, cache_dir: Path) -> dict:
    """Download the target quarter's documents and extract reported actuals."""
    candidates = [
        d for d in (
            document_loader.SCREENER_QUARTERLY_PDFS
            + document_loader.TCS_FACTSHEETS
            + document_loader.CONCALL_TRANSCRIPTS
        )
        if d["quarter"] == target_quarter
    ]
    if not candidates:
        raise ValueError(f"No source documents configured for hold-out quarter: {target_quarter}")

    docs = []
    for meta in candidates:
        data = document_loader._fetch_pdf(meta["url"], meta["name"], cache_dir)
        if data:
            docs.append({
                "name": meta["name"],
                "content": data,
                "quarter": meta["quarter"],
                "source": meta["source"],
            })

    screener_table = document_loader._fetch_screener_public_table(quarters=8)
    if screener_table:
        docs.insert(0, screener_table)

    if not docs:
        raise RuntimeError(
            f"Could not download any documents for hold-out quarter {target_quarter}. "
            "Check network access or URL availability."
        )

    chunks = chunker.load_and_chunk(docs)
    financial_chunks = [c for c in chunks if c["is_financial"]][:8] or chunks[:8]
    context = "\n\n---\n\n".join(
        f"[{i}] {c['doc_name']} ({c['quarter']})\n{c['text']}"
        for i, c in enumerate(financial_chunks, 1)
    )
    prompt = EXTRACTION_PROMPT.format(context=context)
    raw, model_used = invoke_with_fallback(
        prompt,
        generation_config={"response_mime_type": "application/json"},
        max_output_tokens=1500,
    )
    parsed = json.loads(raw)
    quarters_list = parsed.get("quarters") or []
    for q in quarters_list:
        if target_quarter.replace(" ", "").lower() in str(q.get("period", "")).replace(" ", "").lower():
            return q
    if quarters_list:
        return quarters_list[0]
    raise RuntimeError(f"Failed to extract ground-truth actuals for {target_quarter}: {raw}")


def run_backtest(target_quarter: str, train_quarters: int, include_market: bool) -> int:
    load_dotenv(REPO_ROOT / ".env")
    if not os.getenv("GOOGLE_API_KEY"):
        print("[ERROR] GOOGLE_API_KEY is not set. Add it to .env or your environment before running live backtests.")
        return 2

    cfg = get_settings()
    cache_dir = Path(cfg.doc_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== TCS Forecast Walk-Forward Backtest (Hold-Out: {target_quarter}) ===")

    # Step 1: Extract Ground Truth from target quarter PDFs
    print(f"[1/3] Extracting actual ground truth for {target_quarter}...")
    actuals = _extract_ground_truth(target_quarter, cache_dir)
    print("      Actuals extracted:", json.dumps(actuals, indent=2))

    # Step 2: Filter out target quarter (and anything newer) to prevent data leakage
    orig_screener = list(document_loader.SCREENER_QUARTERLY_PDFS)
    orig_concall = list(document_loader.CONCALL_TRANSCRIPTS)
    orig_facts = list(document_loader.TCS_FACTSHEETS)
    orig_screener_table = document_loader._fetch_screener_public_table

    def _before_target(items: list) -> list:
        idx = next((i for i, d in enumerate(items) if d["quarter"] == target_quarter), -1)
        return items[idx + 1:] if idx >= 0 else items

    try:
        document_loader.SCREENER_QUARTERLY_PDFS = _before_target(orig_screener)
        document_loader.CONCALL_TRANSCRIPTS = _before_target(orig_concall)
        document_loader.TCS_FACTSHEETS = _before_target(orig_facts)
        # Prevent future-quarter leakage via live Screener HTML table
        document_loader._fetch_screener_public_table = lambda quarters=3: None

        with tempfile.TemporaryDirectory(prefix="tcs_backtest_chroma_", ignore_cleanup_errors=True) as tmp_chroma:
            _reset_runtime_singletons(tmp_chroma, "backtest_collection")
            print(f"[2/3] Running ForecastAgent using {train_quarters} prior quarter(s)...")
            agent = ForecastAgent()
            res = agent.run(
                ticker="TCS",
                request_id=f"backtest-{target_quarter.replace(' ', '-')}",
                quarters=train_quarters,
                sources=["screener", "company-ir"],
                include_market=include_market,
            )
    finally:
        document_loader.SCREENER_QUARTERLY_PDFS = orig_screener
        document_loader.CONCALL_TRANSCRIPTS = orig_concall
        document_loader.TCS_FACTSHEETS = orig_facts
        document_loader._fetch_screener_public_table = orig_screener_table

    if res.get("status") != "success":
        print(f"[ERROR] ForecastAgent failed: {res.get('error')}")
        return 1

    forecast_json = res["result_json"]

    # Step 3: Evaluate Accuracy
    print("[3/3] Scoring forecast accuracy against actuals...\n")
    scorecard = evaluate_forecast(forecast_json, actuals)

    print(f"Predicted Quarter Label : {scorecard['quarter_forecast']} (Expected: {target_quarter})")
    print(f"Schema Valid            : {scorecard['schema_valid']}")
    print(f"Metric Completeness     : {scorecard['completeness'] * 100:.0f}%")
    print(f"Extrapolation (~) Rate  : {scorecard['extrapolation_rate'] * 100:.0f}%")
    print(f"Aggregate MAPE          : {scorecard['mape_pct']}%")
    print(f"Margin MAE (bps)        : {scorecard['margin_mae_bps']} bps\n")

    print(f"{'Metric':<22} | {'Predicted':<14} | {'Actual':<14} | {'Error'}")
    print("-" * 70)
    for name, info in scorecard["metrics"].items():
        err = f"{info['ape_pct']}% APE" if "ape_pct" in info and info["ape_pct"] is not None else (
            f"{info['error_bps']} bps" if info.get("error_bps") is not None else "N/A"
        )
        print(f"{name:<22} | {str(info['predicted_raw']):<14} | {str(actuals.get(name)):<14} | {err}")

    print("\nVERDICT:", "PASS" if scorecard["passed"] else "FAIL")
    return 0 if scorecard["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest TCS ForecastAgent accuracy.")
    parser.add_argument("--target-quarter", default="Q4 FY26", help="Hold-out quarter label (e.g. 'Q4 FY26')")
    parser.add_argument("--train-quarters", type=int, default=3, help="Number of prior quarters to feed the agent")
    parser.add_argument("--include-market", action="store_true", help="Enable live yfinance market snapshot")
    args = parser.parse_args()
    raise SystemExit(run_backtest(args.target_quarter, args.train_quarters, args.include_market))
