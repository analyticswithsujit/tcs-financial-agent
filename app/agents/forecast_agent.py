"""
app/agents/forecast_agent.py - ForecastAgent for TCS financial forecasting.

Key design decisions vs friend's project:
  - Google Gemini instead of OpenAI GPT-4o
  - Sequential tool calls (financial_data_extractor -> qualitative_analysis_tool
    -> optional market_data_tool -> synthesis) instead of an LLM-driven
    AgentExecutor tool-calling loop. Gemini's function-calling protocol now
    requires a `thought_signature` on every functionCall part to be echoed
    back on the next turn; LangChain's AgentExecutor does not round-trip that
    field, so multi-turn tool calling fails with a 400 from the API. Since
    the tool sequence here is fixed (not dynamically chosen by the model),
    calling the tools directly sidesteps the issue entirely and also cuts
    the number of LLM round-trips per request.
  - ChromaDB persistent store instead of FAISS in-memory
  - Automatic model fallback: gemini-flash-latest → gemini-1.5-flash →
    gemini-1.5-pro on 429 / 503 / quota errors (see app/utils/llm_factory.py)
"""
import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import ValidationError

from app.config import get_settings
from app.rag.chunker import load_and_chunk
from app.rag.document_loader import get_candidate_documents, load_documents
from app.rag.vector_store import get_ingested_doc_names, ingest_documents, is_populated
from app.schemas.forecast import ForecastOutput
from app.tools.financial_extractor_tool import financial_data_extractor
from app.tools.market_data_tool import market_data_tool
from app.tools.qualitative_analysis_tool import qualitative_analysis_tool
from app.utils.llm_factory import invoke_with_fallback

logger = logging.getLogger(__name__)

# Note: {{ and }} produce literal { } in the formatted string sent to the LLM.
SYNTHESIS_PROMPT = (
    "You are an expert financial analyst specialising in Indian IT services companies, "
    "particularly Tata Consultancy Services (TCS).\n\n"
    "Below is data already extracted for the last {quarters} quarter(s) by dedicated "
    "extraction tools. Synthesise it into a single structured JSON forecast for the "
    "upcoming quarter.\n\n"
    "Financial metrics (from financial_data_extractor - historical actuals for each of the "
    "last {quarters} reported quarter(s), most recent first):\n{financial_data}\n\n"
    "Qualitative analysis (from qualitative_analysis_tool):\n{qualitative_data}\n\n"
    "Market snapshot (from market_data_tool, only present if requested):\n{market_data}\n\n"
    "How to derive financial_metrics for the UPCOMING quarter (which has not been reported "
    "yet, so there are no actuals for it):\n"
    "- Take the most recent reported quarter's actuals as your baseline.\n"
    "- If the historical quarters show a clear trend (e.g. QoQ/YoY growth rate, margin "
    "direction), extrapolate that trend forward one quarter. Prefix extrapolated figures "
    "with '~' (e.g. \"~65,000\") to signal they are estimates, not reported actuals.\n"
    "- Only leave a field null if the historical data provided genuinely has no basis for "
    "even a rough estimate (e.g. the metric was never extracted for any quarter).\n"
    "- Do not invent a number that has no relationship to the historical data - extrapolating "
    "from a real trend is expected and required; inventing an unrelated figure is not.\n\n"
    "CRITICAL - your response must be ONLY valid JSON (no markdown, no prose):\n\n"
    '{{\n'
    '  "quarter_forecast": "<upcoming quarter label, e.g. Q1 FY27>",\n'
    '  "financial_metrics": {{\n'
    '    "revenue_crore": "<string or null>",\n'
    '    "revenue_growth_yoy": "<string or null>",\n'
    '    "net_profit_crore": "<string or null>",\n'
    '    "operating_margin": "<string or null>",\n'
    '    "ebitda_margin": "<string or null>",\n'
    '    "eps": "<string or null>"\n'
    '  }},\n'
    '  "qualitative_analysis": {{\n'
    '    "management_tone": "positive|cautious|negative",\n'
    '    "key_themes": ["<theme>"],\n'
    '    "forward_looking_statements": ["<quote>"],\n'
    '    "risks": ["<risk>"],\n'
    '    "opportunities": ["<opportunity>"]\n'
    '  }},\n'
    '  "market_snapshot": null,\n'
    '  "overall_outlook": "<2-3 sentence narrative forecast>",\n'
    '  "confidence_score": 0.0,\n'
    '  "source_documents": ["<filename>"]\n'
    '}}\n\n'
    "Rules:\n"
    "- Every number must be either a reported actual or a trend-based extrapolation from "
    "the data provided above (marked with '~'). Never invent a figure with no basis in it.\n"
    "- Set confidence_score 0.0-1.0 based on data completeness (extrapolated financial_metrics "
    "should lower confidence_score somewhat versus having actual reported figures).\n"
    "- market_snapshot = null unless market data was provided above."
)


def _normalize_market_ticker(ticker: str) -> str:
    """Ensure Indian equities default to NSE suffix for Yahoo Finance lookups."""
    cleaned = ticker.strip().upper()
    if "." not in cleaned and cleaned == "TCS":
        return "TCS.NS"
    return cleaned


def _ingest_if_needed(quarters: int, sources: List[str]) -> None:
    candidates = get_candidate_documents(quarters=quarters, sources=sources)
    expected_names = {doc["name"] for doc in candidates}

    if is_populated():
        ingested_names = get_ingested_doc_names()
        missing_names = expected_names - ingested_names
        if not missing_names:
            logger.info("Vector store already covers all %d requested documents - skipping ingestion", len(expected_names))
            return
        logger.info("Vector store missing %d requested document(s) - ingesting delta...", len(missing_names))
        raw_docs = load_documents(quarters=quarters, sources=sources, only_names=missing_names)
    else:
        logger.info("Vector store empty - loading and indexing documents...")
        raw_docs = load_documents(quarters=quarters, sources=sources)

    if not raw_docs:
        logger.warning("No documents downloaded for ingestion")
        return

    chunks = load_and_chunk(raw_docs)
    added = ingest_documents(chunks)
    logger.info("Ingested %d chunks into ChromaDB", added)


class ForecastAgent:
    """
    ForecastAgent that runs the financial/qualitative/market tools as a fixed
    sequential pipeline, then makes a single LLM call to synthesise the
    structured JSON forecast from their combined output.

    Model fallback is handled transparently by invoke_with_fallback():
    if the primary model (from config) returns a 429 / 503 / quota error,
    the call is automatically retried with gemini-1.5-flash, then
    gemini-1.5-pro. Auth and content-policy errors are not retried.
    """

    def __init__(self):
        cfg = get_settings()
        self._primary_model = cfg.google_model
        logger.info("ForecastAgent initialised (primary LLM: %s)", self._primary_model)

    def _parse_output(self, raw: str) -> dict:
        cleaned = raw.strip()
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        try:
            try:
                parsed = json.loads(cleaned)
            except json.JSONDecodeError:
                start, end = cleaned.find("{"), cleaned.rfind("}")
                if start == -1 or end <= start:
                    raise
                parsed = json.loads(cleaned[start : end + 1])
            return ForecastOutput.model_validate(parsed).model_dump()
        except (json.JSONDecodeError, ValidationError, Exception) as exc:
            logger.warning("ForecastOutput validation/parse failed (%s) - returning safe schema fallback", exc)
            fallback = ForecastOutput(
                overall_outlook="Structured forecast validation failed; see parse_error.",
                confidence_score=0.0,
            ).model_dump()
            fallback["raw_output"] = raw
            fallback["parse_error"] = str(exc)
            return fallback

    def _run_pipeline(
        self,
        ticker: str,
        request_id: str,
        quarters: int,
        sources: List[str],
        include_market: bool,
    ) -> Dict[str, Any]:
        _ingest_if_needed(quarters, sources)

        tools_used = []

        financial_data = financial_data_extractor.invoke(
            f"Extract financial metrics for {ticker} for the last {quarters} quarter(s)"
        )
        tools_used.append("financial_data_extractor")

        qualitative_data = qualitative_analysis_tool.invoke(
            f"Summarise management tone, guidance, deal wins, and risks for {ticker} "
            f"over the last {quarters} quarter(s)"
        )
        tools_used.append("qualitative_analysis_tool")

        market_data = "Not requested"
        if include_market:
            market_data = market_data_tool.invoke(_normalize_market_ticker(ticker))
            tools_used.append("market_data_tool")

        prompt = SYNTHESIS_PROMPT.format(
            quarters=quarters,
            financial_data=financial_data,
            qualitative_data=qualitative_data,
            market_data=market_data,
        )

        # invoke_with_fallback returns (content, model_actually_used)
        raw_output, model_used = invoke_with_fallback(prompt)

        forecast = self._parse_output(raw_output)
        forecast["_metadata"] = {
            "request_id": request_id,
            "ticker": ticker,
            "tools_used": tools_used,
            "analysis_date": datetime.now(timezone.utc).isoformat(),
            "llm_provider": "google",
            "llm_model": model_used,
        }

        return {
            "status": "success",
            "ticker": ticker,
            "request_id": request_id,
            "result_json": forecast,
            "tools_used": tools_used,
        }

    def run(
        self,
        ticker: str = "TCS",
        request_id: str = "",
        quarters: int = 3,
        sources: List[str] = None,
        include_market: bool = False,
    ) -> Dict[str, Any]:
        if sources is None:
            sources = ["screener", "company-ir"]
        try:
            return self._run_pipeline(ticker, request_id, quarters, sources, include_market)
        except Exception as exc:
            logger.exception("ForecastAgent.run() failed")
            return {"status": "error", "ticker": ticker, "request_id": request_id,
                    "error": str(exc)}
