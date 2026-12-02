"""Lightweight offline retrieval evaluation for TCS Financial Agent (Recall@3 & MRR)."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

for mod in ("chromadb", "chromadb.config", "langchain_chroma", "langchain_google_genai"):
    if mod not in sys.modules:
        sys.modules[mod] = types.ModuleType(mod)
sys.modules["chromadb"].PersistentClient = MagicMock()
sys.modules["chromadb.config"].Settings = MagicMock()
sys.modules["langchain_chroma"].Chroma = MagicMock()
sys.modules["langchain_google_genai"].GoogleGenerativeAIEmbeddings = MagicMock()

from app.rag.vector_store import hybrid_rrf_fuse  # noqa: E402

CORPUS = [
    {"doc_name": "tcs_q4_fy26_financials.pdf", "text": "TCS Q4 FY26 revenue INR 64,479 crore, operating margin 24.5%, net profit INR 12,224 crore."},
    {"doc_name": "tcs_q4_fy26_commentary.pdf", "text": "Management commentary: BFSI and North America showed cautious recovery with strong TCV deal wins of $12.2B."},
    {"doc_name": "tcs_esg_report.pdf", "text": "Sustainability update: TCS reduced Scope 1 and 2 emissions by 70% across Indian campuses."},
    {"doc_name": "tcs_q3_fy26_financials.pdf", "text": "TCS Q3 FY26 EBITDA margin 26.1%, EPS INR 33.4, attrition fell to 12.3%."},
]

EVAL_SET = [
    ("Q4 FY26 revenue and operating margin", "tcs_q4_fy26_financials.pdf"),
    ("BFSI deal wins TCV management commentary", "tcs_q4_fy26_commentary.pdf"),
    ("Q3 FY26 EBITDA margin and EPS", "tcs_q3_fy26_financials.pdf"),
    ("Scope 1 emissions sustainability", "tcs_esg_report.pdf"),
]


def main() -> None:
    hits_at_3 = 0
    mrr_sum = 0.0
    for query, expected_doc in EVAL_SET:
        ranked = hybrid_rrf_fuse(query, CORPUS, k=3)
        docs = [r["doc_name"] for r in ranked]
        if expected_doc in docs:
            hits_at_3 += 1
            mrr_sum += 1.0 / (docs.index(expected_doc) + 1)
    n = len(EVAL_SET)
    print(f"Offline Hybrid RRF Eval ({n} queries) -> Recall@3: {hits_at_3/n:.2%}, MRR: {mrr_sum/n:.3f}")


if __name__ == "__main__":
    main()
