"""EntiGraph evaluations: closed-book QA (§2.4.2), open-book RAG (§2.6) and summarization (§2.4.3)."""

from csia.entigraph.eval.closed_book_qa import (
    QAEvalConfig,
    QAEvalResult,
    build_qa_prompt,
    evaluate_closed_book_qa,
    evaluate_prompts,
)
from csia.entigraph.eval.rag import RAGConfig, RAGResult, estimate_rag_cost, run_rag_eval
from csia.entigraph.eval.summarization import (
    SummarizationConfig,
    SummarizationResult,
    estimate_judge_cost,
    run_summarization_eval,
)

__all__ = [
    "QAEvalConfig",
    "QAEvalResult",
    "RAGConfig",
    "RAGResult",
    "SummarizationConfig",
    "SummarizationResult",
    "build_qa_prompt",
    "estimate_judge_cost",
    "estimate_rag_cost",
    "evaluate_closed_book_qa",
    "evaluate_prompts",
    "run_rag_eval",
    "run_summarization_eval",
]
