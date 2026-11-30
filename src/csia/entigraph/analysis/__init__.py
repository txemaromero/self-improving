"""Analyses of the synthetic corpus: lexical diversity (Table 2.3) and factuality audit (§2.5.2)."""

from csia.entigraph.analysis.factuality_sample import FactualityScores, export_sample, score_annotations
from csia.entigraph.analysis.lexical_diversity import ngram_overlap_percent, synthetic_by_doc

__all__ = [
    "FactualityScores",
    "export_sample",
    "ngram_overlap_percent",
    "score_annotations",
    "synthetic_by_doc",
]
