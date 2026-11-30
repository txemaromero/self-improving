"""Corpora for EntiGraph: QuALITY, Coursera, generic user corpora, replay and instruction data."""

from csia.entigraph.data.coursera import download_coursera, load_coursera, parse_coursera_records
from csia.entigraph.data.fixture import make_fixture_corpus
from csia.entigraph.data.generic_corpus import load_generic_corpus
from csia.entigraph.data.quality import check_counts, download_quality, load_quality, parse_quality_records
from csia.entigraph.data.schema import Article, Corpus, Question, format_name, uncapitalize_first

__all__ = [
    "Article",
    "Corpus",
    "Question",
    "check_counts",
    "download_coursera",
    "download_quality",
    "format_name",
    "load_coursera",
    "load_generic_corpus",
    "load_quality",
    "make_fixture_corpus",
    "parse_coursera_records",
    "parse_quality_records",
    "uncapitalize_first",
]
