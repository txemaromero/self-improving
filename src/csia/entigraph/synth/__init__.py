"""Synthetic data generation: EntiGraph and the Rephrase / QA SFT baselines."""

from csia.entigraph.synth.entigraph import (
    EntiGraphGenerator,
    EntiGraphSynthConfig,
    SynthResult,
    estimate_entigraph_cost,
)
from csia.entigraph.synth.parsing import extract_json_object, parse_entities
from csia.entigraph.synth.rephrase import (
    RepeatedSynthConfig,
    RepeatedSynthesizer,
    qa_sft_synthesizer,
    rephrase_synthesizer,
)

__all__ = [
    "EntiGraphGenerator",
    "EntiGraphSynthConfig",
    "RepeatedSynthConfig",
    "RepeatedSynthesizer",
    "SynthResult",
    "estimate_entigraph_cost",
    "extract_json_object",
    "parse_entities",
    "qa_sft_synthesizer",
    "rephrase_synthesizer",
]
