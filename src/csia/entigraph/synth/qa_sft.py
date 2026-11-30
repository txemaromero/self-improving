"""QA SFT synthetic baseline (Ap. A.3): question/answer paraphrases at temperature 1.0 up to 28M tokens."""

from csia.entigraph.synth.rephrase import (
    QA_SFT_TOKENS_QUALITY,
    RepeatedSynthConfig,
    RepeatedSynthesizer,
    qa_sft_synthesizer,
)

__all__ = ["QA_SFT_TOKENS_QUALITY", "RepeatedSynthConfig", "RepeatedSynthesizer", "qa_sft_synthesizer"]
