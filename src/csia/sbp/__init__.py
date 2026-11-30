"""Synthetic Bootstrapped Pretraining (thesis §3.2–3.6, App. B.1–B.3).

Property P2: a language model generates its own training signal from its pretraining corpus, with no
external teacher (no distillation): a synthesizer learns p(d2 | d1) over related document pairs and
synthesizes new documents that are mixed into compute-matched pretraining.
"""
