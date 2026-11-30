"""Shared infrastructure for every csia module (docs/ARCHITECTURE.md §3).

Top-level modules (``entigraph``, ``s1``, ``sbp``, ``researcher``) may import ``csia.core`` but never
each other; anything two modules need lives here.
"""
