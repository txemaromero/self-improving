"""Automated AI researcher with execution-guided search (thesis Ch. 4, App. C).

Property P3: the system decides its own learning algorithm. Ideas in natural language are implemented as code
diffs by an executor LLM, run in a sandbox and scored by a protected evaluator; best-of-N, execution-guided
evolutionary search (Algorithm 1) and RL optimise ``env.value(idea)`` (§4.2.1).
"""
