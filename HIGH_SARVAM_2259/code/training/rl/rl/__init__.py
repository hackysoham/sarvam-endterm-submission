"""GRPO-style RL stage for the Sarvam Hindi->English S2ST model (Hibiki-Zero-3B, v2_best start).

Layout: common (paths, summary, deadline), textnorm (eval-compatible normalisers), clipprep (pause
units, checkpoints, deadlines, negations, entities: pure functions), hub (two-token HF access,
background uploads), weights (locate / merge v2_best), gen (recording batched generator), prep (data
prep driver), p1 (merge reproduction test). Spec: RL_SPEC.md; runbook: RL_RUNBOOK.md.
"""
