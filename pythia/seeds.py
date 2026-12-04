"""Single source of truth for every random seed in the pipeline.

The defaults are the seeds used for the article. Set environment variables
to run an analysis with different fold assignment and estimator seeds:

    PYTHIA_SPLIT_SEED=123456
    PYTHIA_MODEL_SEEDS=11,22,33,44,55

``SPLIT_SEED`` controls the grouped fold assignment. ``MODEL_SEEDS`` are the
estimator seeds used for stochastic classifiers in homology-clustered cross-validation.
"""

from __future__ import annotations

import os

DEFAULT_SPLIT_SEED = 650938
DEFAULT_MODEL_SEEDS = [175289, 898294, 724857, 896698, 472014]


def _split_seed() -> int:
    raw = os.environ.get("PYTHIA_SPLIT_SEED")
    return DEFAULT_SPLIT_SEED if raw is None else int(raw)


def _model_seeds() -> list[int]:
    raw = os.environ.get("PYTHIA_MODEL_SEEDS")
    if raw is None:
        return list(DEFAULT_MODEL_SEEDS)
    seeds = [int(value) for value in raw.split(",") if value.strip()]
    if len(seeds) != len(DEFAULT_MODEL_SEEDS):
        raise ValueError(
            f"PYTHIA_MODEL_SEEDS must supply {len(DEFAULT_MODEL_SEEDS)} integers, got {len(seeds)}"
        )
    return seeds


SPLIT_SEED = _split_seed()
MODEL_SEEDS = _model_seeds()
