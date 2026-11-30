"""Oracle-signal diagnostic (diagnostic only).

Appends one feature equal to the realized target plus Gaussian noise to a
feature table.  It exists to ask whether a predictor family can use a strong
signal when one is present.  It is never part of selection, the main table or
any production path:

* activation is guarded: ``oracle_context`` raises ``OracleGuardError`` unless
  its direct caller is one of the allowlisted files and no frame on the call
  stack belongs to a production or main-table path;
* the production ``build_feature_table`` is only replaced inside the context
  manager, and is restored on exit;
* the noise scale is a fixed multiple of the training-split target standard
  deviation, computed from training labels alone.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import os
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

#: The release driver that can activate the diagnostic.
ALLOWED_CALLER_FILES = frozenset({"predictor_check_v1.py"})

#: Path fragments of production, main-table and decision-training code.  Any
#: frame whose file path contains one of these makes activation fail.
DENIED_PATH_FRAGMENTS = (
    "/harness/",
    "/pipeline/",
    "/experiments/",
    "main_results",
    "/paper/",
)

MULTIPLES = (0.25, 0.5, 1.0)


class OracleGuardError(PermissionError):
    """The oracle diagnostic was reached from a path that must never see it."""


def _check_stack(frames: Sequence[inspect.FrameInfo]) -> None:
    """``frames[0]`` is this function's caller chain start (the activation call)."""
    files = [os.path.abspath(f.filename).replace(os.sep, "/") for f in frames]
    for path in files:
        for fragment in DENIED_PATH_FRAGMENTS:
            if fragment in path:
                raise OracleGuardError(
                    f"oracle diagnostic refused: call stack contains production path {path!r}")
    if not files or os.path.basename(files[0]) not in ALLOWED_CALLER_FILES:
        raise OracleGuardError(
            f"oracle diagnostic refused: direct caller {files[:1]!r} is not an allowlisted file")


def train_target_std(train_targets: Sequence[float]) -> float:
    """Population standard deviation of the training-split realized target."""
    arr = np.asarray(train_targets, dtype=np.float64)
    if arr.size < 2 or not np.isfinite(arr).all():
        raise ValueError("training targets must be finite with at least two rows")
    return float(arr.std())


def noise_scale(train_targets: Sequence[float], multiple: float) -> float:
    """Noise standard deviation: ``multiple`` times the training target std."""
    if not multiple > 0:
        raise ValueError("noise multiple must be positive")
    return float(multiple) * train_target_std(train_targets)


def leak_values(realized: np.ndarray, sigma: float, *, base_seed: int, level_index: int,
                split: str) -> np.ndarray:
    """Realized value plus N(0, sigma^2) noise from a fixed per-(level, split) stream.

    The stream depends only on frozen constants, so every candidate fit, every
    refit and every predictor family sees identical noise for a given split.
    """
    digest = hashlib.sha256(f"{split}".encode()).digest()[:4]
    seq = np.random.SeedSequence([int(base_seed), int(level_index), int.from_bytes(digest, "big")])
    noise = np.random.default_rng(seq).standard_normal(len(realized))
    return np.asarray(realized, dtype=np.float64) + float(sigma) * noise


ORACLE_FEATURE_NAME = "oracle_signal::target_plus_noise"


def append_oracle_column(table: Any, values: np.ndarray) -> Any:
    """Return a copy of ``table`` with one extra trailing column."""
    from dataclasses import replace
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (table.matrix.shape[0],):
        raise ValueError("oracle column length differs from table rows")
    matrix = np.concatenate([table.matrix, values[:, None]], axis=1)
    dicts = [{**row, ORACLE_FEATURE_NAME: float(v)} for row, v in zip(table.feature_dicts, values)]
    return replace(table, matrix=matrix, feature_names=list(table.feature_names) + [ORACLE_FEATURE_NAME],
                   feature_dicts=dicts)


@dataclass(frozen=True)
class OracleSpec:
    """One frozen oracle level for one unit."""
    level_index: int
    multiple: float
    sigma: float
    base_seed: int

    def column(self, table: Any) -> np.ndarray:
        split = str(table.splits[0]) if table.splits else "empty"
        return leak_values(table.realized, self.sigma, base_seed=self.base_seed,
                           level_index=self.level_index, split=split)


def augment_table(table: Any, spec: OracleSpec) -> Any:
    """Append the diagnostic signal columns to a feature table."""
    return append_oracle_column(table, spec.column(table))


@contextlib.contextmanager
def oracle_context(spec: OracleSpec) -> Iterator[None]:
    """Route linear-path feature tables through the oracle column, then restore.

    Patches ``selection.build_feature_table`` only for the duration of the block.
    """
    frames = inspect.stack()[2:]  # skip this generator frame and contextlib's wrapper
    try:
        _check_stack(frames)
    finally:
        del frames
    from textpredopt.prediction import selection
    original = selection.build_feature_table

    def patched(*args: Any, **kwargs: Any) -> Any:
        table, vectorizer = original(*args, **kwargs)
        return augment_table(table, spec), vectorizer

    selection.build_feature_table = patched
    try:
        yield
    finally:
        selection.build_feature_table = original


def assert_guard_entry(extra_frames: Sequence[inspect.FrameInfo] | None = None) -> None:
    """Explicit guard for the HGB (matrix-level) path, called by the predictor-check driver."""
    frames = list(extra_frames) if extra_frames is not None else inspect.stack()[1:]
    _check_stack(frames)
