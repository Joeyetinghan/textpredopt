"""Synthetic per-unit rows shared by the paper tests."""
from __future__ import annotations

import per_unit as pu

METHODS = ["TF-IDF", "Granite-Emb", "EmbeddingGemma", "Gemma-E2B-Pred", "Gemma-E2B-Dec", "Gemma-E4B-Pred",
           "Gemma-E4B-Dec", "Gemma-31B-Pred", "Gemma-31B-Dec", "GPT-6-Luna-Pred", "GPT-6-Luna-Dec"]


def synthetic_rows(skip: tuple[str, ...] = ()) -> list[dict]:
    """Rows for Assortment (10 quarters) with a known effect: every method lowers regret by 0.1 + 0.01 k."""
    rows = []
    for pred in ("linear", "boosted"):
        for unit in pu.UNITS["assortment"]:
            base = 1.0 + 0.05 * (unit % 3)
            rows.append(dict(task="assortment", predictor=pred, method="No-text", unit=unit,
                             loss=0.06, regret=base, mae=0.12, pinball3=0.05))
            for k, m in enumerate(METHODS):
                if m in skip:
                    continue
                eff = 0.1 + 0.01 * k + 0.002 * (unit % 4)
                loss = 0.06 - 0.001 * k
                rows.append(dict(task="assortment", predictor=pred, method=m, unit=unit,
                                 loss=loss, regret=base - eff, mae=2 * loss,
                                 pinball3=0.05 - 0.0005 * k))
    return rows
