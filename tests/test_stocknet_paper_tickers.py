"""Paper-view staging keeps tickers in structured rows and pseudonymizes tweet text."""

from __future__ import annotations

import json

from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.representations.stocknet_paper_view import pseudonymize_origin


def _row(split: str, ticker: str, doc_id: str, text: str) -> Instance:
    return Instance(
        instance_id=f"raw-{split}-{ticker}",
        split=split,
        text_docs=[TextDocument(doc_id=doc_id, doc_type="tweet", text=text)],
        structured_covariates={"skus": [{"sku_id": ticker, "price": 1.0}]},
        semantic_targets_optional=None,
        uncertainty_targets={"sku_targets": [{"sku_id": ticker, "value": 0.01}]},
        optimization_metadata={
            "target_date": "2014-01-16",
            "assets": [ticker],
            "covariance_assets": [ticker],
            "previous_weights": {ticker: 0.0},
        },
    )


def test_paper_view_keeps_ticker_ids_and_pseudonymizes_text() -> None:
    splits = {
        "train": [_row("train", "AAPL", "t1", "$AAPL rallies today"),
                  _row("train", "AAPL", "t2", "Buy $AAPL now")],
        "test_id": [_row("test_id", "AAPL", "t3", "$AAPL outlook")],
    }
    out = pseudonymize_origin(
        splits, origin_id="origin-01", secret=b"synthetic-test-key", salt_id="test-salt",
        ticker_lexicon={"AAPL": ["Apple"]},
    )
    row = out["test_id"][0]
    assert [sku["sku_id"] for sku in row.structured_covariates["skus"]] == ["AAPL"]
    assert [t["sku_id"] for t in row.uncertainty_targets["sku_targets"]] == ["AAPL"]
    assert row.optimization_metadata["assets"] == ["AAPL"]
    assert row.optimization_metadata["covariance_assets"] == ["AAPL"]
    assert row.optimization_metadata["previous_weights"] == {"AAPL": 0.0}
    text = json.dumps([doc.to_dict() for doc in row.text_docs])
    assert "AAPL" not in text
    assert row.text_docs[0].doc_id.startswith("document-")
