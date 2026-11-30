"""Placeholder provider for future real-text datasets."""

from __future__ import annotations

from textpredopt.benchmark.schemas import Instance, TextDocument
from textpredopt.compat import dataclass
from textpredopt.data.base_provider import BaseProvider


@dataclass(slots=True)
class RealTextProviderStub(BaseProvider):
    dataset_id: str = "real_text_stub_v1"
    example_count: int = 1

    def build(self, split: str, seed: int) -> list[Instance]:
        self.validate_split(split)
        return [
            Instance(
                instance_id=f"{self.dataset_id}-{split}-0",
                split=split,
                text_docs=[
                    TextDocument(
                        doc_id=f"{self.dataset_id}-{split}-doc-0",
                        text="RealTextProviderStub is a contract placeholder for future real-text datasets.",
                        doc_type="stub_note",
                        metadata={"seed": seed, "provider": self.dataset_id},
                    )
                ],
                structured_covariates={
                    "context": {"region": "unknown", "season_week": 0},
                    "skus": [
                        {
                            "sku_id": "stub_sku_0",
                            "category": "cat_1",
                            "base_demand": 1.0,
                            "price": 1.0,
                            "unit_cost": 0.5,
                            "margin": 0.5,
                            "promo_flag": 0.0,
                            "lagged_sales_mean": 1.0,
                            "lagged_sales_std": 0.1,
                            "store_index": 1.0,
                        }
                    ],
                },
                semantic_targets_optional=None,
                uncertainty_targets={
                    "sku_targets": [
                        {
                            "sku_id": "stub_sku_0",
                            "realized_demand": 1.0,
                            "oracle_quantiles": {"q10": 0.8, "q50": 1.0, "q90": 1.2},
                        }
                    ]
                },
                optimization_metadata={
                    "capacity": 1.0,
                    "sku_params": [
                        {
                            "sku_id": "stub_sku_0",
                            "sell_price": 1.0,
                            "unit_cost": 0.5,
                            "salvage_value": 0.1,
                        }
                    ],
                },
            )
        ][: self.example_count]
