"""build_feature_table on a label-free view (empty uncertainty_targets) gives the same feature matrix as on the labeled view."""

import copy

import numpy as np

from textpredopt.harness.schemas import Instance
from textpredopt.prediction.features import build_feature_table


def _instance(i, with_labels):
    skus = [{"sku_id": f"s{j}", "category": "a" if j % 2 else "b", "base_demand": 10.0 + j + i, "price": 3.0 * j} for j in range(4)]
    targets = {"sku_targets": [{"sku_id": f"s{j}", "realized_demand": 7.0 + j * i,
                                "oracle_quantiles": {"q10": 1.0, "q50": 2.0 + j, "q90": 9.0}} for j in range(4)]}
    return Instance.from_dict({
        "instance_id": f"i{i}", "split": "val", "text_docs": [{"doc_id": f"d{i}", "text": "note", "doc_type": "note", "metadata": {}}],
        "structured_covariates": {"context": {"horizon": 3, "region": "x", "split_semantic": "val"}, "skus": skus},
        "semantic_targets_optional": None,
        "uncertainty_targets": copy.deepcopy(targets) if with_labels else {},
        "optimization_metadata": {}})


def test_label_free_matrix_is_bit_identical() -> None:
    labeled = [_instance(i, True) for i in range(5)]
    free = [_instance(i, False) for i in range(5)]
    tl, vl = build_feature_table(labeled, None)
    tf, vf = build_feature_table(free, None, vectorizer=vl)
    assert tl.feature_names == tf.feature_names
    assert tl.row_keys == tf.row_keys
    assert tl.feature_dicts == tf.feature_dicts
    assert np.array_equal(tl.matrix, tf.matrix)
    assert np.isnan(tf.realized).all() and np.isnan(tf.oracle_quantiles).all()
    assert not np.isnan(tl.realized).any()


def test_labeled_path_still_requires_targets() -> None:
    broken = _instance(0, True)
    broken.uncertainty_targets = {"other": 1}
    try:
        build_feature_table([broken], None)
    except KeyError:
        return
    raise AssertionError("a labeled view without sku_targets must still raise")
