"""Generate the Inventory Planning (DemandShift) input files for a range of seeds.

Inventory Planning is synthetic: every instance is rendered deterministically from
``(seed, split, index)`` by ``src/textpredopt/adapters/synthetic_latent.py``, so there is nothing to
download. The paper uses seeds 7 to 38 (32 test periods, called seeds here) with 512
training, 128 validation and 128 events in each of three test splits.

Files are written to ``<output-dir>/seed-NN/<split>.jsonl``, the layout the
``materialized_instances`` provider reads. The default output directory is
``${TEXTPREDOPT_DATA}/demandshift_inventory_v2_fresh_generator32_v1/materialized``.
``--print-hashes`` prints one SHA-256 per file so a run can be compared with
``tasks/demandshift_inventory_v2/inputs.sha256.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from textpredopt.harness.config import data_root  # noqa: E402
from textpredopt.harness.io import write_jsonl  # noqa: E402
from textpredopt.harness.providers import build_provider  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "configs" / "dataset" / "demandshift_inventory_v2.yaml"
DEFAULT_SUBDIR = "demandshift_inventory_v2_fresh_generator32_v1/materialized"
SPLITS = ("train", "val", "test_id", "test_ood_style", "test_ood_regime")


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of one file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def materialize_seed(config: dict, seed: int, output_dir: Path) -> dict[str, str]:
    """Write the five split files of one seed and return their SHA-256 digests."""

    provider = build_provider(dict(config))
    seed_dir = output_dir / f"seed-{seed:02d}"
    digests: dict[str, str] = {}
    for split in SPLITS:
        target = write_jsonl(provider.build(split, seed=seed), seed_dir / f"{split}.jsonl")
        digests[f"seed-{seed:02d}/{split}.jsonl"] = sha256_file(target)
    return digests


def main(argv: Sequence[str] | None = None) -> int:
    """Generate the requested seeds."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: ${TEXTPREDOPT_DATA}/" + DEFAULT_SUBDIR,
    )
    parser.add_argument("--seed-start", type=int, default=7)
    parser.add_argument("--seed-count", type=int, default=32, help="Seeds 7 to 38 by default.")
    parser.add_argument("--print-hashes", action="store_true")
    args = parser.parse_args(argv)

    output_dir = args.output_dir or data_root() / DEFAULT_SUBDIR
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    all_digests: dict[str, str] = {}
    for seed in range(args.seed_start, args.seed_start + args.seed_count):
        all_digests.update(materialize_seed(config, seed, output_dir))
        print(f"seed {seed}: wrote {output_dir / f'seed-{seed:02d}'}")
    if args.print_hashes:
        print(json.dumps(all_digests, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
