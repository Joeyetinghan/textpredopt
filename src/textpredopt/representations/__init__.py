"""Text extraction backends."""

from textpredopt.representations.base import build_extractor
from textpredopt.representations.regex_lexicon import RegexLexiconExtractor
from textpredopt.representations.shuffled_text import (
    ShuffledTextExtractor,
    shuffled_counterpart,
    split_permutation_seed,
)
from textpredopt.representations.prompt_pairing import (
    ORDINARY_CANDIDATE_BUDGET,
    PAIRING_MANIFEST_VERSION,
    PAIRING_MANIFEST_TYPE,
    candidate_manifest_digest,
    expand_extractor_config_pairing,
    load_prompt_pairing_manifest,
    manifest_task_config_path,
    manifest_candidates,
    paired_prompt_candidates,
)

__all__ = [
    "RegexLexiconExtractor",
    "ShuffledTextExtractor",
    "build_extractor",
    "ORDINARY_CANDIDATE_BUDGET",
    "PAIRING_MANIFEST_VERSION",
    "PAIRING_MANIFEST_TYPE",
    "candidate_manifest_digest",
    "expand_extractor_config_pairing",
    "load_prompt_pairing_manifest",
    "manifest_task_config_path",
    "manifest_candidates",
    "paired_prompt_candidates",
    "shuffled_counterpart",
    "split_permutation_seed",
]
