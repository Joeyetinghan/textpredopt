"""Verify the historical standalone prompt catalog and release data notices."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from scripts.render_prompts import (
    EXTRACTOR_CONFIG_DIR,
    _encoder_contract,
    _prompt_template,
    is_conventional_encoder,
    main,
    render,
)


def _configs() -> list[Path]:
    """Return every committed extractor config."""

    return sorted(EXTRACTOR_CONFIG_DIR.glob("*.yaml"))


def test_every_extractor_config_is_named_in_the_generated_file() -> None:
    """No config is silently absent, whether or not it renders a prompt."""

    rendered = render()
    missing = [path.name for path in _configs() if path.name not in rendered]
    assert not missing, (
        "The catalog must account for every extractor config: " + ", ".join(missing)
    )
    # An empty config directory would satisfy the loop above by accident.
    assert len(_configs()) >= 10


def test_every_prompt_bearing_config_contributes_its_prompt() -> None:
    """A config that renders a prompt has that exact prompt in the file."""

    rendered = render()
    checked = 0
    for path in _configs():
        template = _prompt_template(json.loads(path.read_text(encoding="utf-8")))
        if template is None:
            continue
        checked += 1
        assert template.strip() in rendered, f"{path.name} renders a prompt absent from the catalog"
    assert checked >= 5, "the prompt-bearing arms should not have vanished"


@pytest.mark.parametrize("path", _configs(), ids=lambda path: path.name)
def test_hosted_configs_render_a_prompt(path: Path) -> None:
    """Every config naming a hosted provider exposes the prompt it sends.

    An arm that calls a model without a renderable prompt is one the audit
    trail cannot show, and its cache identity cannot hash what it sent.
    """

    config = json.loads(path.read_text(encoding="utf-8"))
    if is_conventional_encoder(config):
        # Encoder arms have no generation prompt.  Their audit trail must
        # still expose the input, tokenization, pooling and aggregation
        # contract instead of inventing an LLM prompt.
        rendered = render()
        assert f"### `{path.name}`" in rendered
        contract = _encoder_contract(config)
        for marker in (
            "Input:",
            "Tokenization:",
            "Pooling:",
            "Document aggregation:",
            "Output:",
        ):
            assert marker in contract
        assert contract in rendered
        return
    if "provider" not in config:
        return
    if config.get("binding"):
        # A task runner assembles this prompt; the file lists the config and its runner.
        assert f"`{path.name}` uses `{config['binding']}`" in render()
        return
    assert _prompt_template(config) is not None, f"{path.name} calls a model with no visible prompt"


def test_check_matches_the_renderer_when_an_output_is_supplied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "catalog.md"
    monkeypatch.setattr(sys, "argv", ["render_prompts.py", "--out", str(target)])
    main()
    monkeypatch.setattr(sys, "argv", ["render_prompts.py", "--check", "--out", str(target)])
    main()
    target.write_text("stale", encoding="utf-8")
    with pytest.raises(SystemExit, match="stale"):
        main()
    assert target.read_text(encoding="utf-8") == "stale"


def test_data_licenses_cover_every_staged_corpus() -> None:
    """The source-rights guide names every upstream source a downloader fetches."""
    terms = Path("docs/DATA_LICENSES.md").read_text(encoding="utf-8")

    for source in ("Known Exploited Vulnerabilities", "EPSS", "NVD", "Time-MMD",
                   "Amazon Reviews", "StockNet"):
        assert source in terms, f"Data licenses guide does not mention {source}"
    # An unverifiable licence must be admitted, never invented.
    assert "unverified" in terms
    # And the policy itself has to be stated, not implied.
    assert "Third-party corpora are staged locally under their source terms." in terms
    assert "Full evaluation outputs, extraction caches," in terms
    assert len(list(Path("scripts").glob("download_*.py"))) == 4
