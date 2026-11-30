"""Distribution guards use synthetic archives; no corpus or network access."""

import importlib.util
import io
import tarfile
import zipfile
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "release_archives", Path(__file__).parents[1] / "scripts/check_release_archives.py"
)
release_archives = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release_archives)


def wheel_names() -> list[str]:
    return sorted(release_archives.REQUIRED_MODULES) + [
        "fixture.dist-info/LICENSE"
    ]


@pytest.mark.parametrize("bad", ["../secret", "/absolute", "a\\b", "artifacts/runs/raw.json", "archive/data.json", ".env"])
def test_rejects_unsafe_or_private_members(bad: str) -> None:
    with pytest.raises(ValueError):
        release_archives.check_names(wheel_names() + [bad], wheel=True)


def test_missing_license_and_module_are_rejected() -> None:
    for missing in ("fixture.dist-info/LICENSE", "textpredopt/pipeline/evaluate.py"):
        with pytest.raises(ValueError):
            release_archives.check_names([n for n in wheel_names() if n != missing], wheel=True)
    with pytest.raises(ValueError, match="duplicate"):
        release_archives.check_names(wheel_names() + [wheel_names()[0]], wheel=True)


def test_archives_are_inspected_without_extraction(tmp_path: Path) -> None:
    wheel = tmp_path / "fixture.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in wheel_names():
            archive.writestr(name, b"synthetic fixture")
    source = tmp_path / "fixture.tar.gz"
    with tarfile.open(source, "w:gz") as archive:
        for name in ("LICENSE", "pyproject.toml", "scripts/check_release_archives.py"):
            member = tarfile.TarInfo(f"fixture/{name}")
            member.size = len(b"synthetic fixture")
            archive.addfile(member, io.BytesIO(b"synthetic fixture"))
    result = release_archives.check_directory(tmp_path)
    assert result["status"] == "PASS" and len(result["archives"]) == 2
    assert set(tmp_path.iterdir()) == {wheel, source}
    with tarfile.open(source, "w:gz") as archive:
        link = tarfile.TarInfo("fixture/link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/outside"
        archive.addfile(link)
    with pytest.raises(ValueError, match="link or special"):
        release_archives.check_directory(tmp_path)
