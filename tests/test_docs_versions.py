"""Regression checks for release archives, version selection and GitHub Pages bookmarks."""

import hashlib
import io
import json
import stat
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import pytest

from scripts import build_docs


def release(tag: str, data: bytes | None = None, *, draft: bool = False, prerelease: bool = False) -> dict:
    assets = []
    if data is not None:
        assets.append({"name": "docs.zip", "digest": "sha256:" + hashlib.sha256(data).hexdigest()})
    return {"tag_name": tag, "draft": draft, "prerelease": prerelease, "assets": assets}


def site_zip(tag: str, extra: str | ZipInfo | None = None) -> bytes:
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("release.json", json.dumps({"tag": tag}))
        archive.writestr("index.html", tag)
        archive.writestr("en/index.html", tag)
        if extra:
            archive.writestr(extra, "unexpected")
    return stream.getvalue()


def test_only_published_stable_releases_advance_a_series():
    releases = [
        release("v2.0.10"),
        release("v2.0.9"),
        release("v2.10.0"),
        release("v2.9.1"),
        release("v1.9.20"),
        release("v2.0.11", draft=True),
        release("v2.11.0", prerelease=True),
        release("v3.0.0-rc1"),
        release("v2.11.0.dev1"),
        release("v4.01.0"),
        release("unrelated"),
    ]
    selected = build_docs.select_releases(releases)
    assert [(version, item["tag_name"]) for version, item in selected.items()] == [
        ("2.10", "v2.10.0"),
        ("2.9", "v2.9.1"),
        ("2.0", "v2.0.10"),
        ("1.9", "v1.9.20"),
    ]


def test_release_zip_contains_only_its_own_site(tmp_path, monkeypatch):
    def build(output, version, tag):
        assert (version, tag) == ("2.1", "v2.1.3")
        (output / "en").mkdir(parents=True)
        (output / "index.html").write_text("zh")
        (output / "en/index.html").write_text("en")

    monkeypatch.setattr(build_docs, "build", build)
    path = tmp_path / "docs.zip"
    build_docs.package(path, "v2.1.3")
    output = tmp_path / "2.1"
    build_docs.unpack(path, output, "v2.1.3")
    assert (output / "en/index.html").read_text() == "en"
    assert {file.name for file in output.iterdir()} == {"en", "index.html", "release.json"}
    with pytest.raises(ValueError, match="v2.1.4"):
        build_docs.unpack(path, output, "v2.1.4")
    with pytest.raises(ValueError, match="stable"):
        build_docs.package(path, "v2.1.3-rc1")


def test_download_only_changed_archives_and_verify_cache_hits(tmp_path, monkeypatch):
    tag = "v2.1.0"
    data = site_zip(tag)
    calls = []

    def download(url, timeout):
        calls.append(url)
        return io.BytesIO(data)

    monkeypatch.setenv("GITHUB_REPOSITORY", "Style3D/style3d-sim")
    monkeypatch.setattr(build_docs, "urlopen", download)
    current = release(tag, data)
    path = build_docs.get_archive(current, tmp_path)
    assert build_docs.get_archive(current, tmp_path) == path
    assert calls == ["https://github.com/Style3D/style3d-sim/releases/download/v2.1.0/docs.zip"]
    path.write_bytes(b"corrupt")
    assert build_docs.get_archive(current, tmp_path).read_bytes() == data
    assert len(calls) == 2

    updated_data = site_zip("v2.1.1")
    updated = release("v2.1.1", updated_data)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_docs.get_archive(updated, tmp_path)
    assert path.read_bytes() == data
    data = updated_data
    assert build_docs.get_archive(updated, tmp_path).read_bytes() == data
    assert calls[-1].endswith("/v2.1.1/docs.zip")


@pytest.mark.parametrize("tag", ["v2.0.0", "v2.1.0"])
def test_every_release_requires_a_verifiable_archive_even_with_a_cached_copy(tmp_path, tag):
    data = site_zip(tag)
    (tmp_path / f"{tag[1:].rsplit('.', 1)[0]}.zip").write_bytes(data)
    with pytest.raises(ValueError, match="docs.zip"):
        build_docs.get_archive(release(tag), tmp_path)
    incomplete = release(tag, data)
    incomplete["assets"][0]["digest"] = None
    with pytest.raises(ValueError, match="SHA-256"):
        build_docs.get_archive(incomplete, tmp_path)


def test_assembly_only_builds_latest_and_reuses_previous_downloads(tmp_path, monkeypatch):
    built = []
    downloaded = []
    archives = {tag: site_zip(tag) for tag in ("v2.0.1", "v2.1.0")}

    def build(output, version):
        built.append(version)
        output.mkdir(parents=True)
        (output / "index.html").write_text(version)

    def download(url, timeout):
        tag = url.split("/")[-2]
        downloaded.append(tag)
        return io.BytesIO(archives[tag])

    monkeypatch.setattr(build_docs, "build", build)
    monkeypatch.setattr(build_docs, "urlopen", download)
    releases = [release("v2.0.0"), release("v2.2.0", draft=True)]
    releases.extend(release(tag, data) for tag, data in archives.items())
    for name in ("cold", "warm"):
        site = tmp_path / name
        build_docs.assemble(site, tmp_path / "cache", releases)
        assert (site / "2.0/index.html").read_text() == "v2.0.1"
        assert (site / "2.1/en/index.html").read_text() == "v2.1.0"
        assert 'href="2.1/"' in (site / "index.html").read_text()
    assert built == ["latest", "latest"]
    assert sorted(downloaded) == ["v2.0.1", "v2.1.0"]


@pytest.mark.parametrize("name", ["../outside", "/absolute", r"..\outside", "versions.json", "latest/index.html", "2.0/foo"])
def test_reject_unsafe_or_nested_archives(tmp_path, name):
    path = tmp_path / "docs.zip"
    path.write_bytes(site_zip("v2.1.0", name))
    with pytest.raises(ValueError, match="Invalid path"):
        build_docs.unpack(path, tmp_path / "site", "v2.1.0")
    assert not (tmp_path / "site").exists()


def test_reject_symlinks(tmp_path):
    link = ZipInfo("samples/link")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    path = tmp_path / "docs.zip"
    path.write_bytes(site_zip("v2.1.0", link))
    with pytest.raises(ValueError, match="Invalid path"):
        build_docs.unpack(path, tmp_path / "site", "v2.1.0")


def test_stable_and_legacy_links_preserve_language_and_page(tmp_path: Path):
    releases = build_docs.select_releases([release("v2.0.0"), release("v2.1.0"), release("v2.0.1")])
    nested = Path("en/guides/demos/index.html")
    for version in ("latest", *releases):
        page = tmp_path / version / nested
        page.parent.mkdir(parents=True)
        page.touch()
    (tmp_path / "2.1/samples").mkdir()
    (tmp_path / "2.1/samples/example.py").write_text("sample")
    build_docs.publish_links(tmp_path, releases)

    versions = json.loads((tmp_path / "versions.json").read_text(encoding="utf-8"))
    assert [entry["version"] for entry in versions] == ["latest", "2.1", "2.0"]
    assert [entry["version"] for entry in versions if "stable" in entry["aliases"]] == ["2.1"]
    for alias in (tmp_path, tmp_path / "stable"):
        page = alias / nested
        redirect = page.read_text(encoding="utf-8")
        href = redirect.split('href="')[1].split('"')[0]
        assert (page.parent / href / "index.html").resolve() == tmp_path / "2.1" / nested
        assert "location.search + location.hash" in redirect
        assert (alias / "samples/example.py").read_text() == "sample"


def test_no_published_releases_falls_back_to_latest(tmp_path):
    (tmp_path / "latest").mkdir()
    (tmp_path / "latest/index.html").touch()
    build_docs.publish_links(tmp_path, {})
    assert 'href="latest/"' in (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'href="../latest/"' in (tmp_path / "stable/index.html").read_text(encoding="utf-8")
