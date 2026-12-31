"""Build a tagged docs.zip or assemble Pages from latest and published release archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RELEASE = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


def select_releases(releases: list[dict]) -> dict[str, dict]:
    """Keep the highest published patch per minor, newest series first regardless of publication time."""
    versions = {}
    for release in releases:
        match = RELEASE.fullmatch(release["tag_name"])
        if match and not release["draft"] and not release["prerelease"]:
            versions[tuple(map(int, match.groups()))] = release
    selected = {}
    for major, minor, patch in sorted(versions, reverse=True):
        selected.setdefault(f"{major}.{minor}", versions[major, minor, patch])
    return selected


def build(output: Path, version: str, tag: str | None = None) -> None:
    import yaml

    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    config["site_url"] = config["site_url"].rstrip("/") + f"/{version}/"
    config["extra"]["version"] = {"provider": "mike", "alias": True, "default": "stable"}
    config["extra"]["release_tag"] = tag
    config["theme"]["custom_dir"] = str(ROOT / "scripts" / "docs_theme")
    config["extra_css"].append("stylesheets/versions.css")
    if tag:
        # Pin the install commands to the release tag without modifying the checkout.
        docs = output.parent / "docs"
        shutil.copytree(ROOT / "docs", docs)
        config["docs_dir"] = str(docs)
        repository = "https://github.com/Style3D/style3d-sim.git"
        for page in (docs / "getting-started").glob("installation*.md"):
            text = page.read_text(encoding="utf-8").replace(f"git clone {repository}", f"git clone --branch {tag} {repository}")
            page.write_text(text, encoding="utf-8")

    print(f"Building {tag or version}", flush=True)
    subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict", "-f", "-", "--site-dir", str(output)],
        input=yaml.safe_dump(config).encode(),
        cwd=ROOT,
        check=True,
    )


def package(destination: Path, tag: str) -> None:
    if not RELEASE.fullmatch(tag):
        raise ValueError(f"Expected a stable vX.Y.Z release tag, got {tag!r}")
    with TemporaryDirectory() as temp:
        site = Path(temp) / "site"
        build(site, tag[1:].rsplit(".", 1)[0], tag)
        (site / "release.json").write_text(json.dumps({"tag": tag}), encoding="utf-8")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.make_archive(str(destination.with_suffix("")), "zip", site)


def get_archive(release: dict, cache: Path) -> Path:
    tag = release["tag_name"]
    asset = next((item for item in release["assets"] if item["name"] == "docs.zip"), None)
    if not asset or not re.fullmatch(r"sha256:[0-9a-f]{64}", asset.get("digest") or ""):
        raise ValueError(f"{tag} is missing docs.zip or its SHA-256 digest")
    digest = asset["digest"].split(":")[1]
    path = cache / f"{tag[1:].rsplit('.', 1)[0]}.zip"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path

    repo = os.environ.get("GITHUB_REPOSITORY", "Style3D/style3d-sim")
    print(f"Downloading {tag}/docs.zip", flush=True)
    with urlopen(f"https://github.com/{repo}/releases/download/{tag}/docs.zip", timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {tag}/docs.zip")
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def unpack(path: Path, output: Path, tag: str) -> None:
    with ZipFile(path) as archive:
        # A release owns exactly one version directory. Reject links, unsafe paths and nested Pages sites.
        for entry in archive.infolist():
            name = entry.filename
            parts = PurePosixPath(name).parts
            if (
                not parts
                or name.startswith("/")
                or ".." in parts
                or "\\" in name
                or ":" in name
                or stat.S_ISLNK(entry.external_attr >> 16)
                or parts[0] in {"latest", "stable", "versions.json"}
                or re.fullmatch(r"\d+\.\d+", parts[0])
            ):
                raise ValueError(f"Invalid path in {tag}/docs.zip: {name}")
        required = {"release.json", "index.html", "en/index.html"}
        if not required.issubset(archive.namelist()) or json.loads(archive.read("release.json"))["tag"] != tag:
            raise ValueError(f"Expected a single bilingual site for {tag} in {path}")
        archive.extractall(output)


def redirect(path: Path, target: Path) -> None:
    url = quote(Path(os.path.relpath(target.parent, path.parent)).as_posix()) + "/"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<!doctype html><meta charset="utf-8">\n'
        f"<script>location.replace({json.dumps(url)} + location.search + location.hash)</script>\n"
        f'<meta http-equiv="refresh" content="0; url={url}">\n'
        f'<a href="{url}">Style3D Sim</a>\n',
        encoding="utf-8",
    )


def publish_links(output: Path, releases: dict[str, dict]) -> None:
    stable = next(iter(releases), "latest")
    # Material reads a mike-compatible manifest from the parent of each version's site URL.
    versions = [
        {"version": name, "title": name, "aliases": ["stable"] if name == stable else []} for name in ("latest", *releases)
    ]
    (output / "versions.json").write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")

    # Preserve old bookmarks, including their language, query string and section anchor.
    for page in (output / stable).rglob("index.html"):
        relative = page.relative_to(output / stable)
        redirect(output / relative, page)
        redirect(output / "stable" / relative, page)
    for page in (output / "latest").rglob("index.html"):
        relative = page.relative_to(output / "latest")
        if not (output / stable / relative).exists():
            redirect(output / relative, page)
    for name in ("samples", "images"):
        if (output / stable / name).is_dir():
            shutil.copytree(output / stable / name, output / name, dirs_exist_ok=True)
            shutil.copytree(output / stable / name, output / "stable" / name, dirs_exist_ok=True)
    for name in ("404.html", "sitemap.xml", "sitemap.xml.gz"):
        if (output / stable / name).is_file():
            shutil.copyfile(output / stable / name, output / name)


def assemble(output: Path, cache: Path, releases: list[dict]) -> None:
    selected = select_releases(releases)
    build(output / "latest", "latest")
    for version, release in selected.items():
        archive = get_archive(release, cache)
        unpack(archive, output / version, release["tag_name"])
    publish_links(output, selected)


def main() -> None:
    from mkdocs.utils import clean_directory

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--release", metavar="TAG", help="Package this checkout as build/docs.zip for a tagged release.")
    mode.add_argument("--releases", type=Path, help="Assemble Pages with a JSON list of GitHub releases.")
    args = parser.parse_args()
    if args.release:
        package(ROOT / "build" / "docs.zip", args.release)
        return

    releases = json.loads(args.releases.read_text(encoding="utf-8")) if args.releases else []
    output = ROOT / "site"
    if output.resolve() != output:
        raise ValueError(f"Expected a local build directory at {output}")
    clean_directory(str(output))
    assemble(output, ROOT / "build" / "docs-cache", releases)


if __name__ == "__main__":
    main()
