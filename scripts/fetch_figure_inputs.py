#!/usr/bin/env python3
"""Fetch and SHA-256-verify pinned upstream inputs listed in data/MANIFEST.sha256."""

from __future__ import annotations

import argparse
import http.client
import json
import re
import shutil
import subprocess
import time
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
FIGURE_INPUTS = {
    "data/raw/deep_train.fa",
    "data/raw/deep_test.fa",
    "data/raw/pcb_train.csv",
    "data/raw/pcb_test.csv",
}
PINNED_GITHUB_PATH_RE = re.compile(r"^/[^/]+/[^/]+/(?:[0-9a-f]{40}|[0-9]+\.[0-9]+\.[0-9]+)/")
PCB_TREE_API_URL = (
    "https://api.github.com/repos/ZhangHongqi215/PCBert-Kla/git/trees/"
    "f5d819bb065d11295acc2cdb6bbfd0729527dd2e?recursive=1"
)
WEBSERVER_RAR_REL = "data/raw/webserver_code.rar"
WEBSERVER_H5_REL = "data/raw/webserver_extracted/code/51bp_rusuan_test.h5"
WEBSERVER_H5_MEMBER = "51bp_rusuan_test.h5"


def parse_manifest(manifest: Path) -> dict[str, tuple[str, str]]:
    """Parse `<sha256>  <relpath>` entries paired with the preceding `# <url>` comment."""
    entries: dict[str, tuple[str, str]] = {}
    url = ""
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            candidate = line.removeprefix("# ").strip()
            url = candidate if candidate.startswith(("http://", "https://")) else ""
        elif line.startswith("#") or not line.strip():
            url = ""
        else:
            digest, name = line.split("  ", 1)
            entries[name] = (digest, url)
            url = ""
    return entries


def is_pinned_github_raw(url: str, *, require_commit_sha: bool = True) -> bool:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "raw.githubusercontent.com":
        return False
    if require_commit_sha:
        return bool(re.match(r"^/[^/]+/[^/]+/[0-9a-f]{40}/", parsed.path))
    return bool(PINNED_GITHUB_PATH_RE.match(parsed.path))


def select_sources(manifest: Path, group: str, *, include_weights: bool) -> dict[str, tuple[str, str]]:
    entries = parse_manifest(manifest)
    selected: dict[str, tuple[str, str]] = {}
    if group == "figure":
        for name in sorted(FIGURE_INPUTS):
            if name not in entries:
                raise ValueError(f"Manifest does not include required figure input: {name}")
            digest, url = entries[name]
            if not is_pinned_github_raw(url, require_commit_sha=True):
                raise ValueError(f"Expected a pinned 40-char GitHub commit URL for {name}: {url!r}")
            selected[name] = (digest, url)
    elif group == "github":
        for name, (digest, url) in entries.items():
            if not is_pinned_github_raw(url, require_commit_sha=False):
                continue
            if name.endswith(".h5") and not include_weights:
                continue
            selected[name] = (digest, url)
    elif group == "all":
        for name, (digest, url) in entries.items():
            if not url:
                continue
            if name.endswith((".h5", ".rar")) and not include_weights:
                continue
            selected[name] = (digest, url)
    else:
        raise ValueError(f"Unknown fetch group: {group}")
    return selected


def atomic_write(destination: Path, data: bytes) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def download_with_retries(
    url: str,
    *,
    timeout: int = 30,
    retries: int = 4,
    extra_headers: dict[str, str] | None = None,
) -> bytes:
    last_error: Exception | None = None
    headers = {"User-Agent": "deepkla-benchmark-audit/1.0"}
    if extra_headers:
        headers.update(extra_headers)
    request = Request(url, headers=headers)
    transient = (HTTPError, URLError, http.client.HTTPException, TimeoutError, OSError)
    for attempt in range(1, retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                chunks: list[bytes] = []
                while chunk := response.read(1 << 18):
                    chunks.append(chunk)
                return b"".join(chunks)
        except transient as exc:
            last_error = exc
            print(
                f"  retry {attempt}/{retries} for {url} ({type(exc).__name__}: {exc})",
                flush=True,
            )
            if attempt < retries:
                time.sleep(2.0 * attempt)

    if curl := shutil.which("curl"):
        cmd = [
            curl, "-fsSL", "--retry", "2", "--retry-delay", "2",
            "--max-time", str(max(timeout, 90)),
            "-H", f"User-Agent: {headers['User-Agent']}",
        ]
        for k, v in (extra_headers or {}).items():
            cmd.extend(["-H", f"{k}: {v}"])
        cmd.append(url)
        try:
            return subprocess.check_output(cmd)
        except subprocess.CalledProcessError as exc:
            last_error = exc

    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_error}") from last_error


def acquire(destination: Path, digest: str, url: str, *, timeout: int = 30, retries: int = 3) -> str:
    if destination.exists():
        actual = sha256(destination.read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(
                f"Checksum mismatch for existing input {destination}: expected {digest}, got {actual}"
            )
        return "verified-local"

    data = download_with_retries(url, timeout=timeout, retries=retries)
    actual = sha256(data).hexdigest()
    if actual != digest:
        raise ValueError(f"Checksum mismatch for {url}: expected {digest}, got {actual}")

    atomic_write(destination, data)
    return "downloaded"


def extract_verified_webserver_h5(rar_path: Path, rar_digest: str, out_path: Path, h5_digest: str) -> str:
    """Safely extract 51bp_rusuan_test.h5 to memory from the SHA-verified RAR archive."""
    if out_path.exists():
        actual = sha256(out_path.read_bytes()).hexdigest()
        if actual != h5_digest:
            raise ValueError(
                f"Checksum mismatch for existing {out_path}: expected {h5_digest}, got {actual}"
            )
        return "verified-local"

    if sha256(rar_path.read_bytes()).hexdigest() != rar_digest:
        raise ValueError(f"Refusing to extract unverified archive: {rar_path}")

    if bsdtar := shutil.which("bsdtar"):
        listing = subprocess.check_output([bsdtar, "-tf", str(rar_path)], text=True).splitlines()
        if WEBSERVER_H5_MEMBER not in listing:
            raise ValueError(f"Expected member {WEBSERVER_H5_MEMBER!r} not found in {rar_path}")
        payload = subprocess.check_output([bsdtar, "-xOf", str(rar_path), WEBSERVER_H5_MEMBER])
    elif unrar := shutil.which("unrar"):
        payload = subprocess.check_output([unrar, "p", "-inul", str(rar_path), WEBSERVER_H5_MEMBER])
    elif sevenz := (shutil.which("7z") or shutil.which("7zz")):
        payload = subprocess.check_output([sevenz, "x", "-so", str(rar_path), WEBSERVER_H5_MEMBER])
    else:
        raise RuntimeError(
            "No RAR extractor found (install bsdtar, unrar, or 7z) to extract "
            f"{WEBSERVER_H5_MEMBER} from {rar_path}."
        )

    actual = sha256(payload).hexdigest()
    if actual != h5_digest:
        raise ValueError(
            f"Checksum mismatch for extracted {WEBSERVER_H5_MEMBER}: expected {h5_digest}, got {actual}"
        )
    atomic_write(out_path, payload)
    return "extracted"


def verify_live_pcbert_tree(
    projection_path: Path,
    out_path: Path,
    *,
    timeout: int = 30,
    retries: int = 3,
) -> str:
    """Verify the pinned PCBert-Kla Git tree entries semantically against GitHub API."""
    expected = json.loads(projection_path.read_text(encoding="utf-8"))
    expected_tuples = [(e["type"], e["path"], e["sha"]) for e in expected["tree"]]
    raw = download_with_retries(
        PCB_TREE_API_URL,
        timeout=timeout,
        retries=retries,
        extra_headers={"Accept": "application/vnd.github+json"},
    )
    live = json.loads(raw.decode("utf-8"))
    if live.get("sha") != expected["sha"] or bool(live.get("truncated")) is not False:
        raise ValueError("Live GitHub tree metadata differs from pinned PCBert-Kla commit")
    live_tuples = [(e["type"], e["path"], e["sha"]) for e in live.get("tree", [])]
    if live_tuples != expected_tuples:
        raise ValueError("Live GitHub tree entries differ from pinned PCBert-Kla projection")
    canonical = json.dumps(expected, indent=2) + "\n"
    atomic_write(out_path, canonical.encode("utf-8"))
    return "verified-live-semantic"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data/MANIFEST.sha256",
        help="Path to the SHA-256 provenance manifest (default: data/MANIFEST.sha256).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root where manifest-relative files are written.",
    )
    parser.add_argument(
        "--group",
        choices=("figure", "github", "all"),
        default="figure",
        help=(
            "'figure' fetches the 4 core sequence files; 'github' fetches all pinned GitHub "
            "raw files; 'all' fetches all direct upstream inputs, extracts the verified server "
            "checkpoint when --include-weights is set, and checks the pinned PCBert-Kla Git tree."
        ),
    )
    parser.add_argument(
        "--include-weights",
        action="store_true",
        help="With --group github/all, also download HDF5 checkpoints and historical RAR archives.",
    )
    parser.add_argument(
        "--skip-tree-api",
        action="store_true",
        help="With --group all, skip the live GitHub Trees API check (use tracked projection).",
    )
    parser.add_argument("--timeout", type=int, default=30, help="Per-request HTTP timeout in seconds.")
    parser.add_argument("--retries", type=int, default=4, help="Retry attempts for transient HTTP errors.")
    args = parser.parse_args()

    entries = parse_manifest(args.manifest)
    sources = select_sources(args.manifest, args.group, include_weights=args.include_weights)
    for name, (digest, url) in sources.items():
        status = acquire(args.root / name, digest, url, timeout=args.timeout, retries=args.retries)
        print(f"Verified ({status}) {name}  {digest[:12]}", flush=True)

    if args.group == "all" and args.include_weights:
        rar_digest, _ = entries[WEBSERVER_RAR_REL]
        h5_digest, _ = entries[WEBSERVER_H5_REL]
        status = extract_verified_webserver_h5(
            args.root / WEBSERVER_RAR_REL,
            rar_digest,
            args.root / WEBSERVER_H5_REL,
            h5_digest,
        )
        print(f"Verified ({status}) {WEBSERVER_H5_REL}  {h5_digest[:12]}", flush=True)

    if args.group == "all" and not args.skip_tree_api:
        projection = args.manifest.parent / "pcbertkla_f5d819bb_tree_projection.json"
        if projection.is_file():
            out_tree = args.root / "data/raw/PCBert-Kla_tree.json"
            status = verify_live_pcbert_tree(
                projection, out_tree, timeout=args.timeout, retries=args.retries
            )
            print(f"Verified ({status}) data/raw/PCBert-Kla_tree.json  f5d819bb065d", flush=True)


if __name__ == "__main__":
    main()
