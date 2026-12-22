"""Are the files a step wrote complete?

A command can exit successfully and leave a damaged file behind. The
commonest cause is a download cut short by the network: the transfer tool
reports success or is not checked, and the truncated file is only noticed
several steps later, if at all, by which time other steps have used it.

After a step finishes, this module looks at the files it wrote and tests
what can be tested without knowing anything about the analysis:

* a compressed file must decompress to its end (gzip, including the
  block-gzip used for BAM, VCF and tabix-indexed files; bzip2; xz);
* a BAM or other block-gzip file must end with the end-of-file block;
* a zip or tar archive must list and read back completely;
* a file downloaded from an address written in the command must be as
  large as the server says it is.

A file that fails is reported with the reason. The caller turns that into
a failed step, so the step can be retried and nothing downstream runs on
the damaged file.

``FLOWAGENT_INTEGRITY_CHECK=false`` turns the check off.
"""
from __future__ import annotations

import bz2
import fnmatch
import lzma
import os
import re
import tarfile
import zipfile
import zlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional

_CHUNK = 1 << 20
_BGZF_EOF = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")
_BGZF_SUFFIXES = (".bam", ".bgz", ".bcf")
_GZIP_SUFFIXES = (".gz", ".bgz", ".bam", ".bcf", ".tgz")
_CHECKABLE = _GZIP_SUFFIXES + (".bz2", ".xz", ".zip", ".tar")
MAX_FILES_WALKED = 50_000
_PATH_TOKEN = re.compile(r"[\w./*?\[\]{}$-]+")


def is_enabled() -> bool:
    return os.environ.get("FLOWAGENT_INTEGRITY_CHECK", "true").strip().lower() not in {"0", "false", "no", "off"}


def _gzip_problem(path: Path) -> Optional[str]:
    """Decompress every member of a gzip file; say why if it does not reach its end."""
    with open(path, "rb") as fh:
        d = zlib.decompressobj(wbits=31)
        data = b""
        started = False
        while True:
            if not data:
                data = fh.read(_CHUNK)
                if not data:
                    break
            try:
                d.decompress(data)
            except zlib.error as exc:
                return f"is not a valid gzip stream ({exc})"
            started = True
            if d.eof:                       # one member finished; another may follow
                data = d.unused_data
                d = zlib.decompressobj(wbits=31)
                started = False
            else:
                data = b""
        if started:
            return "is truncated: the compressed stream ends before its end marker"
    return None


def _stream_problem(path: Path, opener) -> Optional[str]:
    try:
        with opener(path, "rb") as fh:
            while fh.read(_CHUNK):
                pass
    except EOFError:
        return "is truncated: the compressed stream ends before its end marker"
    except (OSError, lzma.LZMAError, ValueError) as exc:
        return f"cannot be decompressed ({exc})"
    return None


def file_problem(path: Path) -> Optional[str]:
    """Return why *path* is damaged, or ``None`` if nothing wrong was found."""
    path = Path(path)
    name = path.name.lower()
    try:
        size = path.stat().st_size
        if size == 0:
            return None                     # empty outputs are reported elsewhere
        if name.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")):
            try:
                with tarfile.open(path) as tf:
                    for member in tf:
                        if member.isfile():
                            f = tf.extractfile(member)
                            while f is not None and f.read(_CHUNK):
                                pass
            except (tarfile.TarError, EOFError, OSError, zlib.error, lzma.LZMAError) as exc:
                return f"is a damaged or truncated archive ({type(exc).__name__}: {exc})"
            return None
        if name.endswith(".zip"):
            try:
                with zipfile.ZipFile(path) as zf:
                    bad = zf.testzip()
                    return f"is a damaged archive (member {bad} fails its checksum)" if bad else None
            except (zipfile.BadZipFile, OSError) as exc:
                return f"is a damaged or truncated archive ({exc})"
        if name.endswith(_GZIP_SUFFIXES):
            with open(path, "rb") as fh:
                if fh.read(2) != b"\x1f\x8b":
                    return None if name.endswith(".bcf") else "is not gzip-compressed although its name says so"
            problem = _gzip_problem(path)
            if problem:
                return problem
            if name.endswith(_BGZF_SUFFIXES) and size >= len(_BGZF_EOF):
                with open(path, "rb") as fh:
                    fh.seek(-len(_BGZF_EOF), os.SEEK_END)
                    if fh.read() != _BGZF_EOF:
                        return "is truncated: the end-of-file block is missing"
            return None
        if name.endswith(".bz2"):
            return _stream_problem(path, bz2.open)
        if name.endswith(".xz"):
            return _stream_problem(path, lzma.open)
    except OSError as exc:
        return f"cannot be read ({exc})"
    return None


def written_since(root: Path, since: float) -> List[Path]:
    """Checkable files under *root* modified at or after *since* (a timestamp)."""
    out: List[Path] = []
    walked = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in filenames:
            walked += 1
            if walked > MAX_FILES_WALKED:
                return out
            if fn.lower().endswith(_CHECKABLE):
                p = Path(dirpath) / fn
                try:
                    if p.stat().st_mtime >= since - 1.0:
                        out.append(p)
                except OSError:
                    continue
    return out


def damaged_files(paths: Iterable[Path]) -> Dict[str, str]:
    """Map each damaged file to the reason."""
    bad: Dict[str, str] = {}
    for p in paths:
        problem = file_problem(p)
        if problem:
            bad[str(p)] = problem
    return bad


def short_downloads(urls: Iterable[str], sizes: Dict[str, Optional[int]], root: Path, since: float) -> Dict[str, str]:
    """Files named after a downloaded address that are smaller than the server's copy.

    *sizes* maps each URL to the length the server reports (or ``None``).
    Only a file with the same name as the address, written by this step,
    and strictly smaller than the server's length is reported.
    """
    wanted = {}
    for u in urls:
        length = sizes.get(u)
        name = u.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
        if length and name:
            wanted[name] = length
    bad: Dict[str, str] = {}
    if not wanted:
        return bad
    walked = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in filenames:
            walked += 1
            if walked > MAX_FILES_WALKED:
                return bad
            if fn in wanted:
                p = Path(dirpath) / fn
                try:
                    st = p.stat()
                except OSError:
                    continue
                if st.st_mtime >= since - 1.0 and 0 < st.st_size < wanted[fn]:
                    bad[str(p)] = (f"is an incomplete download: {st.st_size} bytes on disk, "
                                   f"{wanted[fn]} bytes on the server")
    return bad


def command_uses(command: str, damaged: Iterable[str], root: Path) -> List[str]:
    """Which of the *damaged* files a command reads, judged from the paths it names.

    A file is counted when the command names it, names a pattern that
    matches it, or names a directory that contains it.
    """
    root = Path(root)
    tokens = {t.strip("'\"") for t in _PATH_TOKEN.findall(command or "")}
    tokens = {t[2:] if t.startswith("./") else t for t in tokens if "/" in t or "." in t}
    used = []
    for d in damaged:
        try:
            rel = str(Path(d).resolve().relative_to(root.resolve()))
        except ValueError:
            rel = str(d)
        candidates = {rel, str(d), Path(d).name}
        hit = False
        for t in tokens:
            if "$" in t or "{" in t:
                continue
            if t in candidates or any(fnmatch.fnmatch(c, t) for c in candidates if any(ch in t for ch in "*?[")):
                hit = True
            elif "/" in t and (rel.startswith(t.rstrip("/") + "/")):
                hit = True
            if hit:
                break
        if hit:
            used.append(d)
    return used
