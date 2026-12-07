"""Thin fsspec wrappers so every path can be local or gs:// without changing code."""
from __future__ import annotations

import posixpath
from typing import BinaryIO

import fsspec


def join(root: str, *parts: str) -> str:
    return "/".join([root.rstrip("/"), *[p.strip("/") for p in parts if p]])


def _fs(url: str):
    return fsspec.core.url_to_fs(url)


def exists(url: str) -> bool:
    fs, path = _fs(url)
    return fs.exists(path)


def write_bytes(url: str, data: bytes) -> None:
    fs, path = _fs(url)
    parent = posixpath.dirname(path)
    if parent:
        fs.makedirs(parent, exist_ok=True)
    with fs.open(path, "wb") as f:
        f.write(data)


def read_bytes(url: str) -> bytes:
    fs, path = _fs(url)
    with fs.open(path, "rb") as f:
        return f.read()


def open_write(url: str) -> BinaryIO:
    fs, path = _fs(url)
    parent = posixpath.dirname(path)
    if parent:
        fs.makedirs(parent, exist_ok=True)
    return fs.open(path, "wb")


def get_local(url: str, local_path: str) -> str:
    """Copy a (possibly remote) file to a local path and return that path."""
    if not is_remote(url):
        return url
    fs, path = _fs(url)
    fs.get(path, local_path)
    return local_path


def put_dir(local_dir: str, url: str) -> None:
    """Upload a local directory tree to url (no-op copy for local targets)."""
    fs, path = _fs(url)
    fs.put(local_dir.rstrip("/") + "/", path, recursive=True)


def is_remote(url: str) -> bool:
    return "://" in url and not url.startswith("file://")


def rename(src: str, dst: str) -> None:
    fs, s_path = _fs(src)
    _, d_path = _fs(dst)
    fs.mv(s_path, d_path)
