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


def remove_dir(url: str) -> None:
    """Delete a directory tree if it exists (no error if it does not)."""
    fs, path = _fs(url)
    if fs.exists(path):
        fs.rm(path, recursive=True)


def is_remote(url: str) -> bool:
    return "://" in url and not url.startswith("file://")


def rename(src: str, dst: str) -> None:
    fs, s_path = _fs(src)
    _, d_path = _fs(dst)
    fs.mv(s_path, d_path)


def get_dir(url: str, local_dir: str) -> str:
    """Download a remote directory tree to local_dir (copies a local one)."""
    import os
    import shutil
    if not is_remote(url):
        shutil.copytree(url, local_dir, dirs_exist_ok=True)
        return local_dir
    fs, path = _fs(url)
    os.makedirs(local_dir, exist_ok=True)
    fs.get(path.rstrip("/") + "/", local_dir.rstrip("/") + "/", recursive=True)
    return local_dir


def copy_dir_to(local_dir: str, url: str) -> None:
    """Upload (or copy, for a local DATA_ROOT) a local directory to url."""
    import shutil
    if is_remote(url):
        put_dir(local_dir, url)
    else:
        shutil.copytree(local_dir, url, dirs_exist_ok=True)


def read_parquet_dir(url: str, columns: list[str] | None = None):
    """Read every *.parquet file under a (local or gs://) directory into one pandas frame."""
    import pandas as pd
    import pyarrow.parquet as pq
    fs, path = _fs(url)
    files = sorted(f for f in fs.glob(path.rstrip("/") + "/**/*.parquet") if not posixpath.basename(f).startswith((".", "_")))
    if not files:
        raise FileNotFoundError(f"no parquet files under {url}")
    frames = []
    for f in files:
        with fs.open(f, "rb") as fh:
            frames.append(pq.read_table(fh, columns=columns).to_pandas())
    return pd.concat(frames, ignore_index=True)
