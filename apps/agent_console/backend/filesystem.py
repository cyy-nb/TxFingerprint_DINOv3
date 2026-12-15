from __future__ import annotations

import stat
from pathlib import Path


def checked_tree(path: Path, parent: Path) -> list[Path]:
    parent = parent.resolve()
    if path.is_symlink() or path.resolve().parent != parent:
        raise ValueError(f"cleanup path is not a direct child of {parent}: {path}")
    entries = [path, *path.rglob("*")] if path.exists() else []
    for entry in entries:
        attributes = getattr(entry.lstat(), "st_file_attributes", 0)
        if entry.is_symlink() or attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
            raise ValueError(f"cleanup will not follow a link or reparse point: {entry}")
        if not entry.resolve().is_relative_to(parent):
            raise ValueError(f"cleanup path escapes {parent}: {entry}")
    return entries
