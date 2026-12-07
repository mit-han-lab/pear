import os
from pathlib import Path


def write_text_atomically(path: str | Path, text: str) -> None:
    """Writes ``text`` to ``path`` through a temporary file beside it: a reader sees the old file or the new one."""
    temporary_path = f"{path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as temporary_file:
        temporary_file.write(text)

    os.replace(temporary_path, path)


def write_text_durably(path: str | Path, text: str) -> None:
    """Writes ``text`` to ``path`` as write_text_atomically does, and durably: the temporary file synced before its
    rename, the directory after it, so that after a crash a reader sees the old file or the new one."""
    temporary_path = f"{path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as temporary_file:
        temporary_file.write(text)
        temporary_file.flush()
        os.fsync(temporary_file.fileno())

    os.replace(temporary_path, path)
    sync_directory(Path(path).parent)


def sync_directory(path: str | Path) -> None:
    """Makes the entries of directory ``path`` (a rename, a new or removed file) durable."""
    directory_fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def append_line(path: str | Path, line: str) -> None:
    """Appends ``line`` and a newline to ``path``."""
    with open(path, "a", encoding="utf-8") as file:
        file.write(line + "\n")
