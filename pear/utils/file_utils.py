import os
from pathlib import Path
from uuid import uuid4


def write_text_atomically(path: str | Path, text: str) -> None:
    """Writes ``text`` to ``path`` through a temporary file beside it: a reader sees the old file or the new one."""
    temporary_path = Path(path).with_name(f".{uuid4().hex}.tmp")
    temporary_file = temporary_path.open("x", encoding="utf-8")
    try:
        with temporary_file:
            temporary_file.write(text)

        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def append_line(path: str | Path, line: str) -> None:
    """Appends ``line`` and a newline to ``path``."""
    with open(path, "a", encoding="utf-8") as file:
        file.write(line + "\n")
