import fcntl
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

ModelT = TypeVar("ModelT", bound=BaseModel)


def read_jsonl(path: Path, model: type[ModelT], kind: str) -> list[ModelT]:
    """
    Return every complete line of an append-only JSON Lines file as a model.

    A cut-off last line (a crash mid-write) is left out; a broken earlier line is
    an error, since only the last line can be cut off by a crash.

    Args:
        path (Path):
            The file; a missing file holds nothing.
        model (type[ModelT]):
            The pydantic model of one line.
        kind (str):
            What one line is, for the error message, e.g. "result".

    Returns:
        list[ModelT]: The lines, in file order.
    """
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")[:-1]
    items = []
    for line_number, line in enumerate(lines, start=1):
        try:
            items.append(model.model_validate_json(line))
        except ValidationError as exc:
            raise ValueError(f"{path}: invalid {kind} on line {line_number}") from exc
    return items


def append_jsonl(path: Path, items: list[BaseModel]) -> None:
    """
    Append models as JSON lines, safely for other runs writing the same file.

    Under an exclusive flock on the file, a cut-off last line left by a crash is
    removed first, then the new lines are written and flushed. The file and its
    folder are created when missing. Only the last byte is read unless a repair
    is needed, so appending stays cheap however large the file grows.

    Args:
        path (Path):
            The file to append to.
        items (list[BaseModel]):
            The models to write, one per line.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        size = file.seek(0, 2)
        if size:
            file.seek(size - 1)
            if file.read(1) != b"\n":
                file.seek(0)
                content = file.read()
                file.truncate(content.rfind(b"\n") + 1)
        text = "".join(item.model_dump_json() + "\n" for item in items)
        file.write(text.encode("utf-8"))
        file.flush()
