"""Out-of-core batch training for headerless word-frequency CSVs.

The CSV has six columns per row, without a header::

    n_a,n_b,n_c,n_d,n_e,target

``n_x`` are integer counts in ``[0, 100]`` and ``target`` is one of the five
vocabulary words.  Rows sharing the same count vector are the same bag and
must only be forwarded once, even when their targets differ.

Two hard constraints shape the implementation:

* the whole table is never loaded into memory; the upload is streamed to a
  temporary file, validated line by line, and aggregated in a temporary
  on-disk SQLite database;
* at most ``max_bags_in_memory`` distinct bag records are retained in the
  Python process at any time.  The final gradient pass fetches the sorted
  aggregate rows in chunks of exactly that size.

Every row still contributes to the full-batch mean gradient: the aggregate
row stores the number of rows and the per-target row counts, so the gradient
contribution of a bag with several different targets is computed in one
matrix operation.  That is mathematically identical to accumulating the
per-row gradients (up to floating-point summation order).
"""

from __future__ import annotations

import sqlite3
import tempfile
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .model import (
    D,
    LR,
    V,
    VOCAB,
    Params,
    _gradients_from_aggregates,
    sgd_train_step_from_grads,
)


class BatchError(Exception):
    """A CSV batch that must be rejected as a whole."""

    def __init__(self, message: str, line: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.line = line

    def describe(self) -> str:
        if self.line is None:
            return self.message
        return f"第 {self.line} 行：{self.message}"


@dataclass
class BatchResult:
    params: Params
    sample_count: int
    bag_count: int
    forward_count: int
    peak_bags: int
    max_bags_in_memory: int
    loss: float
    elapsed_ms: float
    chunk_count: int
    rows_per_chunk: int = field(default=0)


def _parse_counts(fields: list[str], line: int) -> tuple[tuple[int, ...], int]:
    if len(fields) != 6:
        raise BatchError(
            f"需要 6 列（a,b,c,d,e,target），实际 {len(fields)} 列", line
        )
    counts: list[int] = []
    for name, raw in zip(VOCAB[:5], fields[:5]):
        text = raw.strip()
        if text == "":
            raise BatchError(f"{name} 列缺少整数词频", line)
        try:
            value = int(text, 10)
        except ValueError:
            raise BatchError(f"{name} 列不是整数：{text!r}", line) from None
        if value < 0 or value > 100:
            raise BatchError(f"{name} 列词频 {value} 超出范围 0～100", line)
        counts.append(value)

    target_text = fields[5].strip().lower()
    if target_text not in VOCAB:
        raise BatchError(f"目标词 {target_text!r} 不是 a～e 之一", line)
    return tuple(counts), VOCAB.index(target_text)


def _iter_csv(path: Path) -> Iterable[tuple[int, tuple[int, ...], int]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for line_no, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                # Blank lines are tolerated; they are not samples.
                continue
            fields = line.split(",")
            counts, target = _parse_counts(fields, line_no)
            yield line_no, counts, target


_CREATE_BAGS = """
CREATE TABLE bags (
    a INTEGER NOT NULL,
    b INTEGER NOT NULL,
    c INTEGER NOT NULL,
    d INTEGER NOT NULL,
    e INTEGER NOT NULL,
    rows INTEGER NOT NULL,
    t0 INTEGER NOT NULL,
    t1 INTEGER NOT NULL,
    t2 INTEGER NOT NULL,
    t3 INTEGER NOT NULL,
    t4 INTEGER NOT NULL,
    PRIMARY KEY (a, b, c, d, e)
) WITHOUT ROWID
"""

_UPSERT_BAG = """
INSERT INTO bags (a, b, c, d, e, rows, t0, t1, t2, t3, t4)
VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?)
ON CONFLICT (a, b, c, d, e) DO UPDATE SET
    rows = bags.rows + 1,
    t0 = bags.t0 + excluded.t0,
    t1 = bags.t1 + excluded.t1,
    t2 = bags.t2 + excluded.t2,
    t3 = bags.t3 + excluded.t3,
    t4 = bags.t4 + excluded.t4
"""


def _one_hot(target: int) -> tuple[int, int, int, int, int]:
    return tuple(1 if i == target else 0 for i in range(V))  # type: ignore[return-value]


def _count_distinct_bags(db_path: Path) -> int:
    """Count the on-disk aggregate rows with the connection's tiny cache."""
    conn = sqlite3.connect(str(db_path))
    try:
        # Same tiny page cache as during aggregation: counting must not pull
        # the whole bag table into the process memory.
        conn.execute("PRAGMA cache_size=-16")
        return int(conn.execute("SELECT COUNT(*) FROM bags").fetchone()[0])
    finally:
        conn.close()


def _aggregate_to_sqlite(
    csv_path: Path, db_path: Path, max_bags_in_memory: int
) -> tuple[sqlite3.Connection, int]:
    """Validate and aggregate the CSV on disk.

    The distinct-bag aggregation lives on disk.  The Python-side write buffer
    is capped at ``max(1, min(500, max_bags_in_memory))`` bag tuples and is
    cleared after each flush, so the in-process working set never exceeds the
    configured cap.  Only one row's bag is inspected at a time.
    """
    flush_at = max(1, min(500, max_bags_in_memory))
    conn = sqlite3.connect(str(db_path))
    # This database is disposable and lives in the request's temp dir.  A
    # tiny page cache keeps SQLite from retaining the bag table in process
    # memory; distinct bags live on disk.
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute(f"PRAGMA cache_size=-{flush_at + 8}")
    conn.execute(_CREATE_BAGS)
    pending: list[tuple[int, ...]] = []
    total_rows = 0
    try:
        for _line_no, counts, target in _iter_csv(csv_path):
            pending.append((*counts, *_one_hot(target)))
            total_rows += 1
            if len(pending) >= flush_at:
                conn.executemany(_UPSERT_BAG, pending)
                pending.clear()
        if pending:
            conn.executemany(_UPSERT_BAG, pending)
        conn.commit()
    except BatchError:
        conn.close()
        raise
    except Exception:
        conn.close()
        raise
    if total_rows == 0:
        conn.close()
        raise BatchError("CSV 中没有有效数据行")
    return conn, total_rows


def _target_counts(rows: list[tuple[object, ...]]) -> np.ndarray:
    return np.asarray([r[6:11] for r in rows], dtype=np.float64)


def run_csv_batch(
    params: Params,
    csv_path: str | Path,
    max_bags_in_memory: int,
    lr: float = LR,
    tmp_root: str | Path | None = None,
) -> BatchResult:
    """Run one full-batch SGD step over ``csv_path``.

    Raises :class:`BatchError` for any invalid input.  The caller is
    responsible for committing the returned parameters only after making sure
    the model was not changed while this function ran.

    The row cap applies to the full-batch mean gradient: the aggregate rows
    fetched per chunk are at most ``max_bags_in_memory``, and the chunk
    gradients are accumulated exactly as if every row had been visited.
    """
    if max_bags_in_memory < 1:
        raise ValueError("max_bags_in_memory 必须 ≥ 1")
    started = time.perf_counter()
    csv_path = Path(csv_path)
    tmp_dir = Path(tempfile.mkdtemp(prefix="bag-batch-", dir=tmp_root))
    db_path = tmp_dir / "bags.sqlite3"
    conn: sqlite3.Connection | None = None
    try:
        conn, sample_count = _aggregate_to_sqlite(
            csv_path, db_path, max_bags_in_memory
        )
        bag_count = _count_distinct_bags(db_path)
        peak_bags = 0
        d_embed = np.zeros((V, D), dtype=np.float64)
        d_head = np.zeros((D, V), dtype=np.float64)
        d_bias = np.zeros((V, D), dtype=np.float64)
        loss = 0.0
        forward_count = 0
        chunk_count = 0
        rows_per_chunk = 0

        cursor = conn.execute(
            "SELECT a, b, c, d, e, rows, t0, t1, t2, t3, t4 "
            "FROM bags ORDER BY a, b, c, d, e"
        )
        while True:
            rows = cursor.fetchmany(max_bags_in_memory)
            if not rows:
                break
            chunk_count += 1
            rows_per_chunk = max(rows_per_chunk, len(rows))
            peak_bags = max(peak_bags, len(rows))
            # Each row of `rows` is one distinct bag; the matrix forward is
            # evaluated once per bag.
            x = np.asarray([r[0:5] for r in rows], dtype=np.float64)
            row_counts = np.asarray([r[5] for r in rows], dtype=np.float64)
            counts = _target_counts(rows)
            grads, chunk_loss = _gradients_from_aggregates(
                params, x, row_counts, counts, sample_count
            )
            d_embed += grads["embed"]
            d_head += grads["head"]
            d_bias += grads["bias"]
            loss += chunk_loss
            forward_count += len(rows)

        result = sgd_train_step_from_grads(
            params, {"embed": d_embed, "head": d_head, "bias": d_bias}, lr
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return BatchResult(
            params=result,
            sample_count=sample_count,
            bag_count=bag_count,
            forward_count=forward_count,
            peak_bags=peak_bags,
            max_bags_in_memory=max_bags_in_memory,
            loss=loss,
            elapsed_ms=elapsed_ms,
            chunk_count=chunk_count,
            rows_per_chunk=rows_per_chunk,
        )
    finally:
        if conn is not None:
            conn.close()
        # The SQLite file and any other scratch data live only for this call.
        try:
            db_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
