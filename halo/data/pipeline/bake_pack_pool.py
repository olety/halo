"""Forked pack server and worker pool for ``prepare_dataset.py`` (``HALO_PACK_POOL``).
Forked at the top of the bake beside the main thread alone with ``gc.freeze()`` and inherited memfds, so tokenized rows
stay in memory and reach workers without writing intermediate Arrow files; falls back to ``coordinated_pack``."""

import concurrent.futures
import contextlib
import gc
import glob
import json
import logging
import mmap
import multiprocessing
import os
import pickle
import signal
import threading
import time
import traceback
import weakref
from collections.abc import Callable, Iterator

import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetInfo, Features, concatenate_datasets
from datasets.utils.py_utils import asdict

from halo.data.pipeline.coordinated_map import (
    _PACK_BATCH_ROWS,
    _TRL_PACKERS,
    _pack_batches,
    coordinated_pack,
    ensure_cache_dir,
    pack_documents,
    restore_documents_format,
)
from halo.data.pipeline.map_cache_key import packed_cache_file_name, stamp_cache_key
from halo.data.pipeline.vector_pack_sink import (
    DirectPackedSplit,
    is_vector_pack_sink_enabled,
    pack_documents_to_staged_dir,
    pack_documents_to_vector_sink,
    start_vector_pack_sink_compile,
)
from halo.env import PACK_POOL, env_flag
from halo.runtime.ranks import get_global_rank

logger = logging.getLogger(__name__)
_BUFFER_ALIGNMENT, _SHARED_PAGE_MOST_FILL_SECONDS, _FILL_PROBE_PAGES, _FILL_PROBE_ROUNDS = 64, 3.5e-6, 64, 3
_pool: "_BakePackPool | None" = None
_vector_sink_active: bool = False


def _is_list(dtype: pa.DataType) -> bool:
    return pa.types.is_list(dtype) or pa.types.is_large_list(dtype)


def _array_buffers(array: pa.Array) -> list[tuple[pa.Buffer | None, int]] | None:
    if array.null_count:
        return None
    if _is_list(array.type):
        vals = _array_buffers(array.values)
        w = 8 if pa.types.is_large_list(array.type) else 4
        return None if vals is None else [(array.buffers()[1], (array.offset + len(array) + 1) * w), *vals]
    if pa.types.is_integer(array.type) or pa.types.is_floating(array.type):
        return [(array.buffers()[1], (array.offset + len(array)) * array.type.bit_width // 8)]
    return None


def _array_layout(array: pa.Array, places: Iterator[tuple[int, int, int]]) -> tuple:
    place = next(places)
    vals = _array_layout(array.values, places) if _is_list(array.type) else None
    return array.type, len(array), array.offset, place, vals


def _array_from_layout(views: list[pa.Buffer], layout: tuple) -> pa.Array:
    dtype, length, offset, (file, start, size), vals = layout
    children = None if vals is None else [_array_from_layout(views, vals)]
    return pa.Array.from_buffers(dtype, length, [None, views[file].slice(start, size)], 0, offset, children)


def _table_from_layout(files: list[tuple[int, int]], schema: pa.Schema, layout: list[list[tuple]]) -> pa.Table:
    views = [pa.py_buffer(mmap.mmap(fd, size, access=mmap.ACCESS_READ) if size else b"") for fd, size in files]
    cols = [
        pa.chunked_array([_array_from_layout(views, c) for c in chunks], f.type)
        for f, chunks in zip(schema, layout, strict=True)
    ]
    return pa.Table.from_arrays(cols, schema=schema)


def _write_all(fd: int, data: memoryview, offset: int) -> None:
    while data:
        n = os.pwrite(fd, data, offset)
        data, offset = data[n:], offset + n


class _RowsMemoryFile:
    """Inherited memfds: fd 0 holds direct encoder allocations; fds 1..W hold pwrites from parent."""

    def __init__(self, writers: int):
        self.fds = [os.memfd_create("halo-bake-rows") for _ in range(1 + max(writers, 1))]
        self.sizes = [0] * len(self.fds)
        self._mappings: list[tuple[int, int, int, weakref.ref]] = []

    @property
    def files(self) -> list[tuple[int, int]]:
        return list(zip(self.fds, self.sizes, strict=True))

    def empty(self, count: int, dtype: type) -> np.ndarray:
        gran = mmap.ALLOCATIONGRANULARITY
        size = -(-max(count * np.dtype(dtype).itemsize, 1) // gran) * gran
        offset = self.sizes[0]
        os.ftruncate(self.fds[0], offset + size)
        self.sizes[0] = offset + size
        mapping = mmap.mmap(self.fds[0], size, offset=offset)
        array = np.frombuffer(mapping, dtype, count)
        self._mappings.append((array.ctypes.data, offset, size, weakref.ref(mapping)))
        return array

    def layout(self, table: pa.Table) -> list[list[tuple]] | None:
        buffers = []
        for col in table.columns:
            for chunk in col.chunks:
                if (cb := _array_buffers(chunk)) is None:
                    return None
                buffers += cb
        places = [None if (off := self._offset_of(buf, sz)) is None else (0, off) for buf, sz in buffers]
        outside = [i for i, p in enumerate(places) if p is None]
        for i, place in zip(outside, self._write_in([buffers[i] for i in outside]), strict=True):
            places[i] = place
        placed = iter([(*p, sz) for p, (_, sz) in zip(places, buffers, strict=True)])
        return [[_array_layout(chunk, placed) for chunk in col.chunks] for col in table.columns]

    def _write_in(self, buffers: list[tuple[pa.Buffer, int]]) -> list[tuple[int, int]]:
        places: list[tuple[int, int]] = [(0, 0)] * len(buffers)
        for i in sorted(range(len(buffers)), key=lambda idx: -buffers[idx][1]):
            f = min(range(1, len(self.fds)), key=self.sizes.__getitem__)
            places[i] = (f, self.sizes[f])
            self.sizes[f] += -(-buffers[i][1] // _BUFFER_ALIGNMENT) * _BUFFER_ALIGNMENT

        def write_file(f: int) -> None:
            os.ftruncate(self.fds[f], self.sizes[f])
            for (buf, sz), (into, off) in zip(buffers, places, strict=True):
                if into == f and sz:
                    _write_all(self.fds[f], memoryview(buf).cast("B")[:sz], off)

        self._on_threads(write_file, sorted({f for f, _ in places}))
        return places

    def release(self) -> None:
        written = [f for f in range(1, len(self.fds)) if self.sizes[f]]
        self._on_threads(lambda f: os.ftruncate(self.fds[f], 0), written)
        for f in written:
            self.sizes[f] = 0

    @staticmethod
    def _on_threads(work: Callable[[int], None], files: list[int]) -> None:
        if files:
            with concurrent.futures.ThreadPoolExecutor(len(files)) as pool:
                list(pool.map(work, files))

    def close(self) -> None:
        for fd in self.fds:
            os.close(fd)

    def _offset_of(self, buffer: pa.Buffer | None, size: int) -> int | None:
        if not size:
            return 0
        addr = buffer.address
        for start, offset, length, mapping in self._mappings:
            if start <= addr and addr + size <= start + length and mapping() is not None:
                return offset + addr - start
        return None


def _shared_page_fill_seconds() -> float:
    size, least = _FILL_PROBE_PAGES * mmap.PAGESIZE, float("inf")
    for _ in range(_FILL_PROBE_ROUNDS):
        t0, fd = time.perf_counter(), os.memfd_create("halo-fill-probe")
        try:
            os.ftruncate(fd, size)
            with mmap.mmap(fd, size) as m:
                np.frombuffer(m, np.uint8)[:: mmap.PAGESIZE] = 1
        finally:
            os.close(fd)
        least = min(least, time.perf_counter() - t0)
    return least / _FILL_PROBE_PAGES


def _encoder_fills_memory_file() -> bool:
    try:
        return _shared_page_fill_seconds() <= _SHARED_PAGE_MOST_FILL_SECONDS
    except OSError:
        return False


def _memory_file(writers: int) -> _RowsMemoryFile | None:
    if not hasattr(os, "memfd_create"):
        return None
    try:
        return _RowsMemoryFile(writers)
    except OSError:
        return None


class _BakePackPool:
    def __init__(self, workers: int):
        ctx = multiprocessing.get_context("fork")
        self.workers, self.rows, self._stopped = workers, _memory_file(workers), False
        self.encoder_fills = self.rows is not None and _encoder_fills_memory_file()
        self._connection, server_end = ctx.Pipe()
        gc_on = gc.isenabled()
        args = (server_end, self._connection, workers, gc_on)
        self._server = ctx.Process(target=_serve, args=args, name="bake-pack-server", daemon=True)
        if gc_on:
            gc.disable()
        try:
            self._server.start()
        finally:
            if gc_on:
                gc.enable()
        server_end.close()

    def pack(self, documents: Dataset, seq_length: int, strategy: str, stem: str) -> list[tuple[str, int]] | None:
        if (
            self.rows is None
            or documents._indices is not None
            or (layout := self.rows.layout(documents.data.table)) is None
        ):
            return None
        payload = pickle.dumps((self.rows.files, documents.data.table.schema, layout, len(documents)))
        starts = list(range(0, len(documents), _PACK_BATCH_ROWS))
        groups = min(len(starts), self.workers)
        bounds = [len(starts) * i // groups for i in range(groups + 1)]
        folder = ensure_cache_dir()
        tasks = [
            (starts[bounds[i] : bounds[i + 1]], os.path.join(folder, f"{stem}-{i:05d}-of-{groups:05d}.arrow"))
            for i in range(groups)
        ]
        try:
            with contextlib.suppress(OSError):
                self._connection.send(("pack", payload, seq_length, strategy, tasks))
            try:
                kind, answer = self._connection.recv()
            except EOFError:
                raise RuntimeError("the pack server stopped without an answer") from None
            if kind != "packed":
                raise RuntimeError(f"the pack server failed:\n{answer}")
            return answer
        except BaseException:
            for _, path in tasks:
                for leftover in [path, *glob.glob(f"{glob.escape(path)}.*.partial")]:
                    with contextlib.suppress(OSError):
                        os.unlink(leftover)
            raise
        finally:
            self.rows.release()

    def stop(self) -> None:
        if not self._stopped:
            self._stopped = True
            with contextlib.suppress(OSError, ValueError):
                self._connection.send(("stop",))

    def close(self) -> None:
        self.stop()
        self._connection.close()
        self._server.join(timeout=10)
        if self._server.is_alive():
            self._server.kill()
            self._server.join()
        if self._server.exitcode != 0:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self._server.pid, signal.SIGKILL)
        if self.rows is not None:
            self.rows.close()


def _serve(connection, bake_end, workers: int, gc_enabled: bool) -> None:
    bake_end.close()
    os.setpgid(0, 0)
    gc.freeze()
    if gc_enabled:
        gc.enable()
    executor = None
    try:
        if threading.active_count() != 1:
            raise RuntimeError(f"{threading.active_count()} threads in the pack server before it forks its workers")
        multiprocessing.current_process().daemon = False
        fork_ctx = multiprocessing.get_context("fork")
        executor = concurrent.futures.ProcessPoolExecutor(workers, mp_context=fork_ctx, initializer=connection.close)
        executor.submit(os.getpid).result()
        while True:
            try:
                msg = connection.recv()
            except EOFError:
                return
            if msg[0] == "stop":
                return
            _, payload, seq_length, strategy, tasks = msg
            try:
                work = [(payload, seq_length, strategy, s, p) for s, p in tasks]
                answer = ("packed", list(executor.map(_pack_group, work)))
            except Exception:
                answer = ("failed", traceback.format_exc())
            connection.send(answer)
    except BaseException:
        with contextlib.suppress(OSError):
            connection.send(("failed", traceback.format_exc()))
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        connection.close()


def _pack_group(task: tuple) -> tuple[str, int]:
    payload, seq_length, strategy, starts, path = task
    files, schema, layout, total_rows = pickle.loads(payload)
    stop = min(starts[-1] + _PACK_BATCH_ROWS, total_rows)
    rows = _table_from_layout(files, schema, layout).slice(starts[0], stop - starts[0])
    table = _pack_batches(pa.table({"batch_start": [s - starts[0] for s in starts]}), rows, seq_length, strategy)
    info = asdict(DatasetInfo(features=Features.from_arrow_schema(table.schema)))
    table = table.replace_schema_metadata({"huggingface": json.dumps({"info": {"features": info["features"]}})})
    partial = f"{path}.{os.getpid()}.partial"
    with pa.OSFile(partial, "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    os.replace(partial, path)
    return path, table.num_rows


@contextlib.contextmanager
def bake_pack_pool(workers: int) -> Iterator[None]:
    """Start the forked pack pool for the bake when ``workers > 1``, single-threaded, and ``HALO_PACK_POOL`` is on."""
    global _pool, _vector_sink_active
    if workers < 2 or not env_flag(PACK_POOL, default=True) or _pool is not None or _vector_sink_active:
        yield
        return
    if is_vector_pack_sink_enabled():
        start_vector_pack_sink_compile()
        _vector_sink_active = True
        try:
            yield
        finally:
            _vector_sink_active = False
        return
    if threading.active_count() != 1:
        yield
        return
    try:
        _pool = _BakePackPool(workers)
    except OSError as error:
        logger.warning(f"The pack runs in datasets' map: its pool did not start ({error}).")
        yield
        return
    try:
        yield
    finally:
        _close_pool()


def pack_pool_holds_rows() -> bool:
    """Whether the active pack pool or vector sink can hold tokenized rows in memory."""
    return _vector_sink_active or (_pool is not None and _pool.rows is not None)


def find_pack_pool_allocator() -> Callable[[int, type], np.ndarray] | None:
    """Allocator backed by the pack pool's memfd when direct shared-page writes are fast on this host."""
    return _pool.rows.empty if _pool is not None and _pool.rows is not None and _pool.encoder_fills else None


def _close_pool() -> None:
    global _pool
    pool, _pool = _pool, None
    if pool is not None:
        pool.close()


def _pack_split_vector_sink(
    dataset: Dataset, seq_length: int, strategy: str, split: str, num_proc: int
) -> Dataset | None:
    documents = pack_documents(dataset)
    cache_name = packed_cache_file_name(documents, strategy, seq_length, split)
    label = f"[packing the {split} split] Main (rank {get_global_rank()})"
    logger.info(f"{label}...")
    written: list[tuple[str, int]] | None = None
    try:
        written = pack_documents_to_vector_sink(
            documents,
            seq_length,
            strategy,
            ensure_cache_dir(),
            cache_name.removesuffix(".arrow") + "-vsink",
            num_proc,
            _PACK_BATCH_ROWS,
        )
        if written is None:
            return None
        parts = [Dataset.from_file(path) for path, _ in written]
        if [len(p) for p in parts] != [rows for _, rows in written]:
            raise RuntimeError("a vector-sink shard holds another row count than its worker wrote")
        packed = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
    except Exception as error:
        for path, _ in written or ():
            with contextlib.suppress(OSError):
                os.unlink(path)
        logger.warning(f"The vector pack sink failed; the {split} split packs on the fallback path: {error}")
        return None
    logger.info(f"{label} completed")
    stamp_cache_key(packed, cache_name)
    return restore_documents_format(packed, documents)


def pack_split_direct(
    dataset: Dataset,
    seq_length: int,
    strategy: str,
    split: str,
    num_proc: int,
    target_dir: str,
) -> DirectPackedSplit | None:
    """Packs ``dataset`` directly into ``target_dir`` via the vector sink when eligible, else returns ``None``."""
    if not (is_vector_pack_sink_enabled() and len(dataset) and strategy in ("bfd", "bfd_split")):
        return None
    documents = pack_documents(dataset)
    label = f"[packing the {split} split] Main (rank {get_global_rank()})"
    try:
        direct = pack_documents_to_staged_dir(
            documents,
            seq_length,
            strategy,
            target_dir,
            split,
            num_proc,
            _PACK_BATCH_ROWS,
            on_start=lambda: logger.info(f"{label}..."),
        )
    except Exception as error:
        logger.warning(f"The direct vector pack sink failed; the {split} split packs on the fallback path: {error}")
        return None
    if direct is None:
        return None
    logger.info(f"{label} completed")
    return direct


def pack_split(
    dataset: Dataset, seq_length: int, strategy: str, split: str, num_proc: int, last_pack: bool = False
) -> Dataset:
    """Pack ``dataset`` on the bake's pack pool when eligible, else fall back to ``coordinated_pack``."""
    if (
        is_vector_pack_sink_enabled()
        and len(dataset)
        and strategy in ("bfd", "bfd_split")
        and (packed := _pack_split_vector_sink(dataset, seq_length, strategy, split, num_proc)) is not None
    ):
        return packed
    pool = _pool
    if pool is None or not len(dataset) or strategy not in _TRL_PACKERS:
        return coordinated_pack(dataset, seq_length, strategy, split, num_proc)
    documents = pack_documents(dataset)
    mode = "wrapped_documents" if strategy == "wrapped" else strategy
    cache_name = packed_cache_file_name(documents, mode, seq_length, split)
    label = f"[packing the {split} split] Main (rank {get_global_rank()})"
    logger.info(f"{label}...")
    written: list[tuple[str, int]] | None = None
    try:
        written = pool.pack(documents, seq_length, strategy, cache_name.removesuffix(".arrow") + "-pool")
        if written is None:
            return coordinated_pack(dataset, seq_length, strategy, split, num_proc)
        if last_pack:
            pool.stop()
        parts = [Dataset.from_file(path) for path, _ in written]
        if [len(p) for p in parts] != [rows for _, rows in written]:
            raise RuntimeError("a group file holds another row count than its worker wrote")
        packed = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
    except Exception as error:
        _close_pool()
        for path, _ in written or ():
            with contextlib.suppress(OSError):
                os.unlink(path)
        logger.warning(f"The pack pool failed; the {split} split packs in datasets' map: {error}")
        return coordinated_pack(dataset, seq_length, strategy, split, num_proc)
    logger.info(f"{label} completed")
    stamp_cache_key(packed, cache_name)
    return restore_documents_format(packed, documents)
