"""TRL's pack for prepare_dataset.py's bake on the workers of a pack server (``HALO_PACK_POOL``) forked at the top of
the bake beside the main thread alone, its workers forked by the server as it starts (``HALO_PACK_POOL_EARLY_WORKERS``)
or at the first pack; beside another thread, the whole pool forks at the bake's first pack (``HALO_PACK_POOL_LATE_FORK``).
The tokenized rows stay in memory, unwritten, and reach the workers through memory files the server and its workers
inherit (``HALO_PACK_POOL_HELD_ROWS``): encoded straight into one where a fresh page of one fills fast on the host
(``HALO_PACK_POOL_MEMORY_FILE``), else written into them at the pack. Each worker packs contiguous groups of 1,000-row batches with
coordinated_pack's own batch function and writes each group to one Arrow stream file with pyarrow's writer; the split
maps the files in order. Without the pool, or on any error in it, the split packs with coordinated_pack."""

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
import resource
import signal
import threading
import time
import traceback
import weakref
from collections.abc import Callable, Iterator

import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetInfo, Features, concatenate_datasets
from datasets.table import ConcatenationTable, MemoryMappedTable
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
from halo.env import (
    PACK_POOL,
    PACK_POOL_EARLY_WORKERS,
    PACK_POOL_GC_FREEZE,
    PACK_POOL_HELD_ROWS,
    PACK_POOL_LATE_FORK,
    PACK_POOL_MEMORY_FILE,
    PACK_POOL_STOP_EARLY,
    env_flag,
    fast_path_on,
    parse_flag,
)
from halo.runtime.ranks import get_global_rank

logger = logging.getLogger(__name__)

# Groups of contiguous batches each worker packs: one, as every group is a file that the split and the artifact's
# read-back open and join, and four files a worker cost more to open than the uneven finish of one group saves.
_GROUPS_PER_WORKER = 1
# A pickled split this large holds its rows, not its cache files' paths: it packs with coordinated_pack.
_LARGEST_REQUEST_BYTES = 64 << 20
# The replays that leave a cache file's rows as they are, but for the columns kept: a worker reads the file and keeps
# the same columns.
_COLUMN_REPLAYS = frozenset({"replace_schema_metadata", "drop", "remove_column", "select"})
# Arrow's buffer alignment, kept by a buffer copied into a memory file.
_BUFFER_ALIGNMENT = 64
# Where HALO_PACK_POOL_MEMORY_FILE is unset, the encoder writes the rows straight into the pool's memory file only where
# a fresh page of one fills in at most this many seconds: the least of a few timed fills of a few pages each. A page
# fills in 2-3 us on a plain Linux host; under a sandboxed kernel that handles each fault on a shared page itself, in
# 4.8 us and more, and the encode's writes into the file then cost more than writing the rows into it at the pack.
_SHARED_PAGE_MOST_FILL_SECONDS = 3.5e-6
_FILL_PROBE_PAGES = 64
_FILL_PROBE_ROUNDS = 3


def _cache_file_rows(documents: Dataset) -> list[tuple[str, int]] | None:
    """Each file that holds ``documents``, in row order, with its row count, where the split is those files read whole
    and cut at most to some of their columns; None for an indices mapping, rows held in memory, or a file sliced or
    cast."""
    if documents._indices is not None:
        return None
    table = documents.data
    rows = table.blocks if isinstance(table, ConcatenationTable) else [[table]]
    files = []
    for row in rows:
        if len(row) != 1 or not isinstance(row[0], MemoryMappedTable):
            return None
        if any(name not in _COLUMN_REPLAYS for name, _, _ in row[0].replays):
            return None
        files.append((row[0].path, row[0].num_rows))
    return files if files and sum(count for _, count in files) == len(documents) else None


def _rows_between(files: list[tuple[str, int]], columns: list[str], first: int, stop: int) -> pa.Table:
    """Rows ``first`` to ``stop`` of the split ``files`` hold, in ``columns``: only the files the range touches, each
    memory-mapped as datasets maps a cache file, so no row is copied."""
    parts, offset = [], 0
    for path, count in files:
        if offset < stop and offset + count > first:
            table = pa.ipc.open_stream(pa.memory_map(path)).read_all().select(columns)
            start = max(first - offset, 0)
            parts.append(table.slice(start, min(stop, offset + count) - offset - start))
        offset += count
    return pa.concat_tables(parts)


def _is_list(data_type: pa.DataType) -> bool:
    return pa.types.is_list(data_type) or pa.types.is_large_list(data_type)


def _array_buffers(array: pa.Array) -> list[tuple[pa.Buffer | None, int]] | None:
    """The bytes ``array`` reads of its one data or offsets buffer, then its values' for a list; None where it holds a
    null or anything but fixed-width numbers or lists of them."""
    if array.null_count:
        return None
    if _is_list(array.type):
        values = _array_buffers(array.values)
        width = 8 if pa.types.is_large_list(array.type) else 4
        return None if values is None else [(array.buffers()[1], (array.offset + len(array) + 1) * width), *values]
    if pa.types.is_integer(array.type) or pa.types.is_floating(array.type):
        return [(array.buffers()[1], (array.offset + len(array)) * array.type.bit_width // 8)]
    return None


def _array_layout(array: pa.Array, places: Iterator[tuple[int, int, int]]) -> tuple:
    """``array``'s type, length and offset, its buffer's place (memory file, offset, bytes), and its values' layout for
    a list, the places taken in :func:`_array_buffers`' order."""
    place = next(places)
    values = _array_layout(array.values, places) if _is_list(array.type) else None
    return array.type, len(array), array.offset, place, values


def _array_from_layout(views: list[pa.Buffer], layout: tuple) -> pa.Array:
    data_type, length, offset, (file, start, size), values = layout
    children = None if values is None else [_array_from_layout(views, values)]
    return pa.Array.from_buffers(data_type, length, [None, views[file].slice(start, size)], 0, offset, children)


def _table_from_layout(files: list[tuple[int, int]], schema: pa.Schema, layout: list[list[tuple]]) -> pa.Table:
    """In a worker: the table :meth:`_RowsMemoryFile.layout` laid out, its buffers mapped from the memory ``files``
    (descriptor and bytes each), not copied."""
    views = [pa.py_buffer(mmap.mmap(fd, size, access=mmap.ACCESS_READ) if size else b"") for fd, size in files]
    columns = [
        pa.chunked_array([_array_from_layout(views, chunk) for chunk in chunks], field.type)
        for field, chunks in zip(schema, layout, strict=True)
    ]
    return pa.Table.from_arrays(columns, schema=schema)


class _RowsMemoryFile:
    """Memory files made before the pack server forks, so the server and its workers hold their descriptors. An array
    allocated in the first is read by the workers in place, never written to a file or copied; a buffer held elsewhere
    is written, for one pack request, into one of the ``writers`` others, each written by a thread of its own (writes
    into one file take turns), then released."""

    def __init__(self, writers: int):
        self.fds = [os.memfd_create("halo-bake-rows") for _ in range(1 + max(writers, 1))]
        self.sizes = [0] * len(self.fds)
        # Per allocation: its address, its offset in the file, its bytes and its mapping (dead once no array uses it).
        self._mappings: list[tuple[int, int, int, weakref.ref]] = []

    @property
    def files(self) -> list[tuple[int, int]]:
        """Each file's descriptor and bytes, as :func:`_table_from_layout` maps them."""
        return list(zip(self.fds, self.sizes, strict=True))

    def empty(self, count: int, dtype: type) -> np.ndarray:
        """``np.empty(count, dtype)``, on pages of the first file of its own."""
        size = -(-max(count * np.dtype(dtype).itemsize, 1) // mmap.ALLOCATIONGRANULARITY) * mmap.ALLOCATIONGRANULARITY
        offset = self.sizes[0]
        os.ftruncate(self.fds[0], offset + size)
        self.sizes[0] = offset + size
        mapping = mmap.mmap(self.fds[0], size, offset=offset)
        array = np.frombuffer(mapping, dtype, count)
        self._mappings.append((array.ctypes.data, offset, size, weakref.ref(mapping)))
        return array

    def layout(self, table: pa.Table) -> list[list[tuple]] | None:
        """Each column's chunks as :func:`_table_from_layout` reads them back from the files, a buffer held elsewhere
        written in (:meth:`release` frees it); None where a column holds a null or anything but fixed-width numbers or
        lists of them."""
        buffers = []
        for column in table.columns:
            for chunk in column.chunks:
                if (chunk_buffers := _array_buffers(chunk)) is None:
                    return None
                buffers += chunk_buffers
        places = [
            None if (offset := self._offset_of(buffer, size)) is None else (0, offset) for buffer, size in buffers
        ]
        outside = [index for index, place in enumerate(places) if place is None]
        for index, place in zip(outside, self._write_in([buffers[index] for index in outside]), strict=True):
            places[index] = place
        placed = iter([(*place, size) for place, (_, size) in zip(places, buffers, strict=True)])
        return [[_array_layout(chunk, placed) for chunk in column.chunks] for column in table.columns]

    def _write_in(self, buffers: list[tuple[pa.Buffer, int]]) -> list[tuple[int, int]]:
        """Where each buffer's bytes now lie: appended, aligned, to the writing file that holds the fewest bytes (the
        largest buffers first), each file's then written by a thread of its own. Written, not mapped: a sandboxed
        kernel that handles the faults on shared pages itself fills a mapped page of a file dearly, a written one at
        the cost of the copy."""
        places: list[tuple[int, int]] = [(0, 0)] * len(buffers)
        for index in sorted(range(len(buffers)), key=lambda index: -buffers[index][1]):
            file = min(range(1, len(self.fds)), key=self.sizes.__getitem__)
            places[index] = (file, self.sizes[file])
            self.sizes[file] += -(-buffers[index][1] // _BUFFER_ALIGNMENT) * _BUFFER_ALIGNMENT

        def write_file(file: int) -> None:
            os.ftruncate(self.fds[file], self.sizes[file])
            for (buffer, size), (into, offset) in zip(buffers, places, strict=True):
                if into == file and size:
                    _write_all(self.fds[file], memoryview(buffer).cast("B")[:size], offset)

        self._on_threads(write_file, sorted({file for file, _ in places}))
        return places

    def release(self) -> None:
        """Frees what :meth:`layout` wrote in, each file on a thread of its own."""
        written = [file for file in range(1, len(self.fds)) if self.sizes[file]]
        self._on_threads(lambda file: os.ftruncate(self.fds[file], 0), written)
        for file in written:
            self.sizes[file] = 0

    @staticmethod
    def _on_threads(work: Callable[[int], None], files: list[int]) -> None:
        if files:
            with concurrent.futures.ThreadPoolExecutor(len(files)) as threads:
                list(threads.map(work, files))

    def close(self) -> None:
        for fd in self.fds:
            os.close(fd)

    def _offset_of(self, buffer: pa.Buffer | None, size: int) -> int | None:
        """Where ``size`` bytes from ``buffer``'s start lie in the first file; None where they lie elsewhere."""
        if not size:
            return 0
        address = buffer.address
        for start, offset, length, mapping in self._mappings:
            if start <= address and address + size <= start + length and mapping() is not None:
                return offset + address - start
        return None


def _write_all(fd: int, data: memoryview, offset: int) -> None:
    while data:
        written = os.pwrite(fd, data, offset)
        data, offset = data[written:], offset + written


def _shared_page_fill_seconds() -> float:
    """Seconds per page of the fastest of ``_FILL_PROBE_ROUNDS`` fills of a fresh memory file of ``_FILL_PROBE_PAGES``
    pages: create, size, map, write a byte in each page, unmap and close."""
    size = _FILL_PROBE_PAGES * mmap.PAGESIZE
    least = float("inf")
    for _ in range(_FILL_PROBE_ROUNDS):
        began = time.perf_counter()
        fd = os.memfd_create("halo-fill-probe")
        try:
            os.ftruncate(fd, size)
            with mmap.mmap(fd, size) as mapping:
                np.frombuffer(mapping, np.uint8)[:: mmap.PAGESIZE] = 1
        finally:
            os.close(fd)
        least = min(least, time.perf_counter() - began)
    return least / _FILL_PROBE_PAGES


def _encoder_fills_memory_file() -> bool:
    """Whether the encoder writes the rows straight into the pool's memory file: as ``HALO_PACK_POOL_MEMORY_FILE``
    says where it is set; unset, where a fresh page of one fills fast here (:func:`_shared_page_fill_seconds`)."""
    if (flag := parse_flag(os.environ.get(PACK_POOL_MEMORY_FILE) or "")) is not None:
        return flag
    try:
        seconds = _shared_page_fill_seconds()
    except OSError as error:
        logger.info(
            f"The bake's rows are written into the memory file at the pack: a fresh one did not fill ({error})."
        )
        return False
    chosen = seconds <= _SHARED_PAGE_MOST_FILL_SECONDS
    logger.info(
        f"A fresh memory-file page fills in {seconds * 1e6:.2f} us here (at most {_SHARED_PAGE_MOST_FILL_SECONDS * 1e6:.2f}"
        f" us to encode into one): the bake's rows are {'encoded into' if chosen else 'written into'} the memory file."
    )
    return chosen


def _memory_file(writers: int) -> "_RowsMemoryFile | None":
    """The memory files for the bake's rows; None where the platform has none or refuses one, and the rows go to cache
    files on the same pool."""
    if not hasattr(os, "memfd_create"):
        return None
    try:
        return _RowsMemoryFile(writers)
    except OSError as error:
        logger.info(f"The bake's rows go to cache files: no memory file ({error}).")
        return None


class _BakePackPool:
    """A pack server forked now, holding ``workers`` forked workers and, where ``memory_file`` and
    ``HALO_PACK_POOL_HELD_ROWS`` is on (or ``HALO_PACK_POOL_MEMORY_FILE`` set true), the memory file the bake's held
    rows reach the workers through; one request at a time."""

    def __init__(self, workers: int, memory_file: bool = True, workers_at_first_request: bool = False):
        context = multiprocessing.get_context("fork")
        self.workers = workers
        held = fast_path_on(PACK_POOL_HELD_ROWS) or env_flag(PACK_POOL_MEMORY_FILE)
        freeze_gc = fast_path_on(PACK_POOL_GC_FREEZE)
        self.rows = _memory_file(workers) if memory_file and held else None
        self.encoder_fills = self.rows is not None and _encoder_fills_memory_file()
        self._stopped = False
        self._connection, server_end = context.Pipe()
        gc_enabled = gc.isenabled()
        self._server = context.Process(
            target=_serve,
            args=(server_end, self._connection, workers, workers_at_first_request, freeze_gc, gc_enabled),
            name="bake-pack-server",
            daemon=True,
        )
        # Pause cyclic GC across the fork so _serve's bootstrap cannot trigger a Gen-2 CoW scan before it freezes.
        if freeze_gc and gc_enabled:
            gc.disable()
        try:
            self._server.start()
        finally:
            if freeze_gc and gc_enabled:
                gc.enable()
        server_end.close()

    def pack(self, documents: Dataset, seq_length: int, strategy: str, stem: str) -> list[tuple[str, int]]:
        """Each group file written for ``documents``, in row order, with its packed row count. On any failure no
        group file of this request is left behind."""
        files = _cache_file_rows(documents)
        table = documents.data.table
        held = files is None and self.rows is not None and documents._indices is None
        layout = self.rows.layout(table) if held else None
        if files is not None:
            payload = pickle.dumps(("files", files, documents.column_names, len(documents)))
        elif layout is not None:
            payload = pickle.dumps(("memory file", self.rows.files, table.schema, layout, len(documents)))
        else:
            payload = pickle.dumps(("dataset", documents), protocol=pickle.HIGHEST_PROTOCOL)
            if len(payload) > _LARGEST_REQUEST_BYTES:
                raise ValueError(f"the split pickles to {len(payload):,} bytes: its rows are held in memory")
        sent = time.perf_counter()
        starts = list(range(0, len(documents), _PACK_BATCH_ROWS))
        groups = min(len(starts), self.workers * _GROUPS_PER_WORKER)
        bounds = [len(starts) * index // groups for index in range(groups + 1)]
        folder = ensure_cache_dir()
        tasks = [
            (
                starts[bounds[index] : bounds[index + 1]],
                os.path.join(folder, f"{stem}-{index:05d}-of-{groups:05d}.arrow"),
            )
            for index in range(groups)
        ]
        try:
            # A server that stopped before the request refuses it; the reason it left, if any, is the next message.
            with contextlib.suppress(OSError):
                self._connection.send(("pack", payload, seq_length, strategy, tasks))
            try:
                kind, answer = self._connection.recv()
            except EOFError:
                raise RuntimeError("the pack server stopped without an answer") from None
            if kind != "packed":
                raise RuntimeError(f"the pack server failed:\n{answer}")
            _log_group_steps(sent, time.perf_counter(), [marks for *_, marks in answer])
            return [(path, rows) for path, rows, _ in answer]
        except BaseException:
            for _, path in tasks:
                for leftover in [path, *glob.glob(f"{glob.escape(path)}.*.partial")]:
                    with contextlib.suppress(OSError):
                        os.unlink(leftover)
            raise
        finally:
            if layout is not None:
                self.rows.release()

    def stop(self) -> None:
        """Tells the server to stop, once, without waiting: it shuts its workers down beside the bake's next work, and
        :meth:`close` waits for it."""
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
            # The workers are in the server's process group: a server that did not stop by itself leaves none behind.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self._server.pid, signal.SIGKILL)
        if self.rows is not None:
            self.rows.close()  # the arrays in it stay mapped until they are freed


def _serve(
    connection,
    bake_end,
    workers: int,
    workers_at_first_request: bool = False,
    freeze_gc: bool = True,
    gc_enabled: bool = True,
) -> None:
    """The pack server, in a process group of its own with its workers (a terminal's interrupt reaches the bake, which
    stops it): freezes pre-fork objects out of the cyclic collector's scans before forking its workers
    (``HALO_PACK_POOL_GC_FREEZE``), forks every worker at once while single-threaded, then packs each request; with
    ``workers_at_first_request``, forks them when the first request comes, from this small process, so they neither
    copy the bake's grown memory nor compete with its start. A worker that dies fails the request (the executor breaks)
    instead of leaving it waiting."""
    bake_end.close()  # so the bake's exit ends the request loop
    os.setpgid(0, 0)
    if freeze_gc:
        # Move pre-fork objects into CPython's permanent generation (O(1) list splice) so forked workers never trigger
        # a Gen-2 GC scan across shared CoW pages; leave the collector as the bake had it for new post-fork objects.
        gc.freeze()
        if gc_enabled:
            gc.enable()
    executor = None

    def start_workers() -> concurrent.futures.ProcessPoolExecutor:
        if threading.active_count() != 1:
            raise RuntimeError(f"{threading.active_count()} threads in the pack server before it forks its workers")
        # A daemonic process may start no children. The bake still ends this one as its daemon; the executor's
        # shutdown ends the workers.
        multiprocessing.current_process().daemon = False
        started = concurrent.futures.ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork"), initializer=connection.close
        )
        # With fork the first submit forks every worker before the executor starts its manager thread.
        started.submit(os.getpid).result()
        return started

    try:
        if not workers_at_first_request:
            try:
                executor = start_workers()
            except BaseException:
                connection.send(("failed", traceback.format_exc()))
                return
        while True:
            try:
                message = connection.recv()
            except EOFError:
                return
            if message[0] == "stop":
                return
            _, payload, seq_length, strategy, tasks = message
            try:
                if executor is None:
                    executor = start_workers()
                work = [(payload, seq_length, strategy, starts, path) for starts, path in tasks]
                answer = ("packed", list(executor.map(_pack_group, work)))
            except Exception:
                answer = ("failed", traceback.format_exc())
            connection.send(answer)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        connection.close()


_worker_documents: tuple[bytes, Dataset] | None = None


def _step_mark() -> tuple[float, float, int, int]:
    """Now, and this process's CPU seconds, minor page faults and context switches so far."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return time.perf_counter(), usage.ru_utime + usage.ru_stime, usage.ru_minflt, usage.ru_nvcsw + usage.ru_nivcsw


def _log_group_steps(sent: float, answered: float, marks: list[list[tuple[float, float, int, int]]]) -> None:
    """One line on how the workers spent a request: per group the start after the request and the wall of its read
    (the rows' files opened or unpickled), its pack and its write (median and slowest group), and over all groups each
    step's CPU, minor page faults and context switches. A node where work in forked processes is dear shows here."""

    def ms(values: list[float]) -> str:
        ordered = sorted(values)
        return f"{1e3 * ordered[len(ordered) // 2]:.0f}/{1e3 * ordered[-1]:.0f}"

    steps = ("read", "pack", "write")
    walls = {step: [group[index + 1][0] - group[index][0] for group in marks] for index, step in enumerate(steps)}
    used = {
        step: [sum(group[index + 1][field] - group[index][field] for group in marks) for field in (1, 2, 3)]
        for index, step in enumerate(steps)
    }
    logger.info(
        f"The pack pool's {len(marks)} groups took {1e3 * (answered - sent):.0f} ms; per group (median/slowest) start "
        f"+{ms([group[0][0] - sent for group in marks])} ms, "
        + ", ".join(f"{step} {ms(walls[step])} ms" for step in steps)
        + "; over all groups CPU / minor faults / context switches: "
        + ", ".join(
            f"{step} {1e3 * cpu:.0f} ms / {faults} / {switches}" for step, (cpu, faults, switches) in used.items()
        )
        + "."
    )


def _pack_group(task: tuple) -> tuple[str, int, list[tuple[float, float, int, int]]]:
    """In a worker: the packed rows of one group of batches written to its file (a partial name, then renamed), with
    :func:`_step_mark` before its read, its pack, its write and after. A split held whole by cache files is read from
    the files its group touches, one in the memory file is mapped from it; any other split is unpickled whole."""
    global _worker_documents
    marks = [_step_mark()]
    payload, seq_length, strategy, starts, path = task
    if _worker_documents is not None and _worker_documents[0] == payload:
        rows, batch_starts = _worker_documents[1], pa.table({"batch_start": starts})
    else:
        request = pickle.loads(payload)
        if request[0] == "dataset":
            _worker_documents = (payload, request[1].with_format("arrow"))
            rows, batch_starts = _worker_documents[1], pa.table({"batch_start": starts})
        else:
            stop = min(starts[-1] + _PACK_BATCH_ROWS, request[-1])
            if request[0] == "files":
                rows = _rows_between(request[1], request[2], starts[0], stop)
            else:
                rows = _table_from_layout(*request[1:4]).slice(starts[0], stop - starts[0])
            batch_starts = pa.table({"batch_start": [start - starts[0] for start in starts]})
    marks.append(_step_mark())
    table = _pack_batches(batch_starts, rows, seq_length, strategy)
    marks.append(_step_mark())
    # The schema metadata datasets' ArrowWriter writes, so the file reads back with the same features.
    info = asdict(DatasetInfo(features=Features.from_arrow_schema(table.schema)))
    table = table.replace_schema_metadata({"huggingface": json.dumps({"info": {"features": info["features"]}})})
    partial = f"{path}.{os.getpid()}.partial"
    with pa.OSFile(partial, "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    os.replace(partial, path)
    marks.append(_step_mark())
    return path, table.num_rows, marks


_pool: _BakePackPool | None = None


_late_workers = 0  # inside a block whose pool forks at the pack (HALO_PACK_POOL_LATE_FORK): its worker count


@contextlib.contextmanager
def bake_pack_pool(workers: int) -> Iterator[None]:
    """The pack pool for the bake inside the block, where ``workers`` > 1 and ``HALO_PACK_POOL`` is on; closed at the
    block's end. With ``HALO_PACK_POOL_LATE_FORK`` on, where the main thread is the only one, the block forks the pack
    server at once, from the bake's small start, with the memory file; the server forks its workers as it starts,
    beside the bake's load and encode (at the first pack with ``HALO_PACK_POOL_EARLY_WORKERS`` off); beside another
    thread the bake's first pool pack forks the whole pool, as datasets' map forks its workers, without a memory file.
    With it off, the block starts the whole pool at once where the process holds no thread but the main one (a fork
    beside another thread may copy a lock)."""
    global _pool, _late_workers
    if workers > 1 and fast_path_on(PACK_POOL) and fast_path_on(PACK_POOL_LATE_FORK) and _pool is None:
        if threading.active_count() == 1:
            with contextlib.suppress(OSError):
                _pool = _BakePackPool(workers, workers_at_first_request=not fast_path_on(PACK_POOL_EARLY_WORKERS))
        if _pool is None:
            _late_workers = workers
        try:
            yield
        finally:
            _late_workers = 0
            _close_pool()
        return
    alive = [thread.name for thread in threading.enumerate()]
    if workers < 2 or not fast_path_on(PACK_POOL) or len(alive) != 1 or _pool is not None:
        if workers > 1 and fast_path_on(PACK_POOL):
            logger.info(f"The pack runs in datasets' map: threads {alive} are alive at the top of the bake.")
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
    """Whether the bake's pack pool is up with its memory file, so the tokenized rows it packs may stay in memory."""
    pool = _pool
    return pool is not None and pool.rows is not None


def find_pack_pool_allocator() -> Callable[[int, type], np.ndarray] | None:
    """Where the bake's pack pool is up with its memory file and its encoder fills it
    (:func:`_encoder_fills_memory_file`), the ``np.empty`` whose arrays its workers read in place, so the encoder writes
    its rows into the file; None otherwise."""
    return _pool.rows.empty if pack_pool_holds_rows() and _pool.encoder_fills else None


def _close_pool() -> None:
    global _pool
    pool, _pool = _pool, None
    if pool is not None:
        pool.close()


def pack_split(
    dataset: Dataset, seq_length: int, strategy: str, split: str, num_proc: int, last_pack: bool = False
) -> Dataset:
    """``coordinated_pack(dataset, ...)``'s rows, in its order, packed on the bake's pool where one is up; anything
    the pool cannot do, or an error in it, packs with coordinated_pack. After the bake's ``last_pack`` the pool's server
    is told to stop at once (``HALO_PACK_POOL_STOP_EARLY``), so it shuts its workers down beside the rest of the bake;
    the block's end still waits for it."""
    global _pool
    if _pool is None and _late_workers and len(dataset) and strategy in _TRL_PACKERS:
        try:
            _pool = _BakePackPool(_late_workers, memory_file=False)
        except OSError as error:
            logger.warning(f"The pack runs in datasets' map: its pool did not start ({error}).")
    pool = _pool
    if pool is None or not len(dataset) or strategy not in _TRL_PACKERS:
        return coordinated_pack(dataset, seq_length, strategy, split, num_proc)
    documents = pack_documents(dataset)
    cache_name = packed_cache_file_name(
        documents, "wrapped_documents" if strategy == "wrapped" else strategy, seq_length, split
    )
    label = f"[packing the {split} split] Main (rank {get_global_rank()})"  # the operation the kit's clock reads
    logger.info(f"{label}...")
    written: list[tuple[str, int]] = []
    try:
        written = pool.pack(documents, seq_length, strategy, cache_name.removesuffix(".arrow") + "-pool")
        if last_pack and fast_path_on(PACK_POOL_STOP_EARLY):
            pool.stop()
        parts = [Dataset.from_file(path) for path, _ in written]
        if [len(part) for part in parts] != [rows for _, rows in written]:
            raise RuntimeError("a group file holds another row count than its worker wrote")
        packed = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
    except Exception as error:
        _close_pool()
        for path, _ in written:
            with contextlib.suppress(OSError):
                os.unlink(path)
        logger.warning(f"The pack pool failed; the {split} split packs in datasets' map: {error}")
        return coordinated_pack(dataset, seq_length, strategy, split, num_proc)
    logger.info(f"{label} completed")
    stamp_cache_key(packed, cache_name)
    return restore_documents_format(packed, documents)
