"""``read_parquet_table`` against ``pq.read_table``: equal tables, metadata included, over the page shapes pyarrow
writes (data pages v1 and v2, PLAIN and dictionary values, a dictionary that falls back to PLAIN, SNAPPY or none, nulls,
empty and non-ASCII strings, several row groups and pages), with the string columns decoded by the C decoder and not
by pyarrow; columns it does not take, a codec it does not read, and a missing compiler fall back to pyarrow."""

import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data.sources import parquet_strings
from halo.data.sources.parquet_strings import read_parquet_table


def _texts(count: int, seed: int, nulls: bool) -> list[str | None]:
    rng = random.Random(seed)
    alphabet = "abc xyz 019 \n\té ü 中文 😀"
    texts = ["".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 40))) for _ in range(count)]
    texts[::17] = [""] * len(texts[::17])
    if nulls:
        texts[3::11] = [None] * len(texts[3::11])
    return texts


def _table(count: int, seed: int, nulls: bool) -> pa.Table:
    texts = _texts(count, seed, nulls)
    repeated = [f"id-{index % 23}" for index in range(count)]
    return pa.table(
        {
            "text": pa.array(texts, pa.string()),
            "id": pa.array(repeated, pa.string()),
            "blob": pa.array([None if t is None else t.encode()[:5] for t in texts], pa.binary()),
            "wide": pa.array(texts, pa.large_string()),
            "number": pa.array(range(count), pa.int64()),
        }
    )


def _read_columns(monkeypatch) -> list:
    calls = []
    read_table = pq.read_table
    monkeypatch.setattr(
        parquet_strings.pq,
        "read_table",
        lambda *args, **kwargs: calls.append(kwargs.get("columns")) or read_table(*args, **kwargs),
    )
    return calls


@pytest.mark.parametrize("compression", ["snappy", "none"])
@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("dictionary", [True, False])
@pytest.mark.parametrize("nulls", [False, True])
@pytest.mark.parametrize("threads", [1, 4])
def test_the_decoded_table_is_pyarrows(tmp_path, monkeypatch, compression, version, dictionary, nulls, threads):
    path = str(tmp_path / "sample.parquet")
    pq.write_table(
        _table(3000, seed=threads, nulls=nulls),
        path,
        compression=compression,
        data_page_version=version,
        use_dictionary=dictionary,
        data_page_size=2048,
        row_group_size=1100,
    )
    expected = pq.read_table(path, memory_map=True)
    calls = _read_columns(monkeypatch)
    table = read_parquet_table(path, threads)
    assert table.equals(expected, check_metadata=True)
    assert calls == [["number"]], "only the integer column is pyarrow's"


def test_a_dictionary_that_falls_back_to_plain_pages_decodes_both(tmp_path, monkeypatch):
    path = str(tmp_path / "fallback.parquet")
    pq.write_table(_table(4000, seed=7, nulls=True), path, dictionary_pagesize_limit=256, data_page_size=1024)
    expected = pq.read_table(path, memory_map=True)
    calls = _read_columns(monkeypatch)
    assert read_parquet_table(path, 3).equals(expected, check_metadata=True)
    assert calls == [["number"]]


@pytest.mark.parametrize("nulls", [False, True])
def test_a_row_group_past_a_narrow_arrays_bytes_decodes_as_narrow_chunks_that_share_its_data(
    tmp_path, monkeypatch, nulls
):
    path = str(tmp_path / "large.parquet")
    pq.write_table(_table(3000, seed=5, nulls=nulls), path, data_page_size=2048, row_group_size=2000)
    expected = pq.read_table(path, memory_map=True)
    monkeypatch.setattr(parquet_strings, "_NARROW_BYTES", 1000)
    calls = _read_columns(monkeypatch)
    table = read_parquet_table(path, 3)
    assert table.equals(expected, check_metadata=True)
    assert calls == [["number"]], "the decoder, not pyarrow, reads every string column"
    for name in ("text", "id", "blob"):
        chunks = table.column(name).chunks
        assert len(chunks) > 2 and all(chunk.buffers()[2].size <= 1000 for chunk in chunks), name
    assert table.column("wide").num_chunks == 2, "a wide type keeps a chunk per row group"


def test_a_row_past_a_narrow_arrays_bytes_leaves_its_column_to_pyarrow(tmp_path, monkeypatch):
    path = str(tmp_path / "long-row.parquet")
    pq.write_table(_table(600, seed=6, nulls=True), path)
    expected = pq.read_table(path, memory_map=True)
    monkeypatch.setattr(parquet_strings, "_NARROW_BYTES", 30)
    calls = _read_columns(monkeypatch)
    assert read_parquet_table(path, 2).equals(expected, check_metadata=True)
    assert calls == [["text", "number"]], "a text of over 30 bytes cannot sit in a narrow chunk of 30"


def test_empty_and_one_row_files_decode(tmp_path):
    for count in (0, 1):
        path = str(tmp_path / f"rows-{count}.parquet")
        pq.write_table(_table(count, seed=count, nulls=False), path)
        assert read_parquet_table(path, 4).equals(pq.read_table(path, memory_map=True), check_metadata=True)


def test_a_codec_the_decoder_does_not_read_is_pyarrows(tmp_path, monkeypatch):
    path = str(tmp_path / "zstd.parquet")
    pq.write_table(_table(500, seed=1, nulls=True), path, compression="zstd")
    expected = pq.read_table(path, memory_map=True)
    calls = _read_columns(monkeypatch)
    assert read_parquet_table(path, 2).equals(expected, check_metadata=True)
    assert calls == [None], "the whole file is read by pyarrow"


def test_without_the_decoder_every_column_is_pyarrows(tmp_path, monkeypatch):
    path = str(tmp_path / "plain.parquet")
    pq.write_table(_table(500, seed=2, nulls=False), path)
    built = parquet_strings.concurrent.futures.Future()
    built.set_result(None)
    monkeypatch.setattr(parquet_strings, "_build", built)
    assert read_parquet_table(path, 2).equals(pq.read_table(path, memory_map=True), check_metadata=True)


def test_a_damaged_page_is_refused_and_read_by_pyarrow(tmp_path, monkeypatch):
    path = tmp_path / "damaged.parquet"
    pq.write_table(
        _table(800, seed=3, nulls=False).select(["text"]), str(path), compression="snappy", use_dictionary=False
    )
    metadata = pq.read_metadata(str(path))
    chunk = metadata.row_group(0).column(0)
    data = bytearray(path.read_bytes())
    # The first page's header is intact; a byte inside its compressed values breaks the Snappy stream or the lengths.
    middle = chunk.data_page_offset + chunk.total_compressed_size // 2
    data[middle] ^= 0xFF
    path.write_bytes(bytes(data))
    calls = _read_columns(monkeypatch)
    try:
        expected = pq.read_table(str(path), memory_map=True)
    except (OSError, pa.ArrowException) as exc:
        with pytest.raises(type(exc)):
            read_parquet_table(str(path), 2)
        return
    assert read_parquet_table(str(path), 2).equals(expected, check_metadata=True)
    assert calls[-1] == ["text"], "the refused column is pyarrow's"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
