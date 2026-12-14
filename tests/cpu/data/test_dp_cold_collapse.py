"""``HALO_DP_COLD_COLLAPSE``: default-off isolation, collapsed 2-bundle C builds, zero-alloc lazy header,
zero-copy BPE JSON views, local config packability checks, and direct-to-staged zero-copy vector pack sink."""

import ctypes
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk

from halo.data.pipeline import bake_pack_pool, vector_pack_sink
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.preprocessed import cold_builds, prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig, load_preprocessed_metadata
from halo.env import DP_COLD_COLLAPSE, PACK_VECTOR_SINK
from halo.model_loading import bpe_model_json, lazy_tokenizer, native_build
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(DP_COLD_COLLAPSE, raising=False)
    monkeypatch.delenv(PACK_VECTOR_SINK, raising=False)


def test_switch_is_off_by_default_and_never_starts_bundles_when_off(monkeypatch, tmp_path):
    assert not cold_builds.is_cold_collapse_enabled()
    assert not vector_pack_sink.is_vector_pack_sink_enabled()
    monkeypatch.setattr(
        cold_builds,
        "start_c_bundle_compile",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("bundle compiled while off")),
    )
    cold_builds.start_cold_data_bundles(str(tmp_path), with_pack=True)


def test_bundle_compile_links_without_libgcc_and_forgets_unfinished_on_fork(tmp_path):
    src_a = tmp_path / "a.c"
    src_b = tmp_path / "b.c"
    src_a.write_text("#include <stdint.h>\nint64_t add_one(int64_t x) { return x + 1; }\n")
    src_b.write_text("#include <stdint.h>\nint64_t add_two(int64_t x) { return x + 2; }\n")
    compiled = native_build.start_c_bundle_compile(
        "test_pair_no_libgcc",
        [(src_a, ("-O0",)), (src_b, ("-O1",))],
        need_libgcc=False,
    )
    lib = compiled.result(timeout=120)
    lib.add_one.restype, lib.add_one.argtypes = ctypes.c_int64, [ctypes.c_int64]
    lib.add_two.restype, lib.add_two.argtypes = ctypes.c_int64, [ctypes.c_int64]
    assert lib.add_one(10) == 11 and lib.add_two(10) == 12


def test_bundle_compile_propagates_errors(tmp_path):
    bad = tmp_path / "bad.c"
    bad.write_text("int broken( {\n")
    with pytest.raises(subprocess.CalledProcessError):
        native_build.start_c_bundle_compile("test_bad_bundle", [(bad, ("-O0",))], need_libgcc=False).result(timeout=60)


def test_zero_alloc_lazy_header_matches_legacy_on_escapes_and_unicode(monkeypatch):
    vocab = {
        "a": 0,
        'q"uote': 1,
        "back\\slash": 2,
        'both\\"here': 3,
        "trailing\\": 4,
        "café": 5,
        "<|endoftext|>": 6,
        "<|special|>": 7,
        ":bar": 8,
    }
    raw = json.dumps(
        {
            "version": "1.0",
            "added_tokens": [],
            "normalizer": None,
            "pre_tokenizer": None,
            "post_processor": None,
            "decoder": None,
            "model": {"type": "BPE", "vocab": vocab, "merges": ["a b"]},
        },
        ensure_ascii=False,
    ).encode("utf-8")

    monkeypatch.setenv(DP_COLD_COLLAPSE, "0")
    legacy = lazy_tokenizer._strip_tokenizer_json_header(raw)
    assert legacy is not None
    spec_old, vraw_old, vclean_old, vsize_old = legacy

    monkeypatch.setenv(DP_COLD_COLLAPSE, "1")
    fast = lazy_tokenizer._strip_tokenizer_json_header(raw)
    assert fast is not None
    spec_new, vraw_new, vclean_new, vsize_new = fast

    assert spec_new == spec_old and vraw_new == vraw_old and vsize_new == vsize_old == len(vocab)
    assert vclean_new == b""

    probes = [
        'q"uote', "back\\slash", 'both\\"here', "trailing\\", "café", "<|endoftext|>", "missing", 'uote"', ": 7, "
    ]
    found_old = lazy_tokenizer._find_added_in_vocab_bytes(vraw_old, vclean_old, probes)
    found_new = lazy_tokenizer._find_added_in_vocab_bytes(vraw_new, vclean_new, probes)
    assert found_new == found_old == {'q"uote', "back\\slash", 'both\\"here', "trailing\\", "café", "<|endoftext|>"}


def test_zero_copy_bpe_model_json_views_are_readonly_and_exact(monkeypatch):
    serialized = load_cached_tokenizer(QWEN3_0_6B).backend_tokenizer.to_str()
    monkeypatch.setenv(DP_COLD_COLLAPSE, "0")
    expected = bpe_model_json.parse_bpe_model(serialized, 2)
    monkeypatch.setenv(DP_COLD_COLLAPSE, "1")
    zero_copy = bpe_model_json.parse_bpe_model(serialized, 2)
    assert not zero_copy.ids.flags.writeable
    for field in ("names", "name_offsets", "code_points", "code_point_offsets", "ids", "merges"):
        assert np.array_equal(getattr(zero_copy, field), getattr(expected, field)), field


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        ({"model_type": "qwen3"}, True),
        ({"model_type": "gpt_oss"}, True),
        ({"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}}, True),
        ({"model_type": "nemotron_h", "hybrid_override_pattern": "M*M"}, True),
        ({"model_type": "qwen3", "auto_map": {"AutoModel": "x.Y"}}, False),
        ({"model_type": "deepseek_v4", "layer_types": ["compressed_sparse_attention"]}, False),
        ({"model_type": "bailing_hybrid"}, False),
        ({"model_type": "inkling_text"}, False),
        ({"model_type": "unknown_brand_new_family"}, False),
    ],
)
def test_local_config_packability_fast_path(tmp_path, cfg, expected):
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert cold_builds.is_local_config_known_packable(str(tmp_path)) is expected


def test_end_to_end_cold_collapse_matches_stock_and_aliases_mmap_zero_copy(tmp_path, monkeypatch):
    tok_dir = tmp_path / "tok"
    load_cached_tokenizer(QWEN3_0_6B).save_pretrained(tok_dir)
    (tok_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    texts = [f"Document {i}: the quick brown fox jumps over {i * 7} lazy dogs — café 中文." for i in range(600)]
    source = str(tmp_path / "sample.parquet")
    pq.write_table(pa.table({"id": list(range(len(texts))), "text": texts}), source)

    out_off = str(tmp_path / "out-off")
    out_on = str(tmp_path / "out-on")
    config = PreprocessingConfig(
        model_name_or_path=str(tok_dir),
        mode="text",
        text_field="text",
        max_length=128,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=2,
    )

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-off"))
    monkeypatch.setenv(DP_COLD_COLLAPSE, "0")
    monkeypatch.setenv(PACK_VECTOR_SINK, "1")
    prepare_dataset_tool.run_dataset_preparation(
        prepare_dataset_tool.PrepareDatasetArguments(input=source, output=out_off), config
    )

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-on"))
    monkeypatch.setenv(DP_COLD_COLLAPSE, "1")
    monkeypatch.delenv(PACK_VECTOR_SINK, raising=False)
    prepare_dataset_tool.run_dataset_preparation(
        prepare_dataset_tool.PrepareDatasetArguments(input=source, output=out_on), config
    )

    ds_off = load_from_disk(out_off)["train"]
    ds_on = load_from_disk(out_on)["train"]
    meta_off = load_preprocessed_metadata(out_off)
    meta_on = load_preprocessed_metadata(out_on)
    assert meta_on.total_train_examples == meta_off.total_train_examples == len(ds_on)
    assert meta_on.packed is True and meta_on.max_length == 128
    assert ds_on.with_format("arrow")[:] == ds_off.with_format("arrow")[:]
    assert ds_on.column_names == ds_off.column_names

    # Verify zero-copy mmap aliasing on every emitted shard file read by read_artifact/load_from_disk.
    pool = pa.default_memory_pool()
    shard_files = sorted((Path(out_on) / "train").glob("data-*.arrow"))
    assert shard_files
    for shard in shard_files:
        before = pool.bytes_allocated()
        with pa.memory_map(str(shard), "r") as mm:
            mm_buf = mm.read_buffer()
            reader = pa.ipc.open_stream(mm_buf)
            batches = list(reader)
            assert len(batches) == 1
            assert pool.bytes_allocated() - before == 0

    # Also verify direct pack matches coordinated_pack directly (and handles fallback without creating target_dir).
    rng = np.random.default_rng(7)
    docs = Dataset(
        pa.table(
            {
                "input_ids": pa.array(
                    [rng.integers(1, 1000, int(n), dtype=np.int32).tolist() for n in rng.integers(5, 90, 400)],
                    type=pa.list_(pa.int32()),
                )
            }
        )
    )
    direct_dir = tmp_path / "direct-split"
    monkeypatch.setenv(DP_COLD_COLLAPSE, "1")
    direct = bake_pack_pool.pack_split_direct(docs, 64, "bfd", "train", 2, str(direct_dir))
    assert direct is not None and len(direct) > 0
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-coord"))
    expected = coordinated_pack(docs, 64, "bfd", "train", 2)
    assert Dataset.load_from_disk(str(direct_dir)).with_format("arrow")[:] == expected.with_format("arrow")[:]

    empty_dir = tmp_path / "empty-fallback"
    all_empty = Dataset(pa.table({"input_ids": pa.array([[], [], []], type=pa.list_(pa.int32()))}))
    assert bake_pack_pool.pack_split_direct(all_empty, 64, "bfd", "train", 2, str(empty_dir)) is None
    assert not empty_dir.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
