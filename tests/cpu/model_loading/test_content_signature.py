"""The signing process: it signs a serialization as this process does, a prebuild keeps its answer for the map cache
name, and a process that answers wrong, or a forked child that has none, leaves the signature to this process."""

import os

import pytest

from halo.model_loading import byte_level_bpe, content_signature, tokenizer_backend
from halo.model_loading.tokenizer_backend import backend_content_signature, request_content_signature
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer
from tests.cpu.word_level_tokenizer import build_word_level_tokenizer


@pytest.fixture(autouse=True)
def _fresh_signer(monkeypatch):
    tokenizer_backend._stop_signer()
    monkeypatch.setattr(tokenizer_backend, "_signer", None)
    monkeypatch.setattr(tokenizer_backend, "_signer_usable", True)
    yield
    tokenizer_backend._stop_signer()


def test_the_signing_process_signs_as_this_process():
    for tokenizer in (load_cached_tokenizer(QWEN3_0_6B), build_word_level_tokenizer(["w1", "w2"])):
        serialized = tokenizer.backend_tokenizer.to_str()
        assert request_content_signature(serialized).result() == content_signature.content_signature(serialized)
    assert tokenizer_backend._signer is not None and tokenizer_backend._signer.poll() is None, (
        "one process serves both"
    )


def test_a_prebuild_keeps_the_signing_processs_signature(monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    serialized = tokenizer.backend_tokenizer.to_str()
    expected = content_signature.content_signature(serialized)

    def in_process(*args):
        raise AssertionError("signed in this process")

    monkeypatch.setattr(tokenizer_backend, "_parsed_content_signature", in_process)
    monkeypatch.setattr(tokenizer_backend, "_content_signature", in_process)
    byte_level_bpe.prebuild_byte_level_bpe_encoder(tokenizer)
    byte_level_bpe.join_byte_level_bpe_prebuilds()
    assert backend_content_signature(tokenizer, serialized) == expected


def test_a_signing_process_that_answers_wrong_leaves_the_signature_to_this_process(monkeypatch, tmp_path):
    script = tmp_path / "wrong_signer.py"
    script.write_text("import sys\nsys.stdin.buffer.read(8)\nsys.stdout.write('not a signature\\n')\n")
    monkeypatch.setattr(tokenizer_backend, "_SIGNER_SCRIPT", str(script))
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    serialized = tokenizer.backend_tokenizer.to_str()
    assert request_content_signature(serialized).result() is None
    assert tokenizer_backend._signer is None and not tokenizer_backend._signer_usable, "it is not asked again"
    byte_level_bpe.prebuild_byte_level_bpe_encoder(tokenizer)
    byte_level_bpe.join_byte_level_bpe_prebuilds()
    assert backend_content_signature(tokenizer, serialized) == content_signature.content_signature(serialized)


def test_a_forked_child_never_writes_to_its_parents_signing_process():
    serialized = build_word_level_tokenizer(["w"]).backend_tokenizer.to_str()
    assert request_content_signature(serialized).result() is not None
    child = os.fork()
    if child == 0:
        unused = request_content_signature(serialized).result() is None and tokenizer_backend._signer is None
        os._exit(0 if unused else 1)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    assert request_content_signature(serialized).result() == content_signature.content_signature(serialized)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
