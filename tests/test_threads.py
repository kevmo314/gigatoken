"""One tokenizer shared by threads returns what it returns on one thread."""

import threading
from concurrent.futures import ThreadPoolExecutor

from pytest import fixture

import gigatoken

TEXTS = [f"The quick brown fox #{i} jumps over the naïve dog. " * (1 + i % 7) for i in range(64)]
# Large enough that a batch encode stays in Rust, GIL released, for a while.
BIG_TEXTS = ["the quick brown fox jumps over the lazy dog " * 20_000] * 24


@fixture(params=["gpt2", "tinyllama"])
def tok(request) -> gigatoken.Tokenizer:
    return gigatoken.Tokenizer(request.getfixturevalue(f"{request.param}_tokenizer_path"))


def encode_from_threads(tok, n_threads: int = 8) -> None:
    expected = [tok.encode(text).tolist() for text in TEXTS]
    barrier = threading.Barrier(n_threads)

    def work() -> None:
        barrier.wait()
        for _ in range(20):
            assert [tok.encode(text).tolist() for text in TEXTS] == expected

    with ThreadPoolExecutor(n_threads) as pool:
        for future in [pool.submit(work) for _ in range(n_threads)]:
            future.result()


def test_concurrent_encode(tok):
    encode_from_threads(tok)


def test_encode_during_encode_batch(tok):
    stop = threading.Event()
    batcher = threading.Thread(target=lambda: [tok.encode_batch(BIG_TEXTS) for _ in iter(stop.is_set, True)])
    batcher.start()
    try:
        encode_from_threads(tok)
    finally:
        stop.set()
        batcher.join()
