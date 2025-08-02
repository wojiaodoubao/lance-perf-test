import os
import shutil

import lmdb
import numpy as np
import pytest

LMDB_LOCAL_PATH = "./perf_lmdb"
MMAP_SIZE = 10 << 30


def gen_key(key):
    return f"{key:032d}".encode()


def gen_lmdb(total_rows, value_length):
    if os.path.exists(LMDB_LOCAL_PATH):
        shutil.rmtree(LMDB_LOCAL_PATH)

    batch_size = 10000
    env = lmdb.open(LMDB_LOCAL_PATH, map_size=20 << 30, readonly=False, lock=True, create=True)
    for i in range(0, total_rows, batch_size):
        writer = env.begin(write=True)
        for j in range(i, min(i + batch_size, total_rows)):
            key = gen_key(j)
            value = os.urandom(value_length)
            writer.put(key, value)
        writer.commit()

    env.sync()
    env.close()


def warmup():
    for _ in range(3):
        env = lmdb.open(LMDB_LOCAL_PATH, map_size=MMAP_SIZE)
        with env.begin(write=False) as txn:
            for key, value in txn.cursor():
                len(key)
                len(value)


def gen_ranges(total_rows, num_rows):
    assert total_rows > num_rows
    return np.random.choice(total_rows, num_rows, replace=False)


@pytest.mark.benchmark()
@pytest.mark.parametrize("total_rows", (10_000, 100_000, 1_000_000))
@pytest.mark.parametrize("value_length", (100, 1_000, 10_000))
@pytest.mark.parametrize("num_rows", [1, 10, 100, 1000])
def test_lmdb(benchmark, total_rows, value_length, num_rows):
    gen_lmdb(total_rows, value_length)
    # 预热一下lmdb，尽量都能命中pagecache
    warmup()

    rows = gen_ranges(total_rows, num_rows)

    def random_access_rows_bench():
        with lmdb.open(LMDB_LOCAL_PATH, readonly=True, lock=False, map_size=MMAP_SIZE) as env:
            with env.begin(write=False) as reader:
                for row in rows:
                    key = gen_key(row)
                    value = reader.get(key)
                    assert value

    benchmark.group = (
        f"LMDB Random Access ({total_rows} total rows, {value_length} value length, {num_rows} rows per take)"
    )
    benchmark(random_access_rows_bench)