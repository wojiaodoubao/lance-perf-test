import os
import shutil

import lance
import numpy as np
import pyarrow as pa
import pytest
from lance import LanceDataset

LANCE_PATH = "memory://test.lance"
# LANCE_PATH = "./test.lance"
BATCH_SIZE = 1024


def gen_key(key):
    return f"{key:032d}".encode()


def gen_dataset(
    path: str, data_storage_version, total_rows: int, value_length: int
) -> LanceDataset:
    if os.path.exists(path):
        shutil.rmtree(path)

    schema = pa.schema(
        [
            pa.field("k", pa.binary(), nullable=False),
            pa.field("v", pa.binary(), nullable=False),
        ]
    )

    def gen_batches():
        for start in range(0, total_rows, BATCH_SIZE):
            stop = min(start + BATCH_SIZE, total_rows)
            arr_k = [gen_key(i) for i in range(start, stop)]
            arr_v = [os.urandom(value_length) for _ in range(start, stop)]
            batch = pa.RecordBatch.from_arrays(
                [arr_k, arr_v], schema=schema
            )
            yield batch

    table = pa.Table.from_batches(gen_batches(), schema=schema)
    return lance.write_dataset(
        table,
        path,
        data_storage_version=data_storage_version,
        max_rows_per_file=total_rows,
        max_rows_per_group=BATCH_SIZE,
    )


def gen_ranges(total_rows, num_rows):
    return np.random.choice(total_rows, num_rows, replace=False)


@pytest.mark.benchmark()
@pytest.mark.parametrize("lance_format_version", [("stable", "V2_0"), ("2.1", "V2_1")])
@pytest.mark.parametrize("total_rows", (10_000, 100_000, 1_000_000))
@pytest.mark.parametrize("value_length", (100, 1_000, 10_000))
@pytest.mark.parametrize("num_rows", [1, 10, 100, 1000])
def test_dataset_take(benchmark, lance_format_version, total_rows, value_length, num_rows):
    data_storage_version, version_name = lance_format_version
    ds = gen_dataset(LANCE_PATH, data_storage_version, total_rows, value_length)
    total_rows = ds.count_rows()
    rows = gen_ranges(total_rows, num_rows)
    session = ds.open_session()

    def dataset_take_rows_bench():
        batch = session.take(rows)
        assert batch.num_rows == num_rows

    benchmark.group = (
        f"{version_name} Random Take Dataset({total_rows} total rows, "
        f"{value_length} value length, {num_rows} rows per take)"
    )
    benchmark(dataset_take_rows_bench)
