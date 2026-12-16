import tempfile
import unittest
from pathlib import Path

import numpy as np

from chess_transformer.dataset import RECORD_DTYPE
from chess_transformer.order_experiment import ARMS, BUCKETS, chunk_quotas
from chess_transformer.zephon_loader import ZephonChessLoader
from scripts.convert_to_parquet import convert_shards_to_parquet


class TestOrderExperiment(unittest.TestCase):
    def test_full_budget(self):
        sizes = dict(zip(BUCKETS, [16715695, 11329908, 1962021, 6933253]))
        uniform, forward, reverse = [
            chunk_quotas(sizes, arm, 30000, 1024, 16384) for arm in ARMS
        ]
        for chunks in (uniform, forward, reverse):
            np.testing.assert_array_equal(
                chunks.sum(axis=0), [13900757, 9421941, 1631615, 5765687]
            )
            np.testing.assert_array_equal(chunks.sum(axis=1), 16384)
            self.assertGreaterEqual(chunks.min(), 0)
        np.testing.assert_array_equal(forward[::-1], reverse)
        self.assertLess(forward[0, 0], uniform[0, 0])
        self.assertGreater(forward[-1, 0], uniform[-1, 0])
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            chunk_quotas(sizes, ARMS[0], 40000, 1024, 16384)

    def test_same_rows_through_zephon(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = np.zeros(1024, dtype=RECORD_DTYPE)
            rows["depth"] = np.tile([14, 20, 26, 0], 256)
            rows["source"][3::4] = 1
            rows["cp"] = np.arange(
                len(rows)
            )  # unique identity recovered from training tensors
            rows.tofile(Path(tmp) / "train_fixture.bin")
            pq = str(Path(tmp) / "pq")
            convert_shards_to_parquet(tmp, pq, rows_per_shard=90)
            orders = []
            reports = []
            for arm in ARMS:
                loader = ZephonChessLoader(
                    pq, 16, 40, arm, chunk_size=64, workers=1, mtp_mode=False
                )
                stream = iter(loader)
                order = []
                for _ in range(40):
                    order.extend(next(stream)[6].tolist())
                stream.close()
                self.assertEqual(len(set(order)), 640)
                orders.append(order)
                reports.append(loader.experiment.report())
                with self.assertRaisesRegex(ValueError, "Repeated"):
                    loader.experiment.observe([(0, 0, 0)] * 16)
            for i in (1, 2):
                self.assertEqual(reports[0], reports[i])
                self.assertCountEqual(orders[0], orders[i])
                self.assertNotEqual(orders[0], orders[i])
            self.assertNotEqual(orders[1], orders[2])
