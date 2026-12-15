"""CPU tests for Figure 10b. Run with python study/test_review2_flops.py."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from review2_flops import DEPTHS, OUT, Inkling, collect, pairs


class TestFlops(unittest.TestCase):
    def setUp(self):
        self.model = Inkling(
            json.loads((OUT / "inputs.json").read_text())["text_config"]
        )

    def test_window_and_cache(self):
        for n in (0, 1, 97, 1024, 1025, 1600):
            self.assertEqual(pairs(n, 1024), sum(min(i, 1024) for i in range(1, n + 1)))
            for d in DEPTHS:
                # Four groups of six at one pass. One global layer in each group.
                expected = 4 * 24 * 128 * (2 + 2 * d) * (5 * pairs(n, 1024) + pairs(n))
                self.assertEqual(self.model.trunk(n, d)["attention"], expected)

    def test_shapes(self):
        # Independently checked against the released checkpoint's projection shapes.
        for d in DEPTHS:
            c = self.model.trunk(1, d)
            layers = 12 + 12 * d
            self.assertEqual(c["experts"], 2 * layers * 8 * (2304 * 2304 + 2304 * 1152))
            self.assertEqual(c["router"], 2 * layers * 128 * 2304)
            self.assertEqual(
                c["message_gates"], 2 * 12 * (d - 1) * 4 * (64 * 4608 + 2 * 2304 * 64)
            )
            self.assertEqual(
                c["dense"],
                2
                * 2304
                * (layers * (3 * 3072 + 2 * 1024 + 24 + 384) + (2 + 2 * d) * 64),
            )
            self.assertEqual(self.model.readout, 2 * 200058 * 2304)
            self.assertEqual(c["prelude"], self.model.trunk(1, 1)["prelude"])
            self.assertEqual(c["coda"], self.model.trunk(1, 1)["coda"])

    def test_stream(self):
        for cap, draft, answer, heads, positions, extra in [
            (0, 0, 1, 2, 87, 0),
            (32, 32, 16, 48, 133, 111),
            (2048, 14, 2, 18, 102, 94),
            (96, 0, 0, 2, 86, 80),
        ]:
            r = self.model.question(
                3, cap, 80, draft, 6, answer, draft < cap, answer < 16
            )
            self.assertEqual(r["input_positions"], positions)
            self.assertEqual(r["head_calls"], heads)
            self.assertEqual(
                r["two_call_flops"] - r["total_flops"],
                self.model.trunk(extra, 3)["trunk"],
            )

    def test_all_records(self):
        with TemporaryDirectory() as path:
            temp = Path(path)
            for f in ("inputs.json", "natural_answer_tokens.csv"):
                (temp / f).write_bytes((OUT / f).read_bytes())
            data, summary = collect(temp)
            self.assertEqual(len(data), 1920)
            self.assertEqual(
                [s["right"] for s in summary],
                [44, 51, 77, 98, 120, 64, 65, 93, 111, 119, 56, 67, 94, 111, 120],
            )
            self.assertEqual(
                len({(r["id"], r["depth"], r["budget"]) for r in data}), 1920
            )
            for f in ("summary.csv", "per_question.csv"):
                self.assertEqual((temp / f).read_bytes(), (OUT / f).read_bytes())


if __name__ == "__main__":
    unittest.main()
