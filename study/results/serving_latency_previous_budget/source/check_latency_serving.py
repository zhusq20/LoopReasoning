"""CPU timing checks with known prefill, decode, repair and replacement costs."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from latency_serving import window


class Clock:
    now = 0.0
    def __call__(self):
        return self.now
    def advance(self, seconds):
        self.now += seconds


class Server:
    def __init__(self, b, clock, spec=False):
        self.engine = SimpleNamespace(b=b)
        self.clock, self.speculate = clock, spec
        self.ready = [False] * b
    def admit(self, row, prompt, item):
        self.clock.advance(2)
        self.ready[row] = False
        return item
    def replay(self):
        self.clock.advance(1)
        tokens = [1 if not self.speculate or r else -1 for r in self.ready]
        self.ready = [not r for r in self.ready]
        return tokens, [0] * self.engine.b if self.speculate else None


def workload():
    return SimpleNamespace(prompts={i: [i] for i in range(20)}, eos=set(),
        tk=SimpleNamespace(decode=lambda *a, **k: "The answer is 1. "),
        gold={i: "1" for i in range(20)})


class Checks(unittest.TestCase):
    def run_window(self, b, n, spec=False, stop=lambda *a: None, **kwargs):
        clock = Clock()
        with patch("latency_serving.torch.cuda.synchronize"), patch("latency_serving.stop_reason", stop):
            return window(Server(b, clock, spec), workload(), list(range(10)), list(range(10,20)),
                          SimpleNamespace(sample=lambda: None), 3, cohort_size=n,
                          min_seconds=kwargs.get("seconds",0), min_ticks=kwargs.get("ticks",1), clock=clock)

    def test_prefill_queue_and_batch_delivery(self):
        r = self.run_window(2,2)
        self.assertEqual([x["ttft_seconds"] for x in r["answers"]], [2,4])
        self.assertEqual([x["latency_seconds"] for x in r["answers"]], [6,6])
        self.assertEqual([x["tpot_seconds"] for x in r["answers"]], [2,1])
        self.assertEqual(r["seconds"],12)
        self.assertEqual(r["tokens"],12)

    def test_repair_time_counts_but_rejected_tokens_do_not(self):
        normal = self.run_window(1,1)
        spec = self.run_window(1,1,True)
        self.assertEqual(normal["answers"][0]["latency_seconds"],4)
        self.assertEqual(spec["answers"][0]["latency_seconds"],6)
        self.assertEqual(spec["answers"][0]["tpot_seconds"],2)
        self.assertGreater(spec["repairs"],0)
        self.assertEqual(spec["proposed"],spec["tokens"]-spec["admissions"])

    def test_cohort_not_cut_off_by_time_window(self):
        r = self.run_window(4,7,True, seconds=100)
        self.assertEqual([x["serial"] for x in r["answers"]],list(range(7)))
        self.assertGreaterEqual(r["seconds"],100)
        self.assertTrue(all(x["last"] <= r["seconds"] for x in r["answers"]))

    def test_single_token_answers_have_no_tpot(self):
        stop = lambda tk, tokens, eos: "eos" if tokens[0] % 3 == 0 else None
        r = self.run_window(3,7,stop=stop)
        singles = [a for a in r["answers"] if a["length"] == 1]
        self.assertEqual(len(singles),3)
        self.assertTrue(all(a["tpot_seconds"] is None for a in singles))
        self.assertTrue(all(a["first"] == a["last"] for a in singles))


if __name__ == "__main__":
    unittest.main()
