"""CPU checks of stream accounting, calibration selection and budget choices."""

import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from search_steady_serving import fallback, select
from serving_peak_protocol import budget_plan
from steady_serving import window


class FakeServer:
    def __init__(self, b, spec):
        self.engine = SimpleNamespace(b=b)
        self.speculate = spec
        self.ready = [False]*b
    def admit(self, row, prompt, item):
        self.ready[row] = False
        return item
    def replay(self):
        tokens = []
        for row in range(self.engine.b):
            tokens.append(1 if not self.speculate or self.ready[row] else -1)
            self.ready[row] = not self.ready[row]
        return tokens, [0]*self.engine.b if self.speculate else None


class Checks(unittest.TestCase):
    def test_stream_counts_inflight_and_prefill_and_repairs(self):
        workload = SimpleNamespace(prompts={i: [i] for i in range(3)}, eos=set(),
            tk=SimpleNamespace(decode=lambda words, **kwargs: "The answer is 1. "), gold={i: "1" for i in range(3)})
        stop = lambda tk, words, eos: "boundary" if len(words) >= words[0]+2 else None
        with patch("steady_serving.torch.cuda.synchronize"), patch("steady_serving.stop_reason", stop):
            for spec in (False, True):
                row = window(FakeServer(5, spec), workload, [0, 1, 2], SimpleNamespace(sample=lambda: None), 256,
                             min_seconds=0, min_ticks=11, min_completions=4, collect_answers=True)
                self.assertEqual(len(row["answers"]), 3)
                self.assertEqual(row["tokens"]-row["requests"]+row["repair_row_ticks"], row["ticks"]*5)
                self.assertEqual(row["proposed"], row["tokens"]-row["requests"] if spec else 0)

    def test_duration_floor(self):
        workload = SimpleNamespace(prompts={0:[0]}, eos=set(), tk=None)
        clock = iter(i*.25 for i in range(1000))
        with patch("steady_serving.torch.cuda.synchronize"), patch("steady_serving.stop_reason", lambda *args: None), patch("steady_serving.time.perf_counter", lambda: next(clock)):
            row = window(FakeServer(1, False), workload, [0], SimpleNamespace(sample=lambda:None), 3,
                         min_seconds=4, min_ticks=1, min_completions=1)
        self.assertGreaterEqual(row["seconds"],4)
        self.assertGreater(row["ticks"],1)

    def test_selection_never_uses_evaluation(self):
        work = SimpleNamespace(tune=list(range(256)), held=list(range(256,768)))
        def measure(arm, b, order, name, calibration=False):
            self.assertTrue(set(order).issubset(work.tune))
            return dict(feasible=b<=100,batch=b,peak_bytes=b*10,slot_bytes=10,
                        tokens=max(1, 1000-(b-63)**2),seconds=1)
        row = select("joint", work, measure,1000,61200)
        self.assertEqual(row["status"],"selected")
        self.assertGreater(row["batch"],48)
        self.assertLessEqual(abs(row["batch"]-63),3)

    def test_budgets_use_fixed_and_slot_costs(self):
        gib=2**30
        pilot=dict(model="test",cap=256,prompt_width=448,load_peak_bytes=4*gib,
                   probes={f"{a}-1":dict(peak_bytes=5*gib,slot_bytes=gib) for a in ("full","spec","shared","joint")})
        plan=budget_plan(pilot,dict(maximum_budget_gib=120,target_full_kv_slots=[8,32,96]))
        self.assertEqual(plan["budgets_gib"],[13,37,101])

    def test_oom_fallback_uses_only_calibration_and_smaller_batches(self):
        work=SimpleNamespace(tune=list(range(256)),held=list(range(256,768)))
        selected=dict(batch=8,calibration_tokens_s=100,finalists=[dict(batch=8,calibration_tokens_s=100),dict(batch=7,calibration_tokens_s=90)],sampled_batches=[7,8])
        def measure(arm,b,order,name):
            self.assertTrue(set(order).issubset(work.tune))
            return dict(batch=b,feasible=b<=6,tokens=100,seconds=2)
        self.assertEqual(fallback("full",selected,work,measure,61200,0)["batch"],7)
        self.assertEqual(fallback("full",selected,work,measure,61200,1)["batch"],6)
        self.assertEqual(selected["initial_selection_batch"],8)
        self.assertEqual([r["batch"] for r in selected["confirmation_failures"]],[8,7])


if __name__ == "__main__":
    unittest.main()
