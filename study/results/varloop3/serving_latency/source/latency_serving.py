"""Joint throughput and request-latency measurement at fixed concurrency.

The client replaces a finished request immediately (zero think time). Arrival
means that replacement becomes ready, before any serialized replacement prefills.
This is a closed-loop load experiment, not an open-loop arrival-rate benchmark.
"""

import time

import torch

from kv_rounds import score, stop_reason


def window(server, workload, order, warm_order, memory, cap, *, cohort_size=128,
           min_seconds=60, min_ticks=128, clock=time.perf_counter):
    assert cap > 1 and 0 < cohort_size <= len(order)
    b = server.engine.b
    slots = [None] * b
    warm_serial = next_serial = 0
    initial_pending = set(range(b))
    measuring = False
    cohort, completions = {}, []
    counters = dict(tokens=0, requests=0, proposed=0, accepted=0, repairs=0)

    def finish(row, reason, delivered):
        state = slots[row]
        if not measuring:
            initial_pending.discard(state["warm_serial"])
            return
        output = state["tokens"]
        record = dict(serial=state["serial"], item=state["item"], length=len(output),
                      reason=reason, arrival=state["arrival"] - started,
                      first=state["times"][0] - started, last=delivered - started)
        completions.append(record)
        counters["requests"] += 1
        seq = state["serial"]
        if seq is not None and seq < cohort_size:
            cohort[seq] = dict(**record, tokens=output,
                               token_times=[t - started for t in state["times"]])

    def refill(row, arrived):
        nonlocal next_serial, warm_serial
        while True:
            if measuring:
                seq = next_serial
                next_serial += 1
                item, warm_id = order[seq % len(order)], None
            else:
                seq, warm_id = None, warm_serial
                warm_serial += 1
                item = warm_order[warm_id % len(warm_order)]
            token = server.admit(row, workload.prompts[item], item)
            delivered = clock()  # admit returns the prefill's host-visible token.
            slots[row] = dict(serial=seq, warm_serial=warm_id, item=item,
                              arrival=arrived, tokens=[token], times=[delivered])
            if measuring:
                counters["tokens"] += 1
            reason = stop_reason(workload.tk, slots[row]["tokens"], workload.eos)
            if not reason:
                return
            finish(row, reason, delivered)
            arrived = delivered

    def tick():
        tokens, hits = server.replay()  # output.tolist() synchronizes availability.
        delivered = clock()
        for row, token in enumerate(tokens):
            if token < 0:
                if measuring:
                    counters["repairs"] += 1
                continue
            state = slots[row]
            state["tokens"].append(token)
            # All rows returned by this replay are available at the same time,
            # including rows visited after another row's replacement prefill.
            state["times"].append(delivered)
            if measuring:
                counters["tokens"] += 1
                if hits is not None:
                    counters["proposed"] += 1
                    counters["accepted"] += hits[row]
            reason = stop_reason(workload.tk, state["tokens"], workload.eos)
            if reason or len(state["tokens"]) == cap:
                finish(row, reason or "limit", delivered)
                refill(row, delivered)

    for row in range(b):
        refill(row, clock())
    while initial_pending:
        tick()
    memory.sample()
    torch.cuda.synchronize()
    started = clock()
    measuring = True
    start_tokens = sum(len(s["tokens"]) for s in slots)
    ticks = 0
    while len(cohort) < cohort_size or ticks < min_ticks or clock() - started < min_seconds:
        tick()
        ticks += 1
    torch.cuda.synchronize()
    seconds = clock() - started
    measuring = False
    memory.sample()
    end_tokens = sum(len(s["tokens"]) for s in slots)
    assert counters["tokens"] == sum(r["length"] for r in completions) + end_tokens - start_tokens
    assert counters["tokens"] - next_serial + counters["repairs"] == ticks * b
    assert counters["requests"] == next_serial
    answers = []
    for seq in range(cohort_size):
        r = cohort[seq]
        assert r["item"] == order[seq]
        assert 0 <= r["arrival"] <= r["first"] <= r["last"] <= seconds
        assert len(r["tokens"]) == len(r["token_times"]) == r["length"]
        assert all(x <= y for x, y in zip(r["token_times"], r["token_times"][1:]))
        text = workload.tk.decode(r["tokens"], skip_special_tokens=False)
        answer = score(text, r["reason"])
        r.update(answer=answer, correct=answer == workload.gold[r["item"]],
                 ttft_seconds=r["first"] - r["arrival"],
                 latency_seconds=r["last"] - r["arrival"],
                 tpot_seconds=((r["last"] - r["first"]) / (r["length"] - 1)
                               if r["length"] > 1 else None))
        answers.append(r)
    return dict(seconds=seconds, **counters, ticks=ticks, admissions=next_serial,
                start_tokens=start_tokens, end_tokens=end_tokens,
                completions=completions, answers=answers, cohort_size=cohort_size,
                min_seconds=min_seconds, min_ticks=min_ticks)
