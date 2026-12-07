"""Time an always-full request queue, including replacement prefills."""

import time

import torch

from kv_rounds import score, stop_reason


def window(server, workload, order, memory, cap, *, min_seconds, min_ticks,
           min_completions, collect_answers=False, profile=False):
    b = server.engine.b
    serial, words = [-1] * b, [[] for _ in range(b)]
    next_serial = 0
    cohort = {}
    timings = dict(prefill_seconds=0.0, replay_seconds=0.0)
    decode_gpu_seconds = 0.0
    if profile:
        event_start, event_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    timing = False

    def complete(seq, output, reason, finished):
        item = order[seq % len(order)]
        finished.append((seq, item, output, reason))
        if collect_answers and seq < len(order):
            cohort[seq] = (item, output, reason)

    def refill(row, finished):
        nonlocal next_serial
        while True:
            seq = next_serial
            next_serial += 1
            item = order[seq % len(order)]
            if timing and profile:
                start = time.perf_counter()
            token = server.admit(row, workload.prompts[item], item)
            if timing and profile:
                torch.cuda.synchronize()
                timings["prefill_seconds"] += time.perf_counter() - start
            serial[row], words[row] = seq, [token]
            reason = stop_reason(workload.tk, words[row], workload.eos)
            if not reason and cap > 1:
                return
            complete(seq, words[row], reason or "limit", finished)

    def tick(finished):
        nonlocal decode_gpu_seconds
        if timing and profile:
            start = time.perf_counter()
            event_start.record()
            server.graph.replay()
            event_end.record()
            values = server.output.tolist()
            tokens, hits = values if server.speculate else (values, None)
            decode_gpu_seconds += event_start.elapsed_time(event_end) / 1000
        else:
            tokens, hits = server.replay()
        if timing and profile:
            timings["replay_seconds"] += time.perf_counter() - start
        count = accepted = repairs = 0
        for row, token in enumerate(tokens):
            if token < 0:
                repairs += 1
                continue
            count += 1
            if hits is not None:
                accepted += hits[row]
            words[row].append(token)
            reason = stop_reason(workload.tk, words[row], workload.eos)
            if reason or len(words[row]) == cap:
                complete(serial[row], words[row], reason or "limit", finished)
                refill(row, finished)
        return count, accepted, repairs

    for row in range(b):
        refill(row, [])
    initial_end = next_serial
    while min(serial) < initial_end:
        tick([])
    memory.sample()
    start_slots = list(zip(serial, map(len, words)))
    first_arrival = next_serial
    ticks = generated = accepted = repairs = 0
    finished = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    timing = True
    while (ticks < min_ticks or len(finished) < min_completions
           or time.perf_counter() - start < min_seconds):
        count, hits, repair = tick(finished)
        ticks += 1
        generated += count
        accepted += hits
        repairs += repair
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    timing = False
    memory.sample()
    end_slots = list(zip(serial, map(len, words)))
    next_arrival = next_serial
    emitted = generated + next_arrival - first_arrival
    assert len(finished) == next_arrival - first_arrival
    assert emitted == (sum(len(s[2]) for s in finished)
                       + sum(x[1] for x in end_slots) - sum(x[1] for x in start_slots))
    assert generated + repairs == ticks * b
    result = dict(seconds=seconds, tokens=emitted, requests=len(finished), ticks=ticks,
                  first_arrival=first_arrival, next_arrival=next_arrival,
                  start_slots=start_slots, end_slots=end_slots,
                  proposed=generated if server.speculate else 0,
                  accepted=accepted, repair_row_ticks=repairs,
                  completions=[dict(serial=s, item=i, length=len(w), reason=r)
                               for s, i, w, r in finished],
                  requested_min_seconds=min_seconds, requested_min_ticks=min_ticks,
                  requested_min_completions=min_completions)
    if profile:
        result["timing"] = dict(**timings, scheduler_seconds=seconds - sum(timings.values()))
        result["decode_gpu_seconds"] = decode_gpu_seconds
    if collect_answers:
        while len(cohort) < len(order):
            tick([])
        answers = []
        for seq in range(len(order)):
            item, output, reason = cohort[seq]
            assert item == order[seq]
            answer = score(workload.tk.decode(output, skip_special_tokens=False), reason)
            answers.append(dict(item=item, tokens=output, reason=reason,
                                answer=answer, correct=answer == workload.gold[item]))
        result["answers"] = answers
    return result
