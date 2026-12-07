"""Replay continuous admission at the concurrency selected on a separate GSM8K queue."""

import time

import torch

from kv_rounds import score, stop_reason


def saturated_window(
    server,
    workload,
    order,
    memory,
    cap,
    *,
    min_ticks=256,
    min_completions=16,
    collect_answers=False,
):
    b = server.engine.b
    serial = [-1] * b
    words = [[] for _ in range(b)]
    next_serial = 0
    cohort = {}

    def complete(seq, item, output, reason, finished):
        finished.append((seq, item, output, reason))
        if collect_answers and seq < len(order):
            cohort[seq] = (item, output, reason)

    def refill(row, finished):
        nonlocal next_serial
        while True:
            seq = next_serial
            next_serial += 1
            item = order[seq % len(order)]
            token = server.admit(row, workload.prompts[item], item)
            serial[row], words[row] = seq, [token]
            reason = stop_reason(workload.tk, words[row], workload.eos)
            if not reason:
                return
            complete(seq, item, words[row], reason, finished)

    def tick(finished):
        tokens, hits = server.replay()
        count = accepted = 0
        for row, token in enumerate(tokens):
            if token < 0:
                continue
            count += 1
            if hits is not None:
                accepted += hits[row]
            words[row].append(token)
            reason = stop_reason(workload.tk, words[row], workload.eos)
            if reason or len(words[row]) == cap:
                seq = serial[row]
                complete(
                    seq,
                    order[seq % len(order)],
                    words[row],
                    reason or "limit",
                    finished,
                )
                refill(row, finished)
        return count, accepted

    for row in range(b):
        refill(row, [])
    initial_end = next_serial
    while min(serial) < initial_end:
        tick([])
    memory.sample()
    start_slots = list(zip(serial, map(len, words)))
    first_arrival = next_serial
    ticks = generated = accepted = 0
    finished = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    while ticks < min_ticks or len(finished) < min_completions:
        count, hits = tick(finished)
        ticks += 1
        generated += count
        accepted += hits
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    end_slots = list(zip(serial, map(len, words)))
    next_arrival = next_serial
    emitted = generated + next_arrival - first_arrival
    assert len(finished) == next_arrival - first_arrival
    assert emitted == sum(len(s[2]) for s in finished) + sum(
        x[1] for x in end_slots
    ) - sum(x[1] for x in start_slots)
    result = dict(
        seconds=seconds,
        tokens=emitted,
        requests=len(finished),
        ticks=ticks,
        first_arrival=first_arrival,
        next_arrival=next_arrival,
        start_slots=start_slots,
        end_slots=end_slots,
        proposed=generated if server.speculate else 0,
        accepted=accepted,
        completions=[
            dict(serial=s, item=i, length=len(w), reason=r) for s, i, w, r in finished
        ],
    )
    if collect_answers:
        # Finish the first full input permutation, including slow/capped answers.
        # Keep serving replacements at the same concurrency outside the timed window.
        while len(cohort) < len(order):
            tick([])
        answers = []
        for seq in range(len(order)):
            item, output, reason = cohort[seq]
            assert item == order[seq]
            answer = score(
                workload.tk.decode(output, skip_special_tokens=False), reason
            )
            answers.append(
                dict(
                    item=item,
                    tokens=output,
                    reason=reason,
                    answer=answer,
                    correct=answer == workload.gold[item],
                )
            )
        result["answers"] = answers
    return result
