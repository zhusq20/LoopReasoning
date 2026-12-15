"""Single-candidate scheduling with full-depth verification and a bounded live prefix."""

from math import ceil


def decode_wavefront(engine, first, depth, draft_depth, limit, stop, forced=None):
    """Engine positions are zero-based after prefill. Only verified outputs reach stop().

    When replaying a reference, record the actual predictions but commit the supplied
    tokens. A speculative suffix survives only if its first token matches that input.
    """
    if not 0 < draft_depth < depth or limit < 1:
        raise ValueError("Expected 0 < draft depth < target depth and a positive limit")
    output = [first if forced is None else forced[0]]
    predictions = []
    steps = accepted = proposed = peak = 0
    reason = stop(output)
    live, rounds, inputs = [], [], []
    while len(output) < limit and not reason:
        pos = len(output) - 1
        if not live:
            live.append(engine.start(output[-1], pos))
            rounds.append(0)
            inputs.append(output[-1])
        positions = list(range(pos, pos + len(live)))
        # Advance to the next draft or final readout, whichever comes first.
        span = depth - rounds[0]
        if rounds[-1] < draft_depth:
            span = min(span, draft_depth - rounds[-1])
        peak = max(peak, len(live))
        live = engine.advance(live, rounds, positions, span)
        steps += span
        rounds = [r + span for r in rounds]
        if rounds[0] == depth:
            verdict = engine.top(live[0], pos, shallow=False)
            predictions.append(verdict)
            next_input = verdict if forced is None else forced[len(output)]
            if len(inputs) > 1:
                proposed += 1
                accepted += int(verdict == inputs[1])
            output.append(next_input)
            keep = len(inputs) > 1 and inputs[1] == next_input
            if not keep:
                engine.rollback(pos + 1)
            live, rounds, inputs = (
                x[1:] if keep else [] for x in (live, rounds, inputs)
            )
            reason = stop(output)
            if reason or len(output) == limit:
                break
        if live and rounds[-1] == draft_depth:
            tail = len(output) - 1 + len(live) - 1
            # The last processed input still needs its shallow coda KV for future
            # reads. Only launch a child if another verifier position remains.
            guess = engine.top(live[-1], tail, shallow=True)
            if tail + 1 < limit - 1:
                live.append(engine.start(guess, tail + 1))
                rounds.append(0)
                inputs.append(guess)
        assert len(live) <= ceil(depth / draft_depth)
    assert (len(output) - 1) * draft_depth <= steps
    return dict(
        tokens=output,
        predictions=predictions,
        reason=reason or "limit",
        accepted=accepted,
        proposed=proposed,
        decode_loop_steps=steps,
        peak_live=peak,
    )
