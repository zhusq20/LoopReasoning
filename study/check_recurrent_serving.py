"""Replay the inputs actually verified, including forced misses and recycled slots."""


def check(build, workload, head=None):
    def instrument(arm, size):
        captured = []
        if head is None:
            return build(arm, size), captured

        # The final callback sees the static logit tensor in the captured graph.
        # Retaining it is confined to this check and never enters the timed server.
        def hook(module, inputs, value):
            captured[:] = [value]

        with head.register_forward_hook(hook):
            server = build(arm, size)
        return server, captured

    results = {}
    for base, arm in (("full", "spec"), ("shared", "joint")):
        spec, scores = instrument(arm, 2)

        def admit(server, row, item):
            return server.admit(row, workload.prompts[item], item)

        items = workload.tune[:2]
        inputs = [admit(spec, row, item) for row, item in enumerate(items)]
        records = [[], []]
        top_choices = [[], []]
        forced = hits = misses = 0
        for tick in range(210):
            valid = spec.ready.tolist()
            if tick % 7 == 3 and valid[0]:
                # A real token ID, chosen to force a miss without changing the verifier input.
                spec.guess[0] = 1
                forced += 1
            guesses = spec.guess.tolist()
            picked, match = spec.replay()
            for row, token in enumerate(picked):
                if token < 0:
                    assert not valid[row]
                    continue
                assert valid[row] and match[row] == int(token == guesses[row])
                if len(records[row]) >= 45:
                    continue
                hits += match[row]
                misses += 1 - match[row]
                if scores:
                    top = scores[0][row, -1].topk(2)
                    top_choices[row].append((top.indices.tolist(), top.values.tolist()))
                    assert (
                        top_choices[row][-1][0][0] == token
                        or top.values[0] == top.values[1]
                    )
                records[row].append((items[row], inputs[row], token))
                inputs[row] = token
                if len(records[row]) == 15 + 7 * row:
                    items[row] = workload.tune[row + 2]
                    inputs[row] = admit(spec, row, items[row])
            if min(map(len, records)) >= 45:
                break
        assert all(len(words) == 45 for words in records) and forced and hits and misses
        del spec, scores
        # An independent full-depth decoder consumes the same prefixes with the
        # same projection batch dimension as the two-lane verification kernels.
        ref, scores = instrument(base, 4)
        near_choices = []
        current = [None, None]
        matched = 0
        for index, pair in enumerate(zip(*records, strict=True)):
            for row, (item, token, _) in enumerate(pair):
                if item != current[row]:
                    assert admit(ref, row, item) == token
                    current[row] = item
                ref.tokens[row] = token
            predicted, _ = ref.replay()
            if scores:
                for row, (item, _, chosen) in enumerate(pair):
                    if predicted[row] != chosen:
                        logits = scores[0][row, -1]
                        ids, values = top_choices[row][index]
                        near_choices.append(
                            dict(
                                item=item,
                                step=index,
                                picked=chosen,
                                reference=predicted[row],
                                speculative_top2_ids=ids,
                                speculative_top2_scores=values,
                                reference_margin=float(
                                    logits[predicted[row]] - logits[chosen]
                                ),
                            )
                        )
            matched += sum(predicted[r] == rr[2] for r, rr in enumerate(pair))
        assert matched >= 86, (arm, matched)
        results[arm] = dict(
            verified=90,
            equal=matched,
            hits=hits,
            misses=misses,
            forced_guesses=forced,
            slot_replacements=2,
        )
        if head is not None:
            results[arm]["disagreements"] = near_choices
        del ref, scores
    return results
