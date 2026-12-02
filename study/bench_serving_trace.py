"""Open-loop HTTP streaming replay, including queue time and drain in client measurements."""

import argparse
import asyncio
import csv
import datetime
import gzip
import json
import random
import re
import time
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/inkling_serving"


def load_trace(path, profile, tokenizer, count, data):
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["profile"] == profile][:count]
    if len(rows) != count:
        raise ValueError("Insufficient trace rows")
    docs = [json.loads(s)["context"] for s in data.read_text().splitlines()]
    for r in rows:
        i, length = int(r["source_row"]), int(r["input_tokens"])
        enc = tokenizer.encode(docs[i % len(docs)], add_special_tokens=False)
        offset = i % len(enc)
        r["ids"] = (enc * (2 + length // len(enc)))[offset : offset + length]
        r["t"] = datetime.datetime.fromisoformat(r["utc"]).timestamp()
        r["output_tokens"] = int(r["output_tokens"])
    return rows


async def completion(session, url, row, due, origin):
    await asyncio.sleep(max(0, due - time.perf_counter()))
    sent = time.perf_counter()
    stamps, tokens = [], []
    error = None
    try:
        body = dict(
            model="experiment",
            prompt=row["ids"],
            max_tokens=row["output_tokens"],
            temperature=0,
            ignore_eos=True,
            return_token_ids=True,
            stream=True,
        )
        async with session.post(url + "/v1/completions", json=body) as r:
            if r.status != 200:
                raise RuntimeError((r.status, (await r.text())[:160]))
            async for line in r.content:
                if not line.startswith(b"data:") or line.startswith(b"data: [DONE]"):
                    continue
                obj = json.loads(line[5:])
                choice = obj["choices"][0]
                ids = choice.get("token_ids") or []
                if ids:
                    stamps.append((time.perf_counter() - origin, len(ids)))
                    tokens.extend(ids)
        if len(tokens) != row["output_tokens"]:
            raise ValueError(
                f"Expected {row['output_tokens']} token IDs, received {len(tokens)}"
            )
    except (
        aiohttp.ClientError,
        asyncio.TimeoutError,
        RuntimeError,
        ValueError,
        KeyError,
    ) as exc:
        error = repr(exc)
    end = time.perf_counter() - origin
    return dict(
        source_row=int(row["source_row"]),
        arrival=due - origin,
        sent=sent - origin,
        end=end,
        expected_output=row["output_tokens"],
        input_tokens=len(row["ids"]),
        tokens=tokens,
        stamps=stamps,
        error=error,
    )


async def metrics(s, url):
    async with s.get(url + "/metrics") as r:
        r.raise_for_status()
        return await r.text()


def gauge(text, name):
    match = re.search(r"^vllm:" + name + r"\{[^\n]*?\} (\S+)", text, re.M)
    if not match:
        raise ValueError("Missing metric " + name)
    return float(match[1])


async def replay(session, url, rows, rate, profile, repeat):
    start_metrics = await metrics(session, url)
    stop = asyncio.Event()
    samples = []

    async def monitor():
        while not stop.is_set():
            m = await metrics(session, url)
            samples.append(
                [
                    time.perf_counter() - origin,
                    gauge(m, "num_requests_running"),
                    gauge(m, "kv_cache_usage_perc"),
                ]
            )
            try:
                await asyncio.wait_for(stop.wait(), 0.12)
            except asyncio.TimeoutError:
                pass

    offsets = [
        (r["t"] - rows[0]["t"])
        / (rows[-1]["t"] - rows[0]["t"])
        * (len(rows) - 1)
        / rate
        for r in rows
    ]
    origin = time.perf_counter()
    watching = asyncio.create_task(monitor())
    try:
        result = await asyncio.gather(
            *(
                completion(session, url, r, origin + d, origin)
                for r, d in zip(rows, offsets)
            )
        )
    finally:
        stop.set()
        await watching
    seconds = max(r["end"] for r in result)
    end_metrics = await metrics(session, url)
    for r in result:
        r["ttft"] = r["stamps"][0][0] - r["arrival"] if r["stamps"] else None
        r["tpot"] = (
            (r["stamps"][-1][0] - r["stamps"][0][0]) / (len(r["tokens"]) - 1)
            if len(r["tokens"]) > 1
            else None
        )
        r["pass"] = bool(
            r["error"] is None
            and r["ttft"] <= (1 if profile == "short" else 3)
            and r["tpot"] <= 0.100
        )
    return dict(
        profile=profile,
        rate=rate,
        repeat=repeat,
        requests=result,
        seconds=seconds,
        preemptions=gauge(end_metrics, "num_preemptions_total")
        - gauge(start_metrics, "num_preemptions_total"),
        samples=samples,
        passed=sum(r["pass"] for r in result),
        count=len(rows),
    )


async def main(a):
    url = f"http://127.0.0.1:{a.port}"
    tk = AutoTokenizer.from_pretrained(a.weights)
    traces = {k: load_trace(a.trace, k, tk, a.count, a.docs) for k in a.profiles}
    base = a.out / a.name
    base.mkdir(parents=True, exist_ok=True)
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0, force_close=True),
        timeout=aiohttp.ClientTimeout(total=180),
    ) as session:
        m = await metrics(session, url)
        (base / "cache-metric.txt").write_text(
            next(
                line
                for line in m.splitlines()
                if line.startswith("vllm:cache_config_info{")
            )
            + "\n"
        )
        # Warm short and long prefill, cached decode, and distinct concurrent batch sizes.
        for rows in traces.values():
            now = time.perf_counter()
            warm = await asyncio.gather(
                *(completion(session, url, r, now, now) for r in rows[:12])
            )
            if any(r["error"] for r in warm):
                raise RuntimeError([r["error"] for r in warm if r["error"]][:2])
        for rep in range(a.repeats):
            work = [
                (k, v)
                for k in a.profiles
                for v in (a.short_rates if k == "short" else a.long_rates)
            ]
            random.Random(912 + rep).shuffle(work)
            for k, rate in work:
                dest = base / f"{k}-{rate:g}-{rep}-{a.count}.json.gz"
                if dest.exists():
                    continue
                result = await replay(session, url, traces[k], rate, k, rep)
                tmp = dest.with_suffix(".tmp")
                with gzip.open(tmp, "wt") as f:
                    json.dump(result, f, separators=(",", ":"))
                tmp.replace(dest)
                print(
                    a.name,
                    k,
                    rate,
                    rep,
                    result["passed"],
                    "/",
                    a.count,
                    round(result["seconds"], 2),
                    result["preemptions"],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--docs", type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument(
        "--profiles", nargs="+", default=["short", "long"], choices=["short", "long"]
    )
    p.add_argument("--short-rates", type=float, nargs="+", default=[8, 16, 32, 64])
    p.add_argument("--long-rates", type=float, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--count", type=int, default=192)
    p.add_argument("--out", type=Path, default=OUT / "replay")
    p.add_argument("--trace", type=Path, default=OUT / "azure_trace.csv")
    asyncio.run(main(p.parse_args()))
