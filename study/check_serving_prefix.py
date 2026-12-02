"""Measure warm isolated HTTP requests, or audit an eager validation server."""

import argparse
import asyncio
import gzip
import json
import time
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer
from bench_serving_trace import completion


async def main(a):
    url = f"http://127.0.0.1:{a.port}"
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=90)
    ) as session:
        if a.marker is not None:
            prompt = [421, 990, 331, 87, 663, 178, 45, 112, 991, 781]
            log = a.marker.with_suffix(".jsonl")
            if log.exists():
                raise FileExistsError(log)
            with a.marker.open("x"):
                try:
                    body = dict(
                        model="experiment",
                        prompt=prompt,
                        max_tokens=8,
                        temperature=0,
                        ignore_eos=True,
                        return_token_ids=True,
                    )
                    async with session.post(
                        url + "/v1/completions", json=body
                    ) as response:
                        response.raise_for_status()
                        result = await response.json()
                finally:
                    a.marker.unlink()
            records = [json.loads(line) for line in log.read_text().splitlines()]
            assert len(records) == 392
            for step in range(8):
                group = records[49 * step : 49 * (step + 1)]
                assert [r["tag"] for r in group[:-1]] == list(range(48))
                assert group[-1]["kind"] == "logits"
            print(result["choices"][0]["token_ids"])
        else:
            tk = AutoTokenizer.from_pretrained(a.weights)
            doc = json.loads(a.docs.read_text().splitlines()[0])["context"]
            ids = tk.encode(doc, add_special_tokens=False)
            records = []
            for rep in range(-2, 10):
                for width in (256, 2048) if rep % 2 else (2048, 256):
                    row = dict(source_row=0, ids=ids[:width], output_tokens=33)
                    assert len(row["ids"]) == width
                    now = time.perf_counter()
                    result = await completion(session, url, row, now, now)
                    assert result["error"] is None
                    if rep >= 0:
                        records.append(dict(repetition=rep, **result))
        with gzip.open(a.out, "wt") as f:
            json.dump(records, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--marker", type=Path, help="Marker path shared with an eager audit server"
    )
    p.add_argument("--weights", type=Path)
    p.add_argument("--docs", type=Path)
    asyncio.run(main(p.parse_args()))
