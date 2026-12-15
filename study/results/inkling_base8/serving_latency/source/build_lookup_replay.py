"""Rebuild the public Think Fast D.25 format and create matched controls on the prior mappings."""

import argparse
import gzip
import hashlib
import json
import random
import re
from pathlib import Path
from urllib.request import urlopen

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/lookup_replay"
PAPER = "https://arxiv.org/html/2606.07157v4"
DOMAINS = [
    "Mineral",
    "Color",
    "Kingdom",
    "Tree",
    "Bird",
    "Currency",
    "Flower",
    "Star",
    "Island",
    "Gem",
]
OLD = [
    "mineral",
    "color",
    "city",
    "tree",
    "bird",
    "currency",
    "flower",
    "star",
    "island",
    "gem",
]
# City stays City in the diagnostic comparisons. The new problems include Kingdom as in D.25.
LABEL = dict(zip(OLD, DOMAINS)) | {"name": "Person", "city": "City"}


def template(path):
    raw = path.read_bytes() if path else urlopen(PAPER, timeout=45).read()
    example = BeautifulSoup(raw, "html.parser").find(id="A4.SS25").select("span.ltx_p")
    assert len(example) == 10

    def text(n):
        return " ".join(example[n].get_text(" ", strip=True).split())

    system = text(1).removeprefix("System prompt: ")
    intro = text(2).removeprefix("User prompt: ")
    question = (
        text(6)
        .replace("Victor", "{start}")
        .replace("Person -> Color -> Mineral -> Kingdom", "{path}")
    )
    assert "{path}" in question and "{start}" in question
    return system, intro, question, text(8)


def render(names, tables, chain, options, fmt):
    system, intro, question, outro = fmt
    parts = [intro]
    for a, b, t in zip(names[:-1], names[1:], tables, strict=True):
        title = "Favorite Color" if (a, b) == ("Person", "Color") else b
        parts.append(f"=== {a} -> {title} ===\n" + "\n".join(f"{u}: {v}" for u, v in t))
    parts.extend(
        [
            question.format(start=chain[0], path=" -> ".join(names)),
            "\n".join(f"{c}. {v}" for c, v in zip("ABCDE", options, strict=True)),
            outro,
        ]
    )
    return [
        dict(role="system", content=system),
        dict(role="user", content="\n\n".join(parts)),
    ]


def verify(row):
    # Independently reconstruct the path only from the rendered user text.
    s = row["messages"][-1]["content"]
    blocks = s.split("\n\n")
    if "=== " in s:
        maps = []
        for part in blocks[1:-3]:
            entries = part.split("\n", 1)[1]
            if ", " in entries:
                maps.append(dict(pair.split(" -> ") for pair in entries.split(", ")))
            else:
                maps.append(dict(line.split(": ") for line in entries.splitlines()))
        query, choices = blocks[-3:-1]
        value = re.search(r"starting from (\w+),", query)[1]
    else:
        lines = s.splitlines()
        maps = [
            dict(x.split(" -> ") for x in line.split(": ")[1].split(", "))
            for line in lines[: row["hop"]]
        ]
        value = lines[row["hop"]].split()[-1][:-1]
        choices = "\n".join(lines[-6:-1])
    assert len(maps) == row["hop"] and value == row["chain"][0]
    previous = None
    for m, expected in zip(maps, row["chain"][1:], strict=True):
        assert len(m) == len(set(m.values())) == row["width"]
        assert previous is None or previous == set(m)
        previous = set(m.values())
        value = m[value]
        assert value == expected
    opts = [x.split(". ")[1] for x in choices.splitlines()]
    assert (
        len(opts) == len(set(opts)) == 5
        and set(opts) <= previous
        and opts.index(value) == row["gold"]
    )


def legacy(fmt):
    for line in (ROOT / "data/fictional1000.jsonl").read_text().splitlines():
        r = json.loads(line)
        k = r["k"]
        tables = []
        names = ["Person"]
        for t in r["prompt"].splitlines()[:k]:
            desc, entries = t.split(": ")
            tables.append([a.split(" -> ") for a in entries.split(", ")])
            names.append(LABEL[desc.split(" to ")[1]])
        old = r["prompt"].removesuffix("\nAnswer:") + "\nReply with the letter only."
        for arm, msg in [
            ("legacy", [dict(role="user", content=old)]),
            ("layout", render(names, tables, r["chain"], r["options"], fmt)),
        ]:
            yield dict(
                id=f"{arm}-{r['id']}",
                pair=r["id"],
                arm=arm,
                hop=k,
                gold=r["gold"],
                width=5,
                chain=r["chain"],
                messages=msg,
            )


def write(suite, items):
    OUT.mkdir(exist_ok=True)
    dest = OUT / f"{suite}.jsonl.gz"
    seen = set()
    with gzip.GzipFile(filename=str(dest) + ".tmp", mode="wb", mtime=0) as out:
        for row in items:
            verify(row)
            assert row["id"] not in seen
            seen.add(row["id"])
            out.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
    tmp = Path(str(dest) + ".tmp")
    if dest.exists() and dest.read_bytes() != tmp.read_bytes():
        raise RuntimeError(f"Refusing to replace different inputs in {dest}")
    tmp.replace(dest)
    print(suite, len(seen), hashlib.sha256(dest.read_bytes()).hexdigest())


# Independently curated lexicons, not the authors' withheld pools. Use a variety of initial and final sounds.
PERSON = """Eve Zach Troy Ivy Xander Derek Gina Tom Victor Alice
Bella Omar Quentin Patrick Oscar Hannah Grace Julian Leon Helen
Jade Peter Sam Zoe Sarah Rose Fiona Daniel Ken Maya
Adam Bob Ethan Jenny Harry Aria David Rachel Caleb Mia
Leah James Chloe Kate Chris Frank Wendy Isaac Nina Luke""".split()
COLOR = """Plum Violet Mauve Celadon Fuchsia Scarlet Ecru Amaranth Sage Chartreuse
Silver Orange Carmine Indigo Red Amber Purple Blue Green Yellow
Black White Mint Turquoise Rust Navy Maroon Brown Ruby Lilac
Peach Lavender Gray Bronze Crimson Cyan Pearl Tan Teal Ivory
Gold Pink Copper Beige Olive Saffron Cobalt Coral Azure Magenta""".split()
ROOTS = """Alder Ash Bell Black Brin Cal Cor Dusk Day Del Dove Dun Eld Elen Ember Ever Fair Fal Fen Fern Flint Frost Glen Gold Green Grey Hal Hart Hazel High Hill Hol Iron Iv Jar Jun Ken Kest Kir Lake Lark Lor Low Lys Mal Mar Mist Moon Mor Moss North Oak Or Per Pine Quill Rain Red River Rose Rowan Rune Salt Shade Silver Sky Snow South Star Stone Sun Thorn Tide Vale Ver West White Wild Willow Wind Wolf Wood Wren Yew Zan Zeph""".split()
ENDS = {
    "Mineral": "ite ore rock stone spar crystal thorn dust vine line shale glass anite oxide sand tite enite onyx wax orex",
    "Kingdom": "mere hold land wold gard haven march fall vale watch stead ton crest field dor mark dale dria haven shire",
    "Tree": "pine fir bark wood ash cedar leaf palm elm thorn oak branch alder willow stem vine crown spruce grove root",
    "Bird": "finch bird wing lark falcon hawk dove owl crest tail kite jay plume bill beak robin feather wren crane swan",
    "Currency": "coin penny mark crest stamp crown ling dollar note token piece pound bit cent mint gold silver bond cash franc",
    "Flower": "blossom bloom leaf bell lily rose orchid daisy tulip petal bud heart berry fern poppy violet mist star vine seed",
    "Star": "aris ax os ion ara is or us on anor ius eron alis um iel aur ora aster ena an",
    "Island": "cove isle bay reef shore coast sand cape port haven rock isletta point beach wave cay cliff lake sound islet",
    "Gem": "ite opal pearl sile prism gleam light glint flame jade shard glass agate ruby tear gold spark stone ice glow",
    "City": "ton ville port bury ham dale hood ford stead field bridge gate stead burg crest falls haven mont shore vale",
}


def lexicons(ends=ENDS):
    rng = random.Random(877041)
    pools = {"Person": PERSON, "Color": COLOR}
    used = set(PERSON + COLOR)
    for label, suffix in ends.items():
        words = []
        for prefix in rng.sample(ROOTS, 50):
            allowed = [
                prefix + s
                for s in suffix.split()
                if prefix + s not in used and prefix.lower() != s
            ]
            w = rng.choice(allowed)
            used.add(w)
            words.append(w)
        pools[label] = words
    assert len(used) == 50 * len(pools)
    return pools


def remap(fmt):
    pools = lexicons()
    for r in legacy(fmt):
        if r["arm"] != "layout" or r["hop"] not in [3, 4, 6]:
            continue
        rng = random.Random(421109 + r["pair"])
        parts = r["messages"][-1]["content"].split("\n\n")
        names = ["Person"]
        tables = []
        for s in parts[1:-3]:
            names.append(
                s.splitlines()[0]
                .split(" -> ")[-1]
                .removesuffix(" ===")
                .removeprefix("Favorite ")
            )
            tables.append([x.split(": ") for x in s.splitlines()[1:]])
        options = [x.split(". ")[1] for x in parts[-2].splitlines()]
        ids = [sorted(a for a, b in t) for t in tables] + [sorted(options)]
        words = [rng.sample(pools[n], 50) for n in names]
        rename = [
            dict(zip(a, b[:5], strict=True)) for a, b in zip(ids, words, strict=True)
        ]
        mapped = [
            [(rename[j][u], rename[j + 1][v]) for u, v in t]
            for j, t in enumerate(tables)
        ]
        chain = [f[c] for c, f in zip(r["chain"], rename, strict=True)]
        choices = [rename[-1][c] for c in options]
        expanded = []
        for i, t in enumerate(mapped):
            # Preserve relative order of the five original rows, add 45 unused edges bijectively.
            rest = list(
                zip(rng.sample(words[i][5:], 45), rng.sample(words[i + 1][5:], 45))
            )
            keep = set(rng.sample(range(50), 5))
            original = iter(t)
            expanded.append(
                [next(original) if j in keep else rest.pop() for j in range(50)]
            )
        for arm, rows in [("names", mapped), ("expanded", expanded)]:
            yield dict(
                r,
                id=f"{arm}-{r['pair']}",
                arm=arm,
                chain=chain,
                width=len(rows[0]),
                messages=render(names, rows, chain, choices, fmt),
            )


def fresh(fmt, per_hop=500, *, twelve=False):
    # The 12-hop extrapolation adds two distinct domains, keeping all original pools.
    ends = (
        ENDS
        | {
            "River": "water run creek river brook stream flow bend brooklet ford rapids falls spring wave wash bank fen flood burn streamlet"
        }
        if twelve
        else ENDS
    )
    domains = DOMAINS + ["City", "River"] if twelve else DOMAINS
    pools = lexicons(ends)
    for k in [12] if twelve else range(1, 11):
        for trial in range(per_hop):
            seed = 768113000 + 10000 * k + trial
            rng = random.Random(seed)
            names = ["Person"] + rng.sample(domains, k)
            chain = [rng.choice(pools["Person"])]
            tables = []
            for a, b in zip(names[:-1], names[1:], strict=True):
                edges = list(zip(rng.sample(pools[a], 50), rng.sample(pools[b], 50)))
                chain.append(dict(edges)[chain[-1]])
                tables.append(edges)
            options = rng.sample([x for x in pools[names[-1]] if x != chain[-1]], 4)
            gold = rng.randrange(5)
            options.insert(gold, chain[-1])
            yield dict(
                id=f"new-{k:02d}-{trial:04d}",
                arm="new",
                hop=k,
                gold=gold,
                seed=seed,
                width=50,
                chain=chain,
                messages=render(names, tables, chain, options, fmt),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--paper", type=Path)
    p.add_argument(
        "--twelve", action="store_true", help="Generate only the 12-hop supplement"
    )
    args = p.parse_args()
    fmt = template(args.paper)
    if args.twelve:
        write("twelve", fresh(fmt, twelve=True))
        raise SystemExit
    write("paired", legacy(fmt))
    write("diagnosis", remap(fmt))
    write("fresh", fresh(fmt))
