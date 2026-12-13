"""Corpus with document / question / response for ICAE P0 (+ fact_lines for AE bias).

Mix of short (easy) and mid-length docs so local greedy digit_em can move before Vast.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


CITIES = (
    "Kyoto", "Osaka", "Nagoya", "Sapporo", "Fukuoka", "Sendai", "Kobe", "Yokohama",
    "Hiroshima", "Naha", "Kanazawa", "Matsuyama",
)
AGENTS = (
    "Haru", "Rin", "Sora", "Mei", "Kai", "Yui", "Ren", "Aoi", "Nao", "Kou", "Mika", "Tou",
)
PRODUCTS = (
    "cedar crate", "iron latch", "silk ribbon", "oak pallet", "brass seal", "linen wrap",
)


def filler_lines(n: int, seed: int) -> list[str]:
    rows = []
    for i in range(n):
        city = CITIES[(seed + i) % len(CITIES)]
        agent = AGENTS[(seed * 3 + i) % len(AGENTS)]
        product = PRODUCTS[(seed + 2 * i) % len(PRODUCTS)]
        rows.append(
            f"Log {i:03d}: agent {agent} checked a {product} at depot {city}; "
            f"status=ok batch={(seed + i) % 97}."
        )
    return rows


def place(fact: str, fillers: list[str], slot: str) -> list[str]:
    if slot == "start":
        return [fact] + fillers
    if slot == "middle":
        mid = max(1, len(fillers) // 2)
        return fillers[:mid] + [fact] + fillers[mid:]
    cut = max(0, len(fillers) - 3)
    return fillers[:cut] + [fact] + fillers[cut:]


def pack(document: str, question: str, response: str, fact_lines: list[str]) -> dict:
    prompt = (
        "<|im_start|>user\n"
        + document
        + "\n"
        + question
        + "<|im_end|>\n<|im_start|>assistant\n"
    )
    return {
        "document": document,
        "question": question,
        "response": response,
        "fact_lines": fact_lines,
        "prompt": prompt,
    }


def qa_example(idx: int, code: int, lines: int) -> dict:
    slot = ["start", "middle", "early_end"][idx % 3]
    fact = f"Record: the access code for the green locker is {code}."
    body = "\n".join(place(fact, filler_lines(lines, code), slot))
    question = "What is the access code for the green locker? Reply with only the three digits."
    return pack(body, question, f"{code}", [fact])


def recon_example(idx: int, code: int, lines: int) -> dict:
    city = CITIES[code % len(CITIES)]
    agent = AGENTS[(code // 3) % len(AGENTS)]
    product = PRODUCTS[(code // 5) % len(PRODUCTS)]
    day = (code % 28) + 1
    facts = [
        f"Record: the access code for the green locker is {code}.",
        f"Memo: lead agent {agent} sealed the {product} bound for {city}.",
        f"Note: shipment window closes on day {day}.",
    ]
    body = filler_lines(lines, code + 17)
    span = max(3, int(len(body) * 0.7))
    positions = sorted({0, span // 3, (2 * span) // 3})
    for fact, pos in zip(facts, positions):
        body.insert(min(pos, len(body)), fact)
    question = (
        "Rewrite the three buried records in order as: "
        "CODE=<digits>; AGENT=<name>; CITY=<city>; DAY=<number>."
    )
    response = f"CODE={code}; AGENT={agent}; CITY={city}; DAY={day}"
    return pack("\n".join(body), question, response, facts)


def build_rows() -> list[dict]:
    rows: list[dict] = []
    # Easy short docs (still >= ~64 tokens with ~10 log lines).
    for idx, code in enumerate(range(101, 141)):
        lines = 10 + (idx % 3)
        rows.append(qa_example(idx, code, lines))
        if idx % 2 == 0:
            rows.append(recon_example(idx, code + 400, lines + 4))
    # Mid-length (previous regime).
    for idx, code in enumerate(range(201, 261)):
        lines = 22 + (idx % 5) * 3
        rows.append(qa_example(idx + 100, code, lines))
        rows.append(recon_example(idx + 100, code + 300, lines))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.out_dir or Path(__file__).resolve().parent
    root.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    train, val = [], []
    for i, row in enumerate(rows):
        (val if i % 5 == 4 else train).append(row)
    for name, split in (("train", train), ("val", val)):
        (root / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in split) + "\n",
            encoding="utf-8",
        )
    easy = sum(1 for r in rows if r["document"].count("\n") < 20)
    print(
        json.dumps({
            "train": len(train),
            "val": len(val),
            "total": len(rows),
            "easy_approx": easy,
            "out_dir": str(root),
        }, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
