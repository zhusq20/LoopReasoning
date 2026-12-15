"""Character spans for annotated GSM8K solutions."""

import re

CALCULATION = re.compile(r"<<[^<>]*=\s*([^<>]+)>>")
NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?")


def reference_text(row):
    body, marker, final = row["answer"].strip().rpartition("####")
    final = final.strip()
    if not marker or not NUMBER.fullmatch(final):
        return None
    prefix = row["question"].strip() + "\nAnswer:"
    text, spans, end = prefix + " ", [], 0
    for calc in CALCULATION.finditer(body):
        text += body[end : calc.start()]
        value = re.match(
            r"\s*[$£]?([-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)", body[calc.end() :]
        )
        if value and value[1].replace(",", "") == calc[1].strip().replace(",", ""):
            spans.append(tuple(len(text) + j for j in value.span(1)))
        end = calc.end()
    if not spans:
        return None
    text = (text + body[end:]).rstrip() + "\nFinal answer: "
    return prefix, text + final, spans, [(len(text), len(text) + len(final))]
