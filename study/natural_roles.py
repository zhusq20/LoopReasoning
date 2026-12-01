"""Auditable surface roles for positions in an original question and a model's own continuation."""
import re
from decimal import Decimal, InvalidOperation

NUMBER = re.compile(r"(?<!\d)(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
WORD = re.compile(r"[^\W\d_]+",re.UNICODE)
MATH = set("total altogether each every per more less fewer left remaining remainder twice double triple half sum difference product times plus minus divide divided multiply multiplied subtract subtracted add added equals equal".split())
CONNECT = set("so therefore thus hence because since then first second finally next consequently".split())
UNITS = set("dollar dollars cent cents minute minutes hour hours day days week weeks month months year years mile miles meter meters centimeter centimeters kilometer kilometers pound pounds ounce ounces kilogram kilograms foot feet inch inches liter liters gallon gallons percent".split())
SPECIAL = re.compile(r"<\|[^<>]*\|>|</?think>|</?s>")
EXPLICIT = re.compile(r"(?:\b(?:the |final )?answer\s*(?:is|was|equals|=|:)\s*|####\s*|\\boxed\s*\{\s*)[$£€*\s]*$", re.I)
TAIL = re.compile(r"\s*[%$£€.!?*})\]]*\s*(?:[a-z]+(?:\s+[a-z]+){0,3}[.!?]*\s*)?$", re.I)
OPS = set("+-*/=×÷−^")
def number_value(s):
    try:
        return Decimal(s.replace(",",""))
    except InvalidOperation:
        return None


def spans(text,r,question=False):
    marks=[]
    def add(m,role,kind="text"):
        marks.append((m.start(),m.end(),role,kind))
    numbers=list(NUMBER.finditer(text))
    givens={number_value(m.group()) for m in NUMBER.finditer(r["question"])}
    for i,m in enumerate(numbers):
        v=number_value(m.group())
        kind=("final" if v==number_value(r["final"]) else "mid" if v==number_value(r["mid"])
              else "given" if v in givens else "other_number")
        left=text[:m.start()]
        if question:
            role="q_number"
        elif EXPLICIT.search(left[-90:]):
            role="asserted_number"
        elif re.search(r"(?:=|\\approx|≈)\s*[$£€]?\s*$",left[-20:]):
            role="equation_result"
        elif (i==len(numbers)-1 and r["stopped"] and
              TAIL.fullmatch(SPECIAL.sub("",text[m.end():]).strip())):
            role="closing_number"
        elif re.search(r"\d\s*[+*/×÷−-]\s*$",left[-24:]) or re.match(r"\s*[+*/×÷−=-]\s*\d",text[m.end():]):
            role="operand"
        else:
            role="other_number"
        add(m,role,kind)
    for m in WORD.finditer(text):
        w=m.group().lower()
        role=("math_word" if w in MATH else "connective" if w in CONNECT else "unit" if w in UNITS else "word")
        add(m,("q_" if question else "")+role)
    for m in SPECIAL.finditer(text):
        add(m,"format")
    marks.sort()
    return marks


def at_span(text,a,b,marks,question=False):
    s=text[a:b]
    trim=len(s)-len(s.lstrip())
    start=a+trim
    prefix="q_" if question else ""
    if not s.strip():
        return prefix+("newline" if "\n" in s else "space"),"text"
    if any(lo<=start<hi and role=="format" for lo,hi,role,_ in marks):
        return "format","text"
    for lo,hi,role,kind in marks:
        if lo<=start<hi:
            return role,kind
    if s.strip() in OPS:
        return prefix+"operator","text"
    if any(c.isdigit() for c in s):
        for lo,hi,role,kind in marks:
            if start<hi and lo<b and kind!="text":
                return role,kind
    return prefix+"punct_other","text"


def label(r,backend,bos):
    p=r["prompt_len"]
    prompt=r["prompt"]
    encoded=backend.encode(prompt,add_special_tokens=False)
    assert encoded.ids==r["ids"][:p]
    qa=prompt.index(r["question"])
    qb=qa+len(r["question"])
    qmarks=spans(r["question"],r,True)
    for j,(a,b) in enumerate(encoded.offsets):
        if j+bos==0:
            continue
        if qa<=a<b<=qb:
            role,kind=at_span(r["question"],a-qa,b-qa,qmarks,True)
        else:
            role,kind="prompt_format","text"
        yield j+bos-1,j-p,r["ids"][j],role,kind
    # Decode with preceding context so space-prefixed and byte-fallback tokens retain their true offsets.
    full=backend.decode(r["ids"],skip_special_tokens=False)
    decoded_prompt=backend.decode(r["ids"][:p],skip_special_tokens=False)
    start=0
    for x,y in zip(full,decoded_prompt):
        if x!=y:
            break
        start+=1
    output=full[start:]
    marks=spans(output,r)
    last=0
    for j in range(p,len(r["ids"])):
        prefix=backend.decode(r["ids"][:j+1],skip_special_tokens=False)
        end=min(len(full),len(prefix))
        # Byte fallback may temporarily render an incomplete UTF-8 character as U+FFFD.
        while end>start+last and prefix[end-1]!=full[end-1]:
            end-=1
        cursor=max(last,end-start)
        role,kind=at_span(output,last,cursor,marks)
        if r["ids"][j] in r["stop_ids"]:
            role,kind="stop","text"
        elif cursor==last:
            role,kind="byte_fragment","text"
        yield j+bos-1,j-p,r["ids"][j],role,kind
        last=cursor
    assert last==len(output)


def generated_number_starts(r,backend):
    """First token covering the first digit of each literal, including numbers split across tokens."""
    p=r["prompt_len"]
    text=backend.decode(r["ids"],skip_special_tokens=False)
    prompt=backend.decode(r["ids"][:p],skip_special_tokens=False)
    start=next((i for i,(a,b) in enumerate(zip(text,prompt)) if a!=b),min(len(text),len(prompt)))
    output=text[start:]
    numbers=iter(NUMBER.finditer(output))
    m=next(numbers,None)
    for j in range(p,len(r["ids"])):
        prefix=backend.decode(r["ids"][:j+1],skip_special_tokens=False)
        end=min(len(text),len(prefix))
        while end>start and prefix[end-1]!=text[end-1]:
            end-=1
        while m is not None and m.start()<end-start:
            yield j-p,m.group(),output[max(0,m.start()-50):m.start()],output[m.end():m.end()+25]
            m=next(numbers,None)


def output_stages(r):
    """Track explicit reasoning/final delimiters, keeping base-model continuations intact."""
    marker=re.compile(r"<\|content_thinking\|>|<\|content_text\|>|<think>|</think>|<\|message_user\|>|<\|im_start\|>user")
    def apply(state,text):
        for m in marker.finditer(text):
            t=m.group()
            state=("thinking" if t in ("<think>","<|content_thinking|>") else
                   "new_user" if "user" in t else "response")
        return state
    state=apply("response",r["prompt"])
    for piece in r["pieces"]:
        state=apply(state,piece)
        yield state
