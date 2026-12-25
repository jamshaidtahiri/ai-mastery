# ---- C1: data
GL = get("course-glossary.json"); E = {g["id"]: g for g in GL}
LK = get("course-links.json"); gold = [tuple(x) for x in LK["links"]]; LAB = LK["mentions"]
print(len(GL), "glossary entries;", len(gold), "links the lessons make;", len(LAB), "hand-labelled mentions")
# ---- C2: find mentions with a dictionary
from collections import defaultdict
alias = defaultdict(set)
for g in GL:
    forms = [g["name"]] + [a.strip() for a in re.split(r",|;| or ", g.get("also", "") or "") if a.strip()]
    for f in forms:
        f = re.sub(r"\s*\(.*?\)", "", f).strip().lower()
        if len(f) < 2: continue
        alias[f].add(g["id"]); alias[f + "s"].add(g["id"])
keys = sorted(alias, key=len, reverse=True)                       # longest first, so "kalman filter" wins over "filter"
pat = re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(k) for k in keys) + r")(?![a-z0-9])")
def mentions(text): return [(m.start(), m.end(), m.group(1)) for m in pat.finditer(text.lower())]
t0 = time.perf_counter(); M = {d["id"]: mentions(d["text"]) for d in D}; ms = (time.perf_counter() - t0) * 1000
found = [any(m[2] == s.lower() for m in M[doc]) for doc, s, e in gold]
amb = {k: sorted(v) for k, v in alias.items() if len(v) > 1}
print(f"{len(alias)} names, {sum(map(len, M.values()))} mentions found in {ms:.0f} ms; {np.mean(found):.1%} of the lessons' own links detected")
print("missed, for example:", [g[1] for g, f in zip(gold, found) if not f][:8])
print(len(amb), "names point to more than one entry, for example:", {k: amb[k] for k in ["adapter", "offset", "error"]})
# ---- C3: link 112 ambiguous mentions
CAND = {"bias": ["bias", "inductive-bias", "sensor-bias"], "filter": ["conv-filter", "kalman-filter", "extended-kalman-filter"],
        "gain": ["information-gain", "kalman-gain"], "adapter": ["lora", "projector"]}
seen = defaultdict(list)
for w in CAND:
    for d in D:
        for m in re.finditer(r"(?<![a-z])" + w + r"(?![a-z])", d["text"].lower()): seen[w].append((d["id"], m.start()))
rows = []
for k, w, doc, lab in LAB:
    j = sum(1 for r in rows if r["w"] == w); d, p = seen[w][j]; assert d == doc
    rows.append(dict(k=k, w=w, doc=doc, p=p, gold=lab))
tf = TfIdf([d["text"] for d in D])
ent = {g["id"]: tf.vec(g["name"] + ". " + g["defn"] + " " + g["phys"]) for g in GL}       # name, definition and physical meaning
ent_short = {g["id"]: tf.vec(g["name"] + ". " + g["defn"]) for g in GL}                    # without the physical meaning, to compare
def ctx(r, width=300): t = D_by[r["doc"]]["text"]; return t[max(0, r["p"] - width): r["p"] + width]
for r in rows:
    v = tf.vec(ctx(r)); r["sims"] = {c: float(ent[c] @ v) for c in CAND[r["w"]]}; r["short"] = {c: float(ent_short[c] @ v) for c in CAND[r["w"]]}
freq = Counter(r["gold"] for r in rows if r["gold"])
def first_lesson(e): return int(re.search(r"Lesson (\d+)", E[e]["first"]).group(1))   # where the course first teaches it
def acc(pred, rs=rows): return float(np.mean([p == r["gold"] for p, r in zip(pred, rs)]))
def by_context(r, thr=0.0): s = r["sims"]; b = max(s, key=s.get); return b if s[b] >= thr else None
def longest_first(r, thr=0.1):
    before = D_by[r["doc"]]["text"].lower()[max(0, r["p"] - 20):r["p"]]; w = r["w"]
    if w == "filter" and before.endswith("extended kalman "): return "extended-kalman-filter"
    if before.endswith("kalman "): return "kalman-filter" if w == "filter" else "kalman-gain"
    if w == "gain" and before.endswith("information "): return "information-gain"
    if w == "bias" and before.endswith("inductive "): return "inductive-bias"
    return by_context(r, thr)
L58 = {"always the first": acc([CAND[r["w"]][0] for r in rows]),
       "most common": acc([max(CAND[r["w"]], key=lambda c: freq[c]) for r in rows]),
       "nearest lesson": acc([min(CAND[r["w"]], key=lambda c: abs(first_lesson(c) - int(r["doc"][1:]))) for r in rows]),
       "context, definition only": acc([max(r["short"], key=r["short"].get) for r in rows]),
       "context": acc([by_context(r) for r in rows]),
       "context, none below 0.1": acc([by_context(r, 0.1) for r in rows]),
       "longer name first, then context": acc([longest_first(r) for r in rows])}
for k, v in L58.items(): print(f"{k:<34}{v:.1%}")
print(sum(r["gold"] is None for r in rows), "of", len(rows), "mentions fit no entry")
# ---- C4: honest threshold, two halves
TH = [0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15]
half = [rows[0::2], rows[1::2]]; test = []
for a, b in [(0, 1), (1, 0)]:
    best = max(TH, key=lambda t: acc([longest_first(r, t) for r in half[a]], half[a]))
    test.append((best, acc([longest_first(r, best) for r in half[b]], half[b])))
print("threshold chosen on one half, tested on the other:", [(t, round(x, 3)) for t, x in test], "mean", round(np.mean([x for _, x in test]), 3))
# ---- C5: is-a facts from definitions, with where they came from
def isa_from(defn):
    m = re.match(r"(?:An?|The)\s+([a-z][a-z \-]+?)\s+(?:that|which|whose|for|of|in|where|with|used|made|taken|given|built|computed|run|trained|between|on|from|to)\b", defn)
    return m.group(1).strip() if m else None
FACTS = [(g["id"], "isA", isa_from(g["defn"]), "glossary") for g in GL if isa_from(g["defn"])]
print(len(FACTS), "is-a facts from", len(GL), "definitions, e.g.", FACTS[:4])
# ---- C6: is-a facts from running text, and a planted page
SENT = re.compile(r"(?:^|(?<=[.!?]\s))(?:An?|The)\s+([a-z][a-z\- ]{2,30}?)\s+is\s+(?:an?|the)\s+([a-z][a-z\- ]{2,30}?)\s+(?:that|which|whose|for|of|in|with|used|from|to)\b")
def facts_from(doc_id, text): return [(m.group(1), "isA", m.group(2), doc_id) for m in SENT.finditer(text)]
TEXT = [f for d in D for f in facts_from(d["id"], d["text"])]
print(len(TEXT), "is-a facts from the lessons' own sentences, e.g.", TEXT[:3])
planted = "Field note. A flight controller is a toy that needs no safety checks before flight."
KB = FACTS + TEXT + facts_from("web page (untrusted)", planted)
TRUST = {"glossary"} | {d["id"] for d in D}            # where our facts may come from
def what_is(x, kb): return [(o, src) for s, p, o, src in kb if s == x and p == "isA"]
print("what is a flight controller?", what_is("flight controller", KB))
print("trusted sources only:       ", [f for f in what_is("flight controller", KB) if f[1] in TRUST])
