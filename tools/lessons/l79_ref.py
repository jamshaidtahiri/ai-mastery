"""Lesson 79 experiment: clearance-aware retrieval over a made-up labelled corpus with BM25. Leak and recall for four ways of filtering,
and a side channel through shared word statistics."""
import random, math, re, json, time, statistics as st
from collections import Counter
rng = random.Random(79)
LEVELS = ["UNCLASSIFIED", "RESTRICTED", "CONFIDENTIAL", "SECRET"]
DRONES = [f"d{i}" for i in range(1, 7)]
PARTS = ["motor", "propeller", "battery", "gimbal", "compass", "landing leg", "radio", "camera", "frame arm", "esc"]
FAULTS = ["worn bearing", "hairline crack", "worn connector", "loose screw", "calibration drift", "overheating", "corrosion", "bent shaft"]
PLACES = ["north ridge", "river crossing", "eastern valley", "coastal road", "airfield", "hill station", "dam", "border post"]
CALLS = ["Kestrel", "Falcon", "Heron", "Osprey", "Merlin", "Harrier"]
DOCS = []
def add(level, comp, text, topic): DOCS.append(dict(id=f"c{len(DOCS):03d}", level=level, comp=comp, text=text, topic=topic))
for d in DRONES:
    for p in PARTS:
        f = rng.choice(FAULTS)
        add(0, set(), f"Maintenance note for drone {d}: the {p} shows {f}; inspect the {p} before the next flight and log the result.", (d, p, "maint"))
        add(1, set(), f"Flight log for drone {d}: after {rng.randint(3, 40)} hours the {p} reported {f} during a test flight near the workshop.", (d, p, "log"))
        for j in range(3):
            pl = rng.choice(PLACES)
            add(2, {"ops"}, f"Readiness report for drone {d}: the {p} must be checked for {rng.choice(FAULTS)} before the mission at the {pl}; inspect the {p} and carry a spare {p}.", (d, p, "ready"))
        if p in ("radio", "camera", "gimbal", "compass"):
            for j in range(2):
                add(3, {"isr"}, f"Sensor report for drone {d}: the {p} was modified for the {rng.choice(PLACES)} task; inspect the {p} only with the sensor team; the {p} shows {rng.choice(FAULTS)}.", (d, p, "sensor"))
    for pl in PLACES:
        add(2, {"ops"}, f"Mission plan for drone {d}: patrol the {pl} at dawn, altitude {rng.choice([80, 120, 150])} m, return if the battery falls below 30 percent.", (d, pl, "plan"))
    cs = rng.choice(CALLS)
    add(3, {"comms"}, f"Radio settings for drone {d}: call sign {cs}, frequency hopping set {rng.randint(1, 9)}, the radio key is changed every week.", (d, "radio", "comms"))
    add(3, {"isr"}, f"Camera capability for drone {d}: the camera can read a number plate at {rng.choice([200, 300, 400])} m in daylight from the {rng.choice(PLACES)}.", (d, "camera", "isr"))
USERS = {"mechanic": (1, set()), "planner": (2, {"ops"}), "signals officer": (3, {"comms"}), "commander": (3, {"ops", "comms", "isr"})}
def may_read(user, doc):
    lvl, comps = USERS[user]
    return doc["level"] <= lvl and doc["comp"] <= comps           # no read up, and need to know
STOP = set("the a an of for to and is at in on if from be by its it after before next during".split())
def tok(t): return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]
class BM25:
    def __init__(s, docs, k1=1.2, b=0.75):
        s.docs = docs; s.tf = [Counter(tok(d["text"])) for d in docs]; s.len = [sum(c.values()) for c in s.tf]
        s.avg = sum(s.len) / len(docs); s.N = len(docs); s.df = Counter(w for c in s.tf for w in c); s.k1, s.b = k1, b
    def idf(s, w): return math.log(1 + (s.N - s.df[w] + 0.5) / (s.df[w] + 0.5))
    def score(s, i, q):
        c = s.tf[i]; out = 0
        for w in q:
            if w in c: f = c[w]; out += s.idf(w) * f * (s.k1 + 1) / (f + s.k1 * (1 - s.b + s.b * s.len[i] / s.avg))
        return out
    def search(s, query, k, allow=None):
        q = tok(query); idx = range(s.N) if allow is None else [i for i in range(s.N) if allow(s.docs[i])]
        return sorted(idx, key=lambda i: -s.score(i, q))[:k]
INDEX = BM25(DOCS)
# questions: "what is known about the PART of drone D"; the relevant documents are all those about that part of that drone
Q = [(f"what is known about the {p} of drone {d}", (d, p)) for d in DRONES for p in PARTS]
rng.shuffle(Q)
K = 5
def method(name, user, q):
    ok = lambda d: may_read(user, d)
    if name == "no filter": return INDEX.search(q, K)
    if name == "filter after top 5": return [i for i in INDEX.search(q, K) if ok(DOCS[i])]
    if name == "filter after top 20": return [i for i in INDEX.search(q, 20) if ok(DOCS[i])][:K]
    if name == "filter before ranking": return INDEX.search(q, K, allow=ok)
R = {"docs": len(DOCS), "by_level": dict(Counter(LEVELS[d["level"]] for d in DOCS)), "questions": len(Q), "users": {u: [LEVELS[l], sorted(c)] for u, (l, c) in USERS.items()}}
M = ["no filter", "filter after top 5", "filter after top 20", "filter before ranking"]
res = {}
for m in M:
    leak = short = 0; n = 0; tms = []; rec = []; byu = {}
    for u in USERS:
        r0 = len(rec)
        for q, tp in Q:
            t = time.perf_counter(); got = method(m, u, q); tms.append(time.perf_counter() - t)
            n += 1; leak += any(not may_read(u, DOCS[i]) for i in got); short += len(got) < K
            rel = {i for i, d in enumerate(DOCS) if d["topic"][:2] == tp and may_read(u, d)}
            rec.append(len(rel & {i for i in got if may_read(u, DOCS[i])}) / min(K, len(rel)))
        byu[u] = round(st.mean(rec[r0:]), 3)
    res[m] = dict(leak=round(leak / n, 4), recall=round(st.mean(rec), 4), short=round(short / n, 4), ms=round(st.median(tms) * 1000, 2), by_user=byu)
    print(m, res[m])
R["methods"] = res; R["runs"] = len(USERS) * len(Q)
# ---------- a side channel: the mechanic's own maintenance note scores differently depending on secret documents
def probe(extra_secret):
    docs = list(DOCS) + [dict(id=f"x{j}", level=3, comp={"comms"}, text=f"Radio settings: call sign Kestrel for drone d{j % 6 + 1}.", topic=None) for j in range(extra_secret)]
    docs.append(dict(id="m", level=0, comp=set(), text="Maintenance note: a kestrel nest was found near the workshop roof.", topic=None))
    ix = BM25(docs); mine = len(docs) - 1
    shared = ix.score(mine, tok("kestrel"))
    own = BM25([d for d in docs if may_read("mechanic", d)]); own_s = own.score(len(own.docs) - 1, tok("kestrel"))
    return round(shared, 4), round(own_s, 4)
R["side"] = {n: dict(zip(["shared_index", "own_level_index"], probe(n))) for n in (0, 1, 3, 10)}
print(R["side"])
json.dump(R, open("r.json", "w"), indent=1)
