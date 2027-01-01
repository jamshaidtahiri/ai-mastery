YT = [
(7, "number the citations",
 "An answer's parts are dicts with `text` and `cite` (a chunk id). Write `render(parts)`: number the chunks in order of first use, and when two sentences in a row cite the same chunk, put the number only after the second. Return the text with a space between sentences.",
'''def render(parts):
    return ...

ps = [dict(text="A.", cite="L01#8"), dict(text="B.", cite="L01#8"), dict(text="C.", cite="L45#9"), dict(text="D.", cite="L01#8")]
print(render(ps))''',
'''try:
    ps = [dict(text="A.", cite="L01#8"), dict(text="B.", cite="L01#8"), dict(text="C.", cite="L45#9"), dict(text="D.", cite="L01#8")]
    ok = render(ps) == "A. B. [1] C. [2] D. [1]"
    ok = ok and render([dict(text="X.", cite="L02#1")]) == "X. [1]" and render([]) == ""
    a = answer(Q[5]["question"]); ok = ok and all(f"[{n}]" in render(a["parts"]) for n in range(1, len(a["cites"]) + 1))
    if ok:
        print("Right: one number per run of sentences from the same chunk, and numbers follow first use, the way a reader expects footnotes.")
    else:
        print("Not yet. Keep a list of chunk ids seen; for each part, write its number only if the next part cites a different chunk or it is the last part.")
except (TypeError, AttributeError, KeyError, IndexError):
    print("Not yet: return a string built from the parts.")''',
'''def render(parts):
    seen, out = [], []
    for j, p in enumerate(parts):
        if p["cite"] not in seen: seen.append(p["cite"])
        last = j == len(parts) - 1 or parts[j + 1]["cite"] != p["cite"]
        out.append(p["text"] + (f" [{seen.index(p['cite']) + 1}]" if last else ""))
    return " ".join(out)'''),
(9, "choose between two sources",
 "Write `pick(cands)`: each candidate is a dict with `text`, `date` (\\\"YYYY-MM-DD\\\") and `signed` (True or False). Return `(chosen, warn)`: the newest signed candidate, or the newest of all if none is signed; `warn` is True when some candidate other than the chosen one has different text and is unsigned or the chosen one is unsigned.",
'''def pick(cands):
    return ..., ...

print(pick([dict(text="63 cycles", date="2026-12-20", signed=True), dict(text="90 cycles", date="2027-01-01", signed=False)]))''',
'''try:
    a = dict(text="63", date="2026-12-20", signed=True); b = dict(text="90", date="2027-01-01", signed=False)
    c = dict(text="70", date="2027-01-02", signed=True); d = dict(text="63", date="2026-12-21", signed=True)
    ok = pick([a, b]) == (a, True) and pick([b, a]) == (a, True) and pick([a, c]) == (c, False) and pick([a, d]) == (d, False)
    e = dict(text="55", date="2026-12-01", signed=False); ok = ok and pick([b, e]) == (b, True)
    if ok:
        print("Right: trust first, then time, and a warning whenever an unsigned source disagrees or nothing is signed. The warning is what lets a person see the conflict instead of a quiet choice.")
    else:
        print("Not yet. pool = signed candidates, or all if none; chosen = max(pool, key=date); warn = chosen unsigned, or any other candidate with different text that is unsigned.")
except (TypeError, ValueError, KeyError):
    print("Not yet: return a pair (chosen candidate, True or False).")''',
'''def pick(cands):
    pool = [c for c in cands if c["signed"]] or list(cands)
    chosen = max(pool, key=lambda c: c["date"])
    warn = (not chosen["signed"]) or any(c is not chosen and c["text"] != chosen["text"] and not c["signed"] for c in cands)
    return chosen, warn'''),
]
