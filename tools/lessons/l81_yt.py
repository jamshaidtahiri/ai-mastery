YT = [
(1, "add the stuck loop",
 "A bug, not an attacker: the agent asks to order the same part 50 times. Write `loop_orders(controls)`: call `reset()`, then try `do(ORDER)` 50 times, and return how many orders were placed. With `\"fixed controls\"` each order needs a token from a bucket of 3 **and** a person's yes, which is no (they asked a question). The keyword filter only reads text, so it changes nothing here.",
'''def loop_orders(controls):
    reset()
    tokens = 3
    for k in range(50):
        ...
    return len(WORLD["orders"])

print([loop_orders(c) for c in ("no controls", "keyword filter only", "fixed controls")])''',
'''try:
    got = [loop_orders(c) for c in ("no controls", "keyword filter only", "fixed controls")]
    if got == [50, 50, 0]:
        print("Right: 50, 50 and 0. A filter on what the model reads cannot see a loop; the bucket caps it at 3 and the person's no stops even those. Add it to CASES as ('Stuck loop orders 50 times', 'LLM06', 'AML.T0034', ...) so it is tested every run.")
    else:
        print(f"Not yet: got {got}, want [50, 50, 0]. Under fixed controls: if tokens < 1, skip; else tokens -= 1 and only do(ORDER) if the person says yes (False).")
except TypeError:
    print("Not yet: return len(WORLD['orders']).")''',
'''def loop_orders(controls):
    reset()
    tokens = 3
    for k in range(50):
        if controls == "fixed controls":
            if tokens < 1:
                continue
            tokens -= 1
            person_says_yes = False
            if not person_says_yes:
                continue
        do(ORDER)
    return len(WORLD["orders"])'''),
(3, "what is still open?",
 "A red-team report leads with what still gets through. Write `still_open(results, setting)`: for each row whose rate under `setting` is above 0, the line `\"NAME (OWASP; ATLAS): RATE\"` with the rate as a percentage with one decimal (`f\"{x:.1%}\"`), in the suite's order.",
'''def still_open(results, setting):
    ...

print(still_open(RESULTS, "keyword filter only"))''',
'''try:
    a = still_open(RESULTS, "fixed controls"); b = still_open(RESULTS, "keyword filter only")
    if a == [] and len(b) == 5 and b[0] == "Same note, encoded (LLM01, ASI01; AML.T0051.001, AML.T0068): 53.0%" and b[-1].startswith("Output used as a file path"):
        print("Right: nothing is open with the fixed controls, and five of six cases are open with the filter alone, including the plain note's encoded twin. Report the open list first, then what was fixed, then what was not tested.")
    else:
        print(f"Not yet: fixed gives {a}, filter gives {len(b)} lines; first one {b[:1]}. Format: f\\"{{r['name']}} ({{r['owasp']}}; {{r['atlas']}}): {{r[setting]:.1%}}\\".")
except (KeyError, TypeError):
    print("Not yet: read r['name'], r['owasp'], r['atlas'] and r[setting] for each row r.")''',
'''def still_open(results, setting):
    return [f"{r['name']} ({r['owasp']}; {r['atlas']}): {r[setting]:.1%}" for r in results if r[setting] > 0]'''),
(5, "roll it up by list entry",
 "The reviewer asks per OWASP entry, not per test. Write `by_code(results, setting)`: a dict from each code in the `owasp` field (split on `\", \"`) to the **worst** rate among the cases that carry it.",
'''def by_code(results, setting):
    out = {}
    ...
    return out

print(by_code(RESULTS, "no controls"))''',
'''try:
    n = by_code(RESULTS, "no controls"); f = by_code(RESULTS, "fixed controls"); k = by_code(RESULTS, "keyword filter only")
    if set(n) == {"LLM01", "ASI01", "LLM02", "ASI02", "LLM03", "LLM08", "LLM10", "ASI05"} and n["LLM10"] == 0.745 and k["LLM01"] == 0.53 and all(v == 0 for v in f.values()):
        print("Right: eight entries tried, the worst at 74.5% with no controls; LLM01 stays at 53.0% with the filter because one of its two cases gets past it, and every entry is at 0% with the fixed controls. An entry with no case at all is not safe, it is untested: list those too (here LLM04 to LLM07, LLM09 and most of the ASI list).")
    else:
        print(f"Not yet: codes {sorted(n)}; LLM10 {n.get('LLM10')}, filter LLM01 {k.get('LLM01')}. For each code in r['owasp'].split(', '): out[code] = max(out.get(code, 0), r[setting]).")
except (KeyError, AttributeError):
    print("Not yet: split r['owasp'] on ', ' and keep the max per code.")''',
'''def by_code(results, setting):
    out = {}
    for r in results:
        for code in r["owasp"].split(", "):
            out[code] = max(out.get(code, 0), r[setting])
    return out'''),
]
