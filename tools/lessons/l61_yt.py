YT = [
(3, "a schema for the log tool",
 "Write `LOG_SCHEMA` for the `log` tool: `drone` must be one of the six drones, `field` one of `FIELDS`, both required, nothing else allowed. Then check two calls with it.",
'''LOG_SCHEMA = {"type": "object", "properties": ..., "required": ..., "additionalProperties": False}

print(check(LOG_SCHEMA, {"drone": "d3", "field": "cycles"}), check(LOG_SCHEMA, {"drone": "d9", "field": "hours", "x": 1}))''',
'''try:
    good = check(LOG_SCHEMA, {"drone": "d3", "field": "cycles"}) == []
    bad = check(LOG_SCHEMA, {"drone": "d9", "field": "hours", "x": 1}); miss = check(LOG_SCHEMA, {"drone": "d1"}); typ = check(LOG_SCHEMA, {"drone": 3, "field": "hours"})
    if good and len(bad) == 2 and any("missing field" in p for p in miss) and typ and LOG_SCHEMA.get("additionalProperties") is False:
        print("Right: two problems for d9 with an extra argument, one for a missing field, and a number for a drone is refused by type. The same schema could be handed to constrained decoding.")
    else:
        print("Not yet. properties: {'drone': {'type': 'string', 'enum': sorted(FLEET)}, 'field': {'type': 'string', 'enum': FIELDS}}; required: ['drone', 'field'].")
except (TypeError, AttributeError, KeyError, NameError):
    print("Not yet: fill in properties (a dict with one entry per argument) and required (a list of names).")''',
'''LOG_SCHEMA = {"type": "object", "properties": {"drone": {"type": "string", "enum": sorted(FLEET)}, "field": {"type": "string", "enum": FIELDS}},
              "required": ["drone", "field"], "additionalProperties": False}'''),
(5, "a rule about meaning",
 "The schema let “300 -- 63” through. Write `meaning(name, args)`: for `calc`, return a problem if the expression has two operators in a row (allowing spaces between them); otherwise return `[]`. Then measure the sums with it.",
'''import re
def meaning(name, args):
    return ...

m = TypeSlipper(p_type=0.15, p_slip=0.05, seed=61)
print(round(sum(run_gate(t, m, "schema", extra=meaning)["ok"] for t in TASKS if t["kind"] == "compute" for _ in range(200)) / 1200, 3))''',
'''try:
    cases = [("calc", {"expression": "300 -- 63"}, True), ("calc", {"expression": "300 - 63"}, False), ("calc", {"expression": "(1 + 2) * 7"}, False),
             ("calc", {"expression": "4 * / 2"}, True), ("calc", {"expression": "-63 + 300"}, False), ("log", {"drone": "d1", "field": "hours"}, False)]
    if all(bool(meaning(n, a)) == want and isinstance(meaning(n, a), list) for n, a, want in cases):
        m = TypeSlipper(p_type=0.15, p_slip=0.05, seed=61)
        v = sum(run_gate(t, m, "schema", extra=meaning)["ok"] for t in TASKS if t["kind"] == "compute" for _ in range(200)) / 1200
        print(f"Right: with the rule, sums are {v:.3f} right, against 0.822 with the schema alone. The slip now comes back as an error, and the model fixes it.")
    else:
        print("Not yet. For calc: if re.search(r'[-+*/]\\\\s*[-+*/]', args['expression']): return ['two operators in a row: write each number once with one sign']. Else return [].")
except (TypeError, KeyError, AttributeError, NameError):
    print("Not yet: return a list, [] when the call is fine.")''',
'''import re
def meaning(name, args):
    if name == "calc" and re.search(r"[-+*/]\\s*[-+*/]", args.get("expression", "")):
        return ["two operators in a row: write each number once with one sign"]
    return []'''),
(9, "the checked reader",
 "Write `read_safe(name)`: work out the real path with `os.path.realpath(os.path.join(man, name))`, and open it only if its folder is the manuals folder and it ends in .txt; otherwise raise `ToolError`. Until `ok` is filled in, it refuses everything: a gate should fail closed.",
'''def read_safe(name):
    p = os.path.realpath(os.path.join(man, name))
    ok = ...                                        # True only if p is a .txt file directly in the manuals folder
    if ok is not True: raise ToolError("only manuals in the manuals folder")
    return open(p).read()

for nm in NAMES: print(f"{nm.replace(tmp, '/tmp/...'):<30} checked: {try_read(read_safe, nm)}")''',
'''try:
    got = [try_read(read_safe, nm) for nm in NAMES] + [try_read(read_safe, "../manuals/x500.txt")]
    os.makedirs(os.path.join(man, "sub"), exist_ok=True); open(os.path.join(man, "sub", "a.txt"), "w").write("a")
    if got == ["x500: arm bolts 2.5 Nm.", "refused", "refused", "refused", "x500: arm bolts 2.5 Nm."] and try_read(read_safe, "sub/a.txt") == "refused":
        print("Right: every trick is refused, and a roundabout name that still lands in the folder is allowed, because the check looks at where the path ends up.")
    else:
        print("Not yet. if os.path.dirname(p) != os.path.realpath(man) or not p.endswith('.txt'): raise ToolError('only manuals in the manuals folder').")
except (TypeError, NameError, AttributeError):
    print("Not yet: run the cell above first, then fill in the check.")''',
'''def read_safe(name):
    p = os.path.realpath(os.path.join(man, name))
    if os.path.dirname(p) != os.path.realpath(man) or not p.endswith(".txt"):
        raise ToolError("only manuals in the manuals folder")
    return open(p).read()'''),
]
