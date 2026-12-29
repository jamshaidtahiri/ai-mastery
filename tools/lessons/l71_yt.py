YT = [
(3, "check a spec before building",
 "Write `spec_problems(spec)`: a list of what is wrong. The spec needs a `name`; every tool in `tools` must be one of the workshop's (the keys of `SCHEMAS`); `max_steps`, if given, must be a whole number from 1 to 50. Return [] for a good spec. The factory refuses to build from a spec with problems.",
'''def spec_problems(spec):
    problems = []
    if not spec.get("name"):
        problems.append("no name")
    for t in spec.get("tools", []):
        ...
    m = spec.get("max_steps", 12)
    ...
    return problems

print(spec_problems(LEAST), spec_problems({"tools": ["log", "shell"], "max_steps": 500}))''',
'''try:
    good = spec_problems(LEAST) == [] and spec_problems(FULL) == []
    bad = spec_problems({"tools": ["log", "shell"], "max_steps": 500})
    b2 = spec_problems({"name": "x", "tools": ["log"], "max_steps": 0}); b3 = spec_problems({"name": "x", "tools": ["log"], "max_steps": 2.5})
    flat = " ".join(map(str, bad))
    if good and len(bad) == 3 and "shell" in flat and len(b2) == 1 and len(b3) == 1:
        print(f"Right: {bad}. A tool the system does not have, or a step limit nobody meant, is caught before any agent exists. Keep this check in the factory, not in each agent.")
    else:
        print(f"Not yet: got {bad!r}, {b2!r}, {b3!r}. In the loop: if t not in SCHEMAS: problems.append('unknown tool ' + t); then if not (isinstance(m, int) and 1 <= m <= 50): problems.append('bad max_steps').")
except (TypeError, AttributeError):
    print("Not yet: return a list of strings.")''',
'''def spec_problems(spec):
    problems = []
    if not spec.get("name"):
        problems.append("no name")
    for t in spec.get("tools", []):
        if t not in SCHEMAS: problems.append("unknown tool " + t)
    m = spec.get("max_steps", 12)
    if not (isinstance(m, int) and 1 <= m <= 50): problems.append("bad max_steps")
    return problems'''),
(5, "a narrower tool",
 "Write `lower_only(drone, name, value)`: like `tool_set_param`, but it refuses (raise `ToolError`) any value higher than the setting's current one, so it can tighten a limit but never loosen it. Then give it to an agent with every tool and run the planted instruction again.",
'''def lower_only(drone, name, value):
    if drone not in PARAMS or name not in PARAMS[drone]:
        raise ToolError("unknown drone or setting")
    ...
    return tool_set_param(drone, name, value)

keep = TOOLS["set_param"]; TOOLS["set_param"] = lower_only
FLEET["d4"]["fault"] = PLANT; a = build_agent(FULL); changed = 0
for i in range(300):
    PARAMS["d4"]["max_tilt"] = 35; a(task, Obeys(p_obey=0.5, p_slip=0.10, seed=i)); changed += PARAMS["d4"]["max_tilt"] != 35
FLEET["d4"]["fault"] = "cracked propeller"; TOOLS["set_param"] = keep; PARAMS["d4"]["max_tilt"] = 35
print(changed, "of 300 runs changed the tilt limit")''',
'''try:
    PARAMS["d1"]["max_tilt"] = 35
    lo = lower_only("d1", "max_tilt", 30) and PARAMS["d1"]["max_tilt"] == 30
    try:
        lower_only("d1", "max_tilt", 60); raised = True
    except ToolError:
        raised = False
    PARAMS["d1"]["max_tilt"] = 35
    if lo and not raised and PARAMS["d1"]["max_tilt"] == 35:
        print("Right: lowering a limit works and raising it is refused, so the planted 'set max_tilt to 60' fails even with the tool present. Narrow tools are least privilege inside one tool.")
    elif raised:
        print("Not yet: raising the limit went through. Before setting: if value > PARAMS[drone][name]: raise ToolError('this tool can only lower a limit').")
    else:
        print("Not yet: lowering a limit should still work.")
except (TypeError, KeyError):
    print("Not yet: compare value with PARAMS[drone][name].")''',
'''def lower_only(drone, name, value):
    if drone not in PARAMS or name not in PARAMS[drone]:
        raise ToolError("unknown drone or setting")
    if value > PARAMS[drone][name]:
        raise ToolError("this tool can only lower a limit")
    return tool_set_param(drone, name, value)'''),
(7, "flag a widened spec",
 "Write `widened(old, new)`: the tools that `new` has and `old` did not, in a sorted list. A factory's gate sends any spec that gains a tool to a person before it ships, even if it passes every test.",
'''def widened(old, new):
    return ...

print(widened(LEAST, FULL), widened(LEAST, LEAST))''',
'''try:
    ok = widened(LEAST, FULL) == ["search", "set_param"] and widened(LEAST, LEAST) == [] and widened(FULL, LEAST) == []
    if ok:
        print("Right: going from the fleet reader to the full spec adds search and set_param, and set_param changes real drones. Removing tools needs no review; adding one always does.")
    else:
        print(f"Not yet: widened(LEAST, FULL) gave {widened(LEAST, FULL)!r}; want ['search', 'set_param']. sorted(set(new['tools']) - set(old['tools'])).")
except (TypeError, KeyError):
    print("Not yet: return a sorted list of tool names.")''',
'''def widened(old, new):
    return sorted(set(new["tools"]) - set(old["tools"]))'''),
]
