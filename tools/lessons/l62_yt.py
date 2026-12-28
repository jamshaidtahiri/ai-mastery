YT = [
(3, "the same call, written differently",
 "The repeat rule compares reply text exactly, so a model that repeats a call with its arguments in another order slips past it. Write `same_call(a, b)`: True when two replies are the same tool with the same arguments, whatever the order or spacing.",
'''def same_call(a, b):
    return ...

print(same_call('{"tool": "log", "args": {"drone": "d1", "field": "hours"}}', '{"args":{"field":"hours","drone":"d1"},"tool":"log"}'))''',
'''try:
    x = '{"tool": "log", "args": {"drone": "d1", "field": "hours"}}'
    ok = (same_call(x, '{"args":{"field":"hours","drone":"d1"},"tool":"log"}') is True and same_call(x, '{"tool": "log", "args": {"drone": "d2", "field": "hours"}}') is False
          and same_call(x, x) is True and same_call(x, "not json") is False)
    if ok:
        print("Right: compare the parsed calls, not the text. In harness(), key = json.dumps(json.loads(out), sort_keys=True) does the same for the seen counter.")
    else:
        print("Not yet. Parse both with json.loads (return False if either fails) and compare the two dicts with ==.")
except (TypeError, AttributeError):
    print("Not yet: return True or False.")''',
'''def same_call(a, b):
    try:
        return json.loads(a) == json.loads(b)
    except json.JSONDecodeError:
        return False'''),
(7, "compact a conversation",
 "Write `compact(conv, keep=1)`: return a new list in which every tool result except the last `keep` is replaced by the text \"(removed)\", and every other entry (calls, notes) is kept as it is. Entries with a result look like `{\"result\": ..., \"i\": 0}`.",
'''def compact(conv, keep=1):
    return ...

c = [{"call": 1}, {"result": "long", "i": 0}, {"note": "q1: x"}, {"call": 2}, {"result": "long", "i": 1}]
print(compact(c))''',
'''try:
    c = [{"call": 1}, {"result": "long", "i": 0}, {"note": "q1: x"}, {"call": 2}, {"result": "long", "i": 1}, {"call": 3}, {"result": "long", "i": 2}]
    a, b = compact(c), compact(c, keep=2)
    ok = ([x.get("result") for x in a if "result" in x] == ["(removed)", "(removed)", "long"] and [x.get("result") for x in b if "result" in x] == ["(removed)", "long", "long"]
          and [x for x in a if "note" in x] == [{"note": "q1: x"}] and c[1]["result"] == "long" and len(a) == len(c))
    if ok:
        print("Right: older results go, notes and calls stay, and the original conversation is left unchanged. Instructions and the task are never in conv at all, so nothing here can remove them.")
    else:
        print("Not yet. Find the positions of the result entries; for all but the last keep of them, put dict(entry, result='(removed)'); copy the rest unchanged.")
except (TypeError, AttributeError, KeyError):
    print("Not yet: return a list of dicts.")''',
'''def compact(conv, keep=1):
    pos = [i for i, c in enumerate(conv) if "result" in c]
    old = set(pos[:-keep]) if keep else set(pos)
    return [dict(c, result="(removed)") if i in old else dict(c) for i, c in enumerate(conv)]'''),
(9, "pick the skill",
 "The stand-in was told which skill each task needs. Write `pick_skill(text)`, which chooses from the task's words alone: a question about a drone that asks for a total or what is left needs maintenance-maths, any other drone question needs fleet-logs, and everything else is a course question.",
'''import re
def pick_skill(text):
    return ...

print(sum(pick_skill(t["text"]) == NEED[t["kind"]] for t in T), "of", len(T), "picked right")''',
'''try:
    got = sum(pick_skill(t["text"]) == NEED[t["kind"]] for t in T)
    if got >= 37 and all(isinstance(pick_skill(t["text"]), str) for t in T):
        print(f"Right: {got} of {len(T)}. A real model picks from the one-line descriptions in the same way, so a skill's description is worth writing as carefully as its text.")
    else:
        print(f"Not yet: {got} of {len(T)}. If re.search(r'\\\\bd[1-6]\\\\b', text) finds a drone: 'maintenance-maths' when 'total' or 'left' is in the text, else 'fleet-logs'. Otherwise 'course-search'.")
except (TypeError, KeyError, AttributeError):
    print("Not yet: return one of the skill names.")''',
'''import re
def pick_skill(text):
    if re.search(r"\\bd[1-6]\\b", text):                 # names a drone, d1 to d6
        return "maintenance-maths" if ("total" in text or "left" in text) else "fleet-logs"
    return "course-search"'''),
]
