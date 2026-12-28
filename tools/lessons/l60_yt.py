YT = [
(3, "read a reply",
 "Write `parse(out)`: return `(\"answer\", value)` for `{\"answer\": ...}`, `(\"call\", name, args)` for `{\"tool\": ..., \"args\": ...}`, and `(\"error\", message)` when the text is not JSON or is neither form. This is the first thing the loop does with every reply.",
'''def parse(out):
    try:
        msg = json.loads(out)
    except json.JSONDecodeError:
        return ("error", "not JSON")
    ...

print(parse('{"answer": 237}'), parse('{"tool": "log", "args": {"drone": "d3", "field": "cycles"}}'), parse("let me check"))''',
'''try:
    cases = {'{"answer": 237}': ("answer", 237), '{"tool": "log", "args": {"drone": "d3", "field": "cycles"}}': ("call", "log", {"drone": "d3", "field": "cycles"}),
             '{"tool": "calc"}': ("call", "calc", {})}
    ok = all(parse(k) == v for k, v in cases.items()) and parse("let me check")[0] == "error" and parse('{"hello": 1}')[0] == "error" and parse("[1, 2]")[0] == "error"
    if ok:
        print("Right: three kinds of reply, and anything else is an error the loop sends back. A missing args field counts as no arguments.")
    else:
        print("Not yet. After json.loads: if isinstance(msg, dict) and 'answer' in msg return ('answer', msg['answer']); if it has 'tool' return ('call', msg['tool'], msg.get('args', {})); else ('error', ...).")
except (TypeError, ValueError, AttributeError):
    print("Not yet: fill in the ... with the two checks, and return ('error', ...) for anything else, including a JSON list.")''',
'''def parse(out):
    try:
        msg = json.loads(out)
    except json.JSONDecodeError:
        return ("error", "not JSON")
    if isinstance(msg, dict) and "answer" in msg: return ("answer", msg["answer"])
    if isinstance(msg, dict) and "tool" in msg: return ("call", msg["tool"], msg.get("args", {}))
    return ("error", "neither a tool call nor an answer")'''),
(5, "the slips nothing can catch",
 "An early guess raises no error, so it is never fixed. Write `predict(n, p=0.10, share=0.15)`: the chance that none of a task's n + 1 steps is an early guess, when each step slips with probability p and a share of slips are early guesses. Compare it with the measured column for clear messages.",
'''def predict(n, p=0.10, share=0.15):
    return ...

for n in (1, 2, 4, 7): print(n, round(predict(n), 3), round(np.mean(by[(True, n)]), 3))''',
'''try:
    ok = all(abs(predict(n, p, s) - (1 - p * s) ** (n + 1)) < 1e-9 for n in (1, 3, 7) for p in (0.1, 0.3) for s in (0.15, 0.5))
    if ok:
        print(f"Right: for 7 calls the silent slips alone predict {predict(7):.3f}; the loop measured {np.mean(by[(True, 7)]):.3f}. The rest of the gap is slips made while fixing a slip, and runs that hit the budget.")
    else:
        print("Not yet. Each step avoids an early guess with probability 1 - p * share; all n + 1 steps must: (1 - p * share) ** (n + 1).")
except (TypeError, NameError):
    print("Not yet: run the cells above first. Return (1 - p * share) ** (n + 1).")''',
'''def predict(n, p=0.10, share=0.15):
    return (1 - p * share) ** (n + 1)'''),
(9, "count the slips",
 "Write `slips(r)`: how many entries of a run's trace are not a tool call or the answer (they are \"not JSON\", \"unknown tool\", \"bad args\" or \"tool error\"). Then average it over every task at slip rates 0.1 and 0.2.",
'''def slips(r):
    return ...

for p in (0.1, 0.2): m = StandIn(p_slip=p, seed=3); print(p, round(np.mean([slips(run(t, m)) for t in T for _ in range(20)]), 3))''',
'''try:
    m = StandIn(p_slip=0.3, seed=5); rs = [run(t, m) for t in T[:10] for _ in range(5)]
    want = [sum(k in ("not JSON", "unknown tool", "bad args", "tool error") for k, _ in r["trace"]) for r in rs]
    if [slips(r) for r in rs] == want:
        print("Right: slips that raise an error. Repeats and early guesses are not counted, because the trace shows them as ordinary calls and answers: that is why they are hard to catch.")
    else:
        print("Not yet. Return sum(kind in ('not JSON', 'unknown tool', 'bad args', 'tool error') for kind, _ in r['trace']).")
except (TypeError, ValueError, NameError):
    print("Not yet: fill in the ..., then run the cell again.")''',
'''def slips(r):
    return sum(kind in ("not JSON", "unknown tool", "bad args", "tool error") for kind, _ in r["trace"])'''),
]
