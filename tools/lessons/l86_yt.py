YT = [
(7, "percentiles for every step",
 "Write `step_table(spans)`: for a list of span dicts (with `name`, `start_ns`, `end_ns`), return a dict from span name to `(count, p50_us, p95_us)`, using the same rule as `pct`: sort, then take the value at index `int(p * (n - 1))`.",
'''def step_table(spans):
    return ...

tr = Tracer(); run_all(tr, 1); print(step_table(tr.spans)["retrieval"])''',
'''try:
    tr = Tracer(); run_all(tr, 1); got = step_table(tr.spans)
    ok = set(got) == {s["name"] for s in tr.spans}
    for name in got:
        xs = sorted((s["end_ns"] - s["start_ns"]) / 1e3 for s in tr.spans if s["name"] == name)
        n, a, b = got[name]; ok = ok and n == len(xs) and abs(a - xs[int(0.5 * (len(xs) - 1))]) < 1e-6 and abs(b - xs[int(0.95 * (len(xs) - 1))]) < 1e-6
    if ok:
        top = max((v[0] * v[1], k) for k, v in got.items() if not k.startswith("invoke"))[1]
        print(f"Right: one pass over the spans gives every step's count and percentiles. By count × median, the heaviest step here is {top}.")
    else:
        print("Not yet. Group durations in microseconds by name, sort each group, and pick index int(0.5*(n-1)) and int(0.95*(n-1)).")
except (TypeError, KeyError, ValueError):
    print("Not yet: return a dict of (count, p50, p95) tuples.")''',
'''def step_table(spans):
    groups = {}
    for s in spans: groups.setdefault(s["name"], []).append((s["end_ns"] - s["start_ns"]) / 1e3)
    out = {}
    for k, xs in groups.items():
        xs.sort(); out[k] = (len(xs), xs[int(0.5 * (len(xs) - 1))], xs[int(0.95 * (len(xs) - 1))])
    return out'''),
(11, "keep errors too",
 "A failed request is as worth keeping as a slow one. Write `keep(trace_spans, sample_draw)`, given all spans of one finished trace and a random number in [0, 1): keep it if `sample_draw < 0.1`, or the root span lasted 10 ms or more, or any span has status \\\"ERROR\\\".",
'''def keep(trace_spans, sample_draw):
    return ...

print(keep(Tracer().spans, 0.5))''',
'''try:
    def mk(ms, status="OK", parent=None): return dict(start_ns=0, end_ns=int(ms * 1e6), status=status, parent_id=parent)
    ok = keep([mk(1)], 0.05) is True and keep([mk(1)], 0.5) is False and keep([mk(12)], 0.5) is True
    ok = ok and keep([mk(1), mk(0.2, "ERROR", "x")], 0.9) is True and keep([mk(1), mk(0.2, "OK", "x")], 0.9) is False
    if ok:
        print("Right: slow, failed and a random tenth. The random tenth matters too: without normal traces you cannot tell what slow looks different from.")
    else:
        print("Not yet. root = the span with parent_id None; keep if draw < 0.1, root lasted >= 10 ms, or any span's status is ERROR.")
except (TypeError, KeyError, StopIteration):
    print("Not yet: return True or False.")''',
'''def keep(trace_spans, sample_draw):
    root = next(s for s in trace_spans if s["parent_id"] is None)
    return sample_draw < 0.1 or (root["end_ns"] - root["start_ns"]) / 1e6 >= 10 or any(s["status"] == "ERROR" for s in trace_spans)'''),
]
