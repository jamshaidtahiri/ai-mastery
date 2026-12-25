YT = [
(3, "your own query",
 "Write `q_soft`, a list of patterns asking which software runs on a computer that is part of x500. Bind the software to `?s`. It needs no inference: both facts were stated.",
'''q_soft = [...]                   # two patterns that share the computer's variable

print(sorted(b["?s"] for b in match(T, q_soft)))''',
'''try:
    got = sorted({b["?s"] for b in match(T, q_soft)})
    if got == ["PX4", "ROS2"]:
        print("Right: PX4 on the flight controller and ROS2 on the companion computer. The shared variable joins the two patterns.")
    else:
        print(f"Not yet: got {got}. Try [(\\"?c\\", \\"partOf\\", \\"x500\\"), (\\"?c\\", \\"runs\\", \\"?s\\")].")
except (TypeError, ValueError, KeyError, AttributeError):
    print('Not yet: q_soft should be a list of triples such as ("?c", "partOf", "x500").')''',
'''q_soft = [("?c", "partOf", "x500"), ("?c", "runs", "?s")]'''),
(5, "an inverse relation",
 "Write `add_inverse(T)` that returns a new set with every triple of `T` plus `(o, \"hasPart\", s)` for each `(s, \"partOf\", o)`. Then count what x500 has as parts, using the inferred triples `TI`.",
'''def add_inverse(T):
    return ...

TH = add_inverse(TI)
print(len(list(match(TH, [("x500", "hasPart", "?x")]))))''',
'''try:
    TH = add_inverse(TI); n = len(list(match(TH, [("x500", "hasPart", "?x")])))
    want = {(o, "hasPart", s) for s, p, o in TI if p == "partOf"}
    if want <= TH and TI <= TH and len(TH) == len(TI | want):
        print(f"Right: x500 has {n} parts, the same 18 seen from the other side. In OWL this would be one rule, hasPart inverseOf partOf.")
    else:
        print("Not yet. Return set(T) | {(o, \\"hasPart\\", s) for s, p, o in T if p == \\"partOf\\"}.")
except (TypeError, ValueError):
    print("Not yet: run the cells above first, and return a set of triples.")''',
'''def add_inverse(T):
    return set(T) | {(o, "hasPart", s) for s, p, o in T if p == "partOf"}'''),
(7, "only known names",
 "Write `safe_known(user)`: refuse (return `None`) unless `user` is a name that already appears somewhere in `TI`; otherwise return the matches for `?c hasFault user`. This is an allow-list, stricter than checking the characters.",
'''names = {x for t in TI for x in t}

def safe_known(user):
    ...

print(safe_known("bearingWear"), safe_known("?f . ?s ?p ?o"), safe_known("x500; drop"))''',
'''try:
    a, b, c, d = safe_known("bearingWear"), safe_known("?f . ?s ?p ?o"), safe_known("x500; drop"), safe_known("motor3")
    if isinstance(a, list) and len(a) == 1 and b is None and c is None and d == []:
        print("Right: the real fault finds motor3, both attacks are refused, and a known name with no fault returns nothing rather than an error.")
    else:
        print(f"Not yet: got {a}, {b}, {c}, {d}. If user not in names: return None; else return list(match(TI, [(\\"?c\\", \\"hasFault\\", user)])).")
except (TypeError, ValueError, NameError):
    print("Not yet: run the cells above first, and fill in safe_known.")''',
'''def safe_known(user):
    if user not in names: return None
    return list(match(TI, [("?c", "hasFault", user)]))'''),
]
