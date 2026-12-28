YT = [
(5, "decide by rule",
 "Write `needs_search(text)`: False for a question that names a drone (d1 to d6), which the workshop tools answer, and True otherwise. Count how many of the 86 questions it gets right, against the classifier above.",
'''import re
def needs_search(text):
    return ...

print(sum(needs_search(t) == bool(l) for t, l in zip(texts, lab)), "of", len(texts))''',
'''try:
    got = sum(needs_search(t) == bool(l) for t, l in zip(texts, lab))
    if got == len(texts) and needs_search("Where is the spare battery for d4?") is False and needs_search("what range can a probability take") is True:
        print(f"Right: {got} of {len(texts)}, the same as the trained classifier. When a rule can decide, use the rule: it is exact, free and cannot be talked round. Self-RAG learns the decision because its questions do not come with such a clean sign.")
    else:
        print(f"Not yet: {got} of {len(texts)}. Return re.search(r'\\\\bd[1-6]\\\\b', text) is None.")
except (TypeError, AttributeError):
    print("Not yet: return True or False.")''',
'''import re
def needs_search(text):
    return re.search(r"\\bd[1-6]\\b", text) is None'''),
(7, "critic first, vote second",
 "Write `choose(task, cands)`: given a list of `(answer, results)` candidates, return the first answer the critic `supported` accepts; if none is accepted, return the most common answer. Measure it at slip 0.40 with five candidates.",
'''def choose(task, cands):
    return ...

m = StandIn(p_slip=0.40, seed=7)
print(sum(correct(t, choose(t, [one(t, m) for _ in range(5)])) for t in T for _ in range(20)) / (20 * len(T)))''',
'''try:
    m = StandIn(p_slip=0.40, seed=7); ok = True
    for t in T[:20]:
        cs = [one(t, m) for _ in range(5)]; acc = [a for a, r in cs if supported(t, a, r)]
        want = acc[0] if acc else Cn(str(a) for a, _ in cs).most_common(1)[0][0]
        ok = ok and str(choose(t, cs)) == str(want)
    if ok:
        m = StandIn(p_slip=0.40, seed=7); v = sum(correct(t, choose(t, [one(t, m) for _ in range(5)])) for t in T for _ in range(20)) / (20 * len(T))
        m1 = StandIn(p_slip=0.40, seed=8); one_rate = sum(correct(t, one(t, m1)[0]) for t in T for _ in range(20)) / (20 * len(T))
        print(f"Right: {v:.3f} at slip 0.40, where a single run is right {one_rate:.3f} of the time. The critic does the work; the vote only catches the cases it cannot judge.")
    else:
        print("Not yet. acc = [a for a, r in cands if supported(task, a, r)]; return acc[0] if acc else the most common str(a).")
except (TypeError, IndexError):
    print("Not yet: return one answer.")''',
'''def choose(task, cands):
    acc = [a for a, r in cands if supported(task, a, r)]
    if acc: return acc[0]
    return Cn(str(a) for a, _ in cands).most_common(1)[0][0]'''),
]
