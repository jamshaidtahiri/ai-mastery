YT = [
(5, "write kappa",
 "Write `cohen_kappa(a, b)` for two lists of 0s and 1s of the same length: seen agreement minus chance agreement, over one minus chance agreement, where chance agreement is p_a·p_b + (1 − p_a)(1 − p_b). Return 1.0 when chance agreement is 1.",
'''def cohen_kappa(a, b):
    return ...

print(cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]))''',
'''try:
    ok = abs(cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) - 0.5) < 1e-9 and cohen_kappa([1, 1], [1, 1]) == 1.0
    for name, fn in JUDGES.items():
        jp = [int(fn(t, None) >= CUT[name]) for t in TW]; ok = ok and abs(cohen_kappa(jp, hand_pass) - R["hand"]["judges"][name]["kappa"]) < 1e-3
    if ok:
        print("Right: your kappa matches all three judges. A judge that passes everything agrees with a generous marker often and still scores near 0, which is the point.")
    else:
        print("Not yet. po = share where a[i] == b[i]; pa, pb = shares of 1s; pe = pa*pb + (1-pa)*(1-pb); return (po - pe) / (1 - pe).")
except (TypeError, ZeroDivisionError, ValueError):
    print("Not yet: return a number.")''',
'''def cohen_kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)'''),
(7, "a judge that length cannot fool",
 "Write `span_judge(answer, ref)`: cut the answer into its sentences (use `sentences`, and also keep the whole answer if it gives none) and return the best word-overlap `f1` of any one sentence with the reference. A longer answer then cannot raise the score by adding words, nor lower it by saying more.",
'''def span_judge(answer, ref):
    return ...

print(span_judge(TW[0]["answer"], TW[0]["ref"]))''',
'''try:
    sc = [span_judge(t["answer"], t["ref"]) for t in TW]
    jp = [int(s >= 0.3) for s in sc]; ag = sum(x == y for x, y in zip(jp, hand_pass))
    up = 0
    for t in TW:
        a = answer(t["question"], max_sents=12, budget=400); extra = [p["text"] for p in a["parts"] if p["text"] not in t["answer"] and "#" not in p["text"]][:2]
        up += span_judge(t["answer"] + ". " + " ".join(extra), t["ref"]) < span_judge(t["answer"], t["ref"]) - 1e-9
    if up == 0 and ag > R["hand"]["judges"]["word overlap with the reference (F1)"]["agree"]:
        print(f"Right: padding never lowers its score, and at 0.3 it agrees with {ag} of 20 marks against 13 for whole-answer F1. Judging the best sentence removes the length penalty; it can still be raised by a padded sentence that happens to match.")
    else:
        print(f"Not yet: it agrees with {ag} of 20 (should beat 13), and padding lowered {up} scores (should be 0). Take max(f1(s, ref) for s in sentences(answer) or [answer]).")
except (TypeError, ValueError):
    print("Not yet: return a number between 0 and 1.")''',
'''def span_judge(answer, ref):
    return max(f1(s, ref) for s in (sentences(answer) or [answer]))'''),
]
