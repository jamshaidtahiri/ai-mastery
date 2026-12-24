YT = [
(9, "precision, recall and F1 from four counts",
 "Complete `scores` so any confusion matrix gives its three numbers. Guard against dividing by zero: a model that never says \"faulty\" has no precision to speak of; return 0 then.",
'''def scores(TP, FP, FN):
    precision = ...                  # of the boards called faulty, the share that were
    recall = ...                     # of the faulty boards, the share that were caught
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1

print(scores(19, 49, 1))''',
'''try:
    a = scores(19, 49, 1); b = scores(0, 0, 20); c = scores(10, 0, 10)
    if np.allclose(a, (19 / 68, 0.95, 2 * (19 / 68) * 0.95 / (19 / 68 + 0.95))) and np.allclose(b, (0, 0, 0)) and np.allclose(c, (1, 0.5, 2 / 3)):
        print(f"Right: precision {a[0]:.3f}, recall {a[1]:.2f}, F1 {a[2]:.3f} for the factory test; a model that never says faulty scores 0 on all three.")
    else:
        print(f"Not yet: got {a} and {b}. precision = TP / (TP + FP) if TP + FP else 0.0; recall = TP / (TP + FN) if TP + FN else 0.0.")
except (TypeError, ValueError, ZeroDivisionError):
    print("Not yet: run the cell above first. precision = TP / (TP + FP) if TP + FP else 0.0, and the same pattern for recall with FN.")''',
'''def scores(TP, FP, FN):
    precision = TP / (TP + FP) if TP + FP else 0.0
    recall = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1'''),
(11, "pick the threshold that catches enough",
 "On the motors, find the highest threshold that still catches at least 80% of the faulty ones. A higher threshold means fewer false alarms, so you want the highest that meets the recall target.",
'''def highest_threshold(p, y, min_recall=0.8):
    best = None
    for t in np.round(np.arange(0.05, 1.0, 0.05), 2):
        recall = ...                 # share of y == 1 with p >= t
        if recall >= min_recall:
            best = t
    return best

print(highest_threshold(p, y))''',
'''try:
    t = highest_threshold(p, y); t2 = highest_threshold(p, y, 1.0)
    def rec(tt): return float(((p >= tt) & (y == 1)).sum() / (y == 1).sum())
    ok_t = max(tt for tt in np.round(np.arange(0.05, 1.0, 0.05), 2) if rec(tt) >= 0.8)
    if t is not None and abs(t - ok_t) < 1e-9 and t2 is not None and t2 <= t:
        print(f"Right: threshold {t} still catches {rec(t):.0%} of the faulty motors. Demanding 100% recall pushes it down to {t2}, and false alarms go up.")
    else:
        print(f"Not yet: got {t}, expected {ok_t}. recall = ((p >= t) & (y == 1)).sum() / (y == 1).sum().")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with ((p >= t) & (y == 1)).sum() / (y == 1).sum().")''',
'''def highest_threshold(p, y, min_recall=0.8):
    best = None
    for t in np.round(np.arange(0.05, 1.0, 0.05), 2):
        recall = ((p >= t) & (y == 1)).sum() / (y == 1).sum()
        if recall >= min_recall:
            best = t
    return best'''),
]
