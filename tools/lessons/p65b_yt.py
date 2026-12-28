YT = [
(5, "the keyword query",
 "Write `keywords(q, n)`: the question's n rarest words (highest idf in the second index `bh`), joined by spaces, rarest first, ties in alphabetical order. This is the paper's query rewrite, done without a model.",
'''def keywords(q, n=3):
    return ...

print(keywords(Q[0]), "|", keywords(Q[5], 2))''',
'''try:
    ok = all(keywords(q, n) == " ".join(sorted(set(tokens(q["question"])), key=lambda t: (-bh.idf.get(t, 0), t))[:n]) for q in Q for n in (1, 3))
    if ok:
        print("Right: rare words carry the most information for BM25, but dropping the rest also drops the words that link a question to its passage. Here the whole question did better.")
    else:
        print("Not yet. Sort set(tokens(q['question'])) by (-bh.idf.get(t, 0), t), so ties go alphabetically, take the first n, join with spaces.")
except (TypeError, AttributeError):
    print("Not yet: return a string.")''',
'''def keywords(q, n=3):
    return " ".join(sorted(set(tokens(q["question"])), key=lambda t: (-bh.idf.get(t, 0), t))[:n])'''),
(9, "the chance a miss scores lower",
 "Write `auc(neg, pos)`: the share of all (miss, hit) pairs in which the miss has the lower score, counting a tie as half. With the evaluator's best scores, `best[~hit3]` are the misses and `best[hit3]` the hits.",
'''def auc(neg, pos):
    return ...

print(round(auc(best[~hit3], best[hit3]), 3))''',
'''try:
    want = float(np.mean([(a < b) + 0.5 * (a == b) for a in best[~hit3] for b in best[hit3]]))
    if abs(auc(best[~hit3], best[hit3]) - want) < 1e-9 and abs(auc([1, 2], [2, 3]) - 0.875) < 1e-9:
        print(f"Right: {want:.3f}. This is the area under the ROC curve (Lesson 9) for telling failures from successes; 0.5 is guessing, 1 is perfect.")
    else:
        print("Not yet. Average (a < b) + 0.5 * (a == b) over every a in neg and b in pos.")
except (TypeError, ValueError):
    print("Not yet: return a number between 0 and 1.")''',
'''def auc(neg, pos):
    return float(np.mean([(a < b) + 0.5 * (a == b) for a in neg for b in pos]))'''),
]
