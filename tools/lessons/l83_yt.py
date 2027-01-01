YT = [
(5, "one refusal function",
 "Write `refuse(query, tau=1.5)`: return True when the question has a word whose first five letters the collection never uses (`unknown(query, True)`), or when the top BM25 score divided by the number of distinct question words is below `tau`. Use `search(query, 1)`, which returns the top index and all scores.",
'''def refuse(query, tau=1.5):
    return ...

print(refuse("what is the capital of Australia"), refuse(Q[0]["question"]))''',
'''try:
    ra = sum(refuse(q["question"]) for q in Q); ru = sum(refuse(u["question"]) for u in U)
    want = R["sweep_combined"][2]
    if (60 - ra, 30 - ru) == (want["answered"], want["answered_unanswerable"]) and refuse("what is the capital of Australia") is True:
        print(f"Right: it refuses {ra} of 60 answerable and {ru} of 30 unanswerable questions, the τ = 1.5 row. Put this before the answer step so a refused question costs no model time.")
    else:
        print(f"Not yet: it refused {ra} answerable and {ru} unanswerable; the τ = 1.5 row refuses {60 - want['answered']} and {30 - want['answered_unanswerable']}. Divide by len(set(tokens(query))).")
except (TypeError, ValueError, IndexError):
    print("Not yet: return True or False.")''',
'''def refuse(query, tau=1.5):
    if unknown(query, True): return True
    idx, sc = search(query, 1)
    return float(sc[idx[0]]) / max(1, len(set(tokens(query)))) < tau'''),
(11, "weight the words by rarity",
 "One wrong word among ten barely moves a plain share. Write `weighted_share(sentence, chunk_text)`: the sum of `bm.idf.get(w, 0)` over the sentence's words (from `tokens`) found in the chunk, divided by the sum over all its words (return 1.0 for a sentence with no words).",
'''def weighted_share(sentence, chunk_text):
    return ...

print(weighted_share(pairs[0][0], C[pairs[0][1]]["text"]))''',
'''try:
    ok = all(abs(weighted_share(t, C[i]["text"]) - 1.0) < 1e-9 for t, i in pairs)
    rng.seed(83); caught = n = 0; plain = 0
    for t, i in pairs:
        d = damaged("word", t, i)
        if d is None: continue
        n += 1; caught += weighted_share(d[0], C[d[1]]["text"]) < 0.8; plain += support(d[0], C[d[1]]["text"], 0.8)[0] < 0.8
    if ok and caught > plain:
        print(f"Right: copied sentences still score 1.0, and at 0.8 it catches {caught} of {n} swapped words against {plain} for the plain share alone. Rare words carry the facts, so weighting by rarity makes one wrong fact count.")
    else:
        print(f"Not yet: copied sentences must score exactly 1.0 ({ok}), and it should catch more than {plain} swaps (it caught {caught}).")
except (TypeError, ZeroDivisionError, KeyError):
    print("Not yet: return a number between 0 and 1.")''',
'''def weighted_share(sentence, chunk_text):
    cw = set(tokens(chunk_text)); sw = tokens(sentence)
    tot = sum(bm.idf.get(w, 0) for w in sw)
    return 1.0 if tot == 0 else sum(bm.idf.get(w, 0) for w in sw if w in cw) / tot'''),
]
