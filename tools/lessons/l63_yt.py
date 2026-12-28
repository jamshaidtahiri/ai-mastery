YT = [
(3, "the history of one fact",
 "Write `history(notes, about)`: the list of `(day, value)` for one drone and fact, oldest first, such as `history(notes, (\"d4\", \"battery\"))`. The last entry is the answer a question should get.",
'''def history(notes, about):
    return ...

print(history(notes, ("d4", "battery")))''',
'''try:
    ok = all(history(nn, a) == [(n["day"], n["value"]) for n in nn if n["about"] == a] for nn, qq in STORES[:5] for a in [q["about"] for q in qq])
    ok = ok and all(history(nn, q["about"])[-1][1] == q["answer"] for nn, qq in STORES for q in qq)
    if ok:
        print("Right: and the last value is the answer for every one of the 600 questions. A memory that keeps this list per key is a key-value store with its history kept.")
    else:
        print("Not yet. Return [(n['day'], n['value']) for n in notes if n['about'] == about]; the notes are already in order.")
except (TypeError, KeyError, IndexError):
    print("Not yet: return a list of (day, value) pairs.")''',
'''def history(notes, about):
    return [(n["day"], n["value"]) for n in notes if n["about"] == about]'''),
(5, "forget a drone",
 "The workshop sells drone d6 and asks the agent to forget it. Write `forget(store, drone)`: a new store without any note that mentions that drone, by its facts or in its text, with every other note kept. Then check that search can no longer find it.",
'''def forget(store, drone):
    return ...

kept = forget(notes, "d6"); b6 = BM25([n["text"] for n in kept])
print(len(notes), "->", len(kept), "notes;", len(search(kept, {"q": "Who is the pilot for d6?"}, 5, b6)), "found for d6")''',
'''try:
    import re as _re
    for nn, _ in STORES[:5]:
        kept = forget(nn, "d6")
        mention = lambda n: n["about"] is not None and n["about"][0] == "d6" or _re.search(r"\\bd6\\b", n["text"]) is not None
        assert all(not mention(n) for n in kept) and len(kept) == sum(not mention(n) for n in nn) and len(forget(nn, "d6")) == len(kept)
    kept = forget(notes, "d6"); b6 = BM25([n["text"] for n in kept])
    if all(n["about"] is None or n["about"][0] != "d6" for n in search(kept, {"q": "Who is the pilot for d6?"}, 5, b6)):
        print("Right: no note about d6 is left, and a fresh index cannot find what was removed. Rebuild or update the index whenever you delete, or search will still find it.")
    else:
        print("Not yet: a note about d6 is still found.")
except AssertionError:
    print("Not yet. Keep a note only if its about is not d6 and re.search(r'\\\\bd6\\\\b', text) finds nothing; the word boundary stops d6 matching d60.")
except (TypeError, KeyError, AttributeError):
    print("Not yet: return a list of notes.")''',
'''import re
def forget(store, drone):
    return [n for n in store if not ((n["about"] and n["about"][0] == drone) or re.search(rf"\\b{drone}\\b", n["text"]))]'''),
]
