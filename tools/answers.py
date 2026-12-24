"""Spread the right answers evenly over A to D.

balance(quiz, seed) takes a lesson's quiz dict ({"q1": [...], "final": [...]})
where each question is [text, options, right_index, why_right, reasons_for_wrong]
(the notebook form may have only the first four). It moves each right option to a
target letter by swapping it with the option already there, and swaps the matching
reasons too, so every reason still sits beside its own choice. Targets come in
shuffled blocks of A, B, C, D, so a lesson's letters are even and hard to guess.

check(quiz) returns a list of problems: a letter used far more or less than its
share, or the same letter three times in a row. tools/check.py runs it on every
lesson page.
"""
import random

def _targets(n, seed):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        block = [0, 1, 2, 3]
        rng.shuffle(block)
        while block in ([0, 1, 2, 3], [3, 2, 1, 0]):   # no A B C D runs a learner could spot
            rng.shuffle(block)
        # avoid a block starting with the letter the last block ended on
        if out and block[0] == out[-1]:
            block[0], block[1] = block[1], block[0]
        out += block
    return out[:n]

def _move(q, t):
    q = list(q)
    opts = list(q[1]); r = q[2]
    if len(opts) != 4 or r == t:
        q[2] = r if len(opts) != 4 else t
        return q
    opts[r], opts[t] = opts[t], opts[r]
    q[1] = opts
    if len(q) > 4 and q[4] is not None:
        rs = list(q[4]); rs[r], rs[t] = rs[t], rs[r]
        q[4] = rs
    q[2] = t
    return q

def balance(quiz, seed):
    if isinstance(quiz, list):
        tg = _targets(len(quiz), seed)
        return [_move(q, t) for q, t in zip(quiz, tg)]
    # the quick checks through the page are one group, the final quiz another,
    # so the final quiz (also used in the notebook) is even on its own
    out = {k: list(quiz[k]) for k in quiz}
    for g, keys in enumerate(([k for k in quiz if k != "final"], [k for k in quiz if k == "final"])):
        flat = [(k, i) for k in keys for i in range(len(quiz[k]))]
        for (k, i), t in zip(flat, _targets(len(flat), seed * 10 + g)):
            out[k][i] = _move(quiz[k][i], t)
    return out

def check(quiz):
    if isinstance(quiz, dict):
        groups = [[q for k in quiz if k != "final" for q in quiz[k]], quiz.get("final", [])]
        return [p for g in groups for p in check(g)]
    qs = quiz
    four = [q for q in qs if len(q[1]) == 4]
    n = len(four); probs = []
    if n < 4:
        return probs
    counts = [sum(1 for q in four if q[2] == p) for p in range(4)]
    lo, hi = n // 4 - 1, -(-n // 4) + 1
    for p, c in enumerate(counts):
        if c < max(lo, 1) or c > hi:
            probs.append(f"letter {'ABCD'[p]} is right {c} times of {n} (want {max(lo,1)} to {hi})")
    run = 1
    for a, b in zip(four, four[1:]):
        run = run + 1 if a[2] == b[2] else 1
        if run >= 3:
            probs.append(f"letter {'ABCD'[b[2]]} is right {run} times in a row")
            break
    for q in qs:
        if len(q) > 4 and q[4] is not None and q[4][q[2]] is not None:
            probs.append(f"the right option has a wrong-answer reason: {q[0][:50]}")
    return probs


def _vis(s):
    import re, html as _h
    return len(_h.unescape(re.sub(r"<[^>]+>", "", s)).strip())

def longest_right(qs):
    """How many questions give themselves away because the right option is strictly the longest."""
    n = 0
    for q in qs:
        lens = [_vis(o) for o in q[1]]
        r = lens[q[2]]
        if all(r > l for j, l in enumerate(lens) if j != q[2]):
            n += 1
    return n

def length_check(quiz):
    """Lesson quiz: the right option may be strictly the longest in at most 3 of 8 questions (37.5%).
    Quick checks across the page: the same share at most."""
    probs = []
    groups = ([("final", quiz.get("final", [])), ("quick checks", [q for k in quiz if k != "final" for q in quiz[k]])]
              if isinstance(quiz, dict) else [("quiz", quiz)])
    for name, qs in groups:
        if not qs: continue
        k = longest_right(qs)
        if k > len(qs) * 3 / 8:
            probs.append(f"{name}: the right option is strictly the longest in {k} of {len(qs)} (at most {int(len(qs) * 3 / 8)})")
    return probs
