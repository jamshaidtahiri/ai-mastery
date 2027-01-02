YT = [
(1, "numbers up to 9,999",
 "Extend `say_number` so the voice can read years and distances in thousands. Use it for the rest after the thousands.",
'''def say_big(n):
    if n < 1000:
        return say_number(n)
    head = say_number(n // 1000) + " thousand"
    rest = n % 1000
    return head if rest == 0 else head + ...   # a space, then the rest in words (use "and" before a rest under 100)

print(say_big(2026), say_big(3000), say_big(1250))''',
'''try:
    a = (say_big(2026), say_big(3000), say_big(1250), say_big(45))
    if a == ("two thousand and twenty six", "three thousand", "one thousand two hundred and fifty", "forty five"):
        print("Right: 'two thousand and twenty six'. Text normalisation like this decides how a TTS voice reads numbers, dates and units before any sound is made.")
    else:
        print(f"Not yet: got {a}. Use (' and ' if rest < 100 else ' ') + say_number(rest).")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first, and replace the ... with (' and ' if rest < 100 else ' ') + say_number(rest).")''',
'''def say_big(n):
    if n < 1000:
        return say_number(n)
    head = say_number(n // 1000) + " thousand"
    rest = n % 1000
    return head if rest == 0 else head + (" and " if rest < 100 else " ") + say_number(rest)'''),
(7, "how often the detector is right",
 "Complete `vad_scores`: the share of frames marked correctly, and the share of real speech frames that were caught.",
'''def vad_scores(on, truth):
    on, truth = np.asarray(on, bool), np.asarray(truth, bool)
    accuracy = (on == truth).mean()
    caught = ...                     # of the speech frames, the share marked speech
    return accuracy, caught

print(vad_scores(vad(sig)[1], truth))''',
'''try:
    acc_, caught_ = vad_scores(vad(sig)[1], truth); a2, c2 = vad_scores([1, 1, 0, 0], [1, 0, 0, 1])
    if abs(a2 - 0.5) < 1e-9 and abs(c2 - 0.5) < 1e-9 and 0 <= caught_ <= 1:
        print(f"Right: {acc_:.0%} of frames right and {caught_:.0%} of speech caught. The hold time trades a few extra 'speech' frames after each word for not cutting the speaker off.")
    else:
        print(f"Not yet: got ({a2}, {c2}) on the small test, expected (0.5, 0.5). caught = on[truth].mean().")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first, and replace the ... with on[truth].mean().")''',
'''def vad_scores(on, truth):
    on, truth = np.asarray(on, bool), np.asarray(truth, bool)
    accuracy = (on == truth).mean()
    caught = on[truth].mean()
    return accuracy, caught'''),
(11, "the next chunk boundary",
 "Write `next_boundary(t, chunk)`: the first chunk boundary at or after time `t` (both in seconds), for one number. A full-duplex model can only start or stop speaking there. Then use it: you stop at 1.7 s; how long until a model with 1.0 s chunks, and one with 0.2 s chunks, may answer?",
'''import math
def next_boundary(t, chunk):
    ...

for c in (1.0, 0.2):
    print(c, "s chunks: may answer at", next_boundary(1.7, c), "s")''',
'''import math
try:
    tests = [(1.7, 1.0, 2.0), (1.7, 0.2, 1.8), (2.0, 1.0, 2.0), (0.05, 0.1, 0.1), (2.1, 0.3, 2.1)]
    got = [next_boundary(t, c) for t, c, _ in tests]
    if all(g is not None and abs(g - w) < 1e-9 for g, (_, _, w) in zip(got, tests)):
        print("Right: 2.0 s and 1.8 s, so 0.3 s and 0.1 s after you stop. A stop exactly on a boundary waits nothing. Shorter chunks answer sooner, but each chunk is one more step of a large model.")
    elif got[0] is not None and abs(got[0] - 1.0) < 1e-9:
        print("Not yet: that rounds down, to a boundary already past. Use math.ceil, not math.floor or int.")
    elif got[4] is not None and abs(got[4] - 2.4) < 1e-9:
        print("Not yet: 2.1 is exactly 7 chunks of 0.3 s, but 2.1 / 0.3 comes out as 7.000000000000001 in floating point, and ceil makes it 8. Round t / chunk to 9 places before math.ceil.")
    else:
        print(f"Not yet: got {got}. Count the chunks up to t, rounded up with math.ceil, and multiply by chunk.")
except TypeError:
    print("Not yet: return a number.")''',
'''import math
def next_boundary(t, chunk):
    return math.ceil(round(t / chunk, 9)) * chunk'''),
]
