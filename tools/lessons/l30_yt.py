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
]
