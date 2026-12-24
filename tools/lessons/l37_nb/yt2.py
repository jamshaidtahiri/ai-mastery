def edit_distance(a, b):
    """The fewest single-character insertions, deletions and swaps that turn a into b."""
    d = list(range(len(b) + 1))                  # row for the empty prefix of a
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], ...               # min of: delete, insert, keep or swap
    return d[-1]
def cer(preds, golds):
    """Character error rate: total edits over total characters of the true texts."""
    return sum(edit_distance(p, g) for p, g in zip(preds, golds)) / sum(len(g) for g in golds)
print(edit_distance("BATT 01", "BATT 01"), edit_distance("ISVBH", "ISWBH"), edit_distance("WOMQEL", "WOMYQEL"))
