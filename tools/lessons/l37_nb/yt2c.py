try:
    got = [edit_distance("BATT 01", "BATT 01"), edit_distance("ISVBH", "ISWBH"), edit_distance("WOMQEL", "WOMYQEL"), edit_distance("", "ABC"), edit_distance("ABCD", "BCDA")]
    if got == [0, 1, 1, 3, 2]:
        preds = [read(CLEAN, p)[0] for p in PICS]
        print(f"Right: one swap, one missing letter, three insertions, and a shifted word costs 2. The clean reader's error rate on the 40 practice pictures: {cer(preds, TEXTS):.1%}.")
    else:
        print(f"Not yet: got {got}, expected [0, 1, 1, 3, 2]. The new d[j] is min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb)).")
except (TypeError, NameError):
    print("Not yet: run the cell above first, and replace the ... with min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb)).")
