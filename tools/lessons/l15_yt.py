YT = [
(1, "test an estimate before you trust it",
 "A* is sure to find the cheapest route only if no estimate is too high. Complete `too_high`: the places where an estimate is above the true minutes to the Clinic.",
'''def too_high(h, true):
    return [place for place in h if ...]    # estimate above the true cost

print(too_high(H, true))''',
'''try:
    a = list(too_high(H, true)); bad_h = dict(H, F=8); b = list(too_high(bad_h, true))
    if a == [] and b == ["F"]:
        print("Right: no place is over-estimated, so A* with H is safe. Push the Farm's estimate to 8 and the Farm is flagged: A* could then skip the cheapest route through it.")
    else:
        print(f"Not yet: got {a} and {b}, expected [] and ['F']. The condition is h[place] > true[place].")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cell above first, and replace the ... with h[place] > true[place].")''',
'''def too_high(h, true):
    return [place for place in h if h[place] > true[place]]'''),
(7, "Manhattan distance, written out",
 "Write the Manhattan estimate as a loop: for every tile (not the blank), the rows plus the columns it is away from its home. Tile v belongs at row (v−1)//3, column (v−1)%3.",
'''def my_manhattan(s):
    total = 0
    for i, v in enumerate(s):
        if v == 0:
            continue                 # the blank does not count
        r, c = divmod(i, 3)          # where the tile is now
        hr, hc = ...                 # where tile v belongs
        total += abs(r - hr) + abs(c - hc)
    return total

print(my_manhattan(START))''',
'''try:
    tests = [START, GOAL, (1, 2, 3, 4, 5, 6, 7, 0, 8), (8, 7, 6, 5, 4, 3, 2, 1, 0)]
    if all(my_manhattan(t) == manhattan(t) for t in tests):
        print(f"Right: {my_manhattan(START)} at the start, 0 at the goal. Each move slides one tile one square, so this never over-estimates, and it is never below the misplaced-tile count either.")
    else:
        print(f"Not yet: got {my_manhattan(START)}, expected {manhattan(START)}. hr, hc = divmod(v - 1, 3).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with divmod(v - 1, 3).")''',
'''def my_manhattan(s):
    total = 0
    for i, v in enumerate(s):
        if v == 0:
            continue
        r, c = divmod(i, 3)
        hr, hc = divmod(v - 1, 3)
        total += abs(r - hr) + abs(c - hc)
    return total'''),
]
