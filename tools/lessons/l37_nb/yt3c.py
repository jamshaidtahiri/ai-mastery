try:
    ok = needs_check([0.99, 0.98]) is False or needs_check([0.99, 0.98]) == False
    if ok and needs_check([0.99, 0.4]) and needs_check([]) and not needs_check([0.75], 0.7) and needs_check([0.75], 0.8):
        print(f"Right: {sum(bool(f) for f in flag_junk)} of 10 pure-noise pictures flagged, {sum(bool(f) for f in flag_real)} of 20 real labels. On the 1,000 test labels the course measured: this rule at 0.7 flags every pure-noise picture, 60% of the wrong readings, and 3% of the right ones.")
    elif not needs_check([]):
        print("Not yet: an empty reading has nothing to trust. Return True when probs is empty.")
    else:
        print("Not yet: return True when any character's probability is below the threshold: min(probs) < threshold.")
except (TypeError, NameError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with len(probs) == 0 or min(probs) < threshold.")
