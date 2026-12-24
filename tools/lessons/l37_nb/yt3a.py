def needs_check(probs, threshold=0.7):
    return len(probs) == 0 or min(probs) < threshold
