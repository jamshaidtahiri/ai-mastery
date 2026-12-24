YT = [
(3, "int8 round trip as a function",
 "Package section 2 into `int8_round_trip`: pick the scale from the largest weight, round to whole steps, then turn back into ordinary numbers.",
'''def int8_round_trip(w):
    s = w.abs().max() / 127
    q = ...                          # round w / s to whole numbers, kept between -127 and 127
    return q * s

print(int8_round_trip(torch.tensor([0.421, -1.27, 0.053, 0.904, -0.338])))''',
'''try:
    out = int8_round_trip(w); big = torch.tensor([0.01, 0.02, 50.0]); out2 = int8_round_trip(big)
    if torch.allclose(out, back, atol=1e-6) and float(out2[0]) == 0.0:
        print(f"Right: the same numbers as section 2. With one outlier of 50, the scale grows to {50 / 127:.3f} and 0.01 and 0.02 both round to 0: one big weight ruins the rest, which is why per-row scales help.")
    else:
        print(f"Not yet: got {out}. q = torch.round(w / s).clamp(-127, 127).")
except (TypeError, ValueError, AttributeError, RuntimeError):
    print("Not yet: run the cell above first, and replace the ... with torch.round(w / s).clamp(-127, 127).")''',
'''def int8_round_trip(w):
    s = w.abs().max() / 127
    q = torch.round(w / s).clamp(-127, 127)
    return q * s'''),
(7, "how many levels a format has",
 "Symmetric b-bit rounding uses whole numbers from −(2^(b−1)−1) to 2^(b−1)−1. Complete `levels`: how many distinct values that gives.",
'''def levels(bits):
    qmax = 2 ** (bits - 1) - 1
    return ...                       # from -qmax to qmax, zero included

print([levels(b) for b in (8, 4, 2)])''',
'''try:
    a = [int(levels(b)) for b in (8, 4, 3, 2)]
    if a == [255, 15, 7, 3]:
        print("Right: 255, 15, 7 and 3 levels. At 2 bits a weight can only be -s, 0 or +s, which is why the 2-bit rows above fall apart.")
    else:
        print(f"Not yet: got {a}, expected [255, 15, 7, 3]. Return 2 * qmax + 1.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with 2 * qmax + 1.")''',
'''def levels(bits):
    qmax = 2 ** (bits - 1) - 1
    return 2 * qmax + 1'''),
]
