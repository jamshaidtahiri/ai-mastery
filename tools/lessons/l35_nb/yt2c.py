try:
    raw4, dims4, kind4 = tensor_bytes(G, "blk.0.attn_q.weight")
    w4 = decode_q4_0(raw4)
    gap = np.abs(w4 - w8).mean() / np.abs(w8).mean()
    print(f"{kind4}: {len(raw4)} bytes -> {w4.size} weights; average difference from the 8-bit copy {100 * gap:.1f}%")
    if w4.size == w8.size and gap < 0.15:
        print("Right: & 15 keeps the low four bits and >> 4 the high four. 4-bit weights sit within about 8% of the 8-bit ones, in about half the bytes.")
    else:
        print("Not yet: the numbers do not match the 8-bit copy. Use qs & 15 for the low half and qs >> 4 for the high half.")
except (TypeError, NameError, ValueError):
    print("Not yet: run the cell above first, and fill in low = qs & 15 and high = qs >> 4.")
