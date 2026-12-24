counts = {}
for name, dims, t, off in G["tensors"]: counts[TTYPES[t][0]] = counts.get(TTYPES[t][0], 0) + 1
print("tensor types in the 'Q4_0' file:", counts)
for name, dims, t, off in G["tensors"]:
    if TTYPES[t][0] in ("F16", "Q8_0"): print(f"  {name:24s} rows of {dims[0]} numbers -> {TTYPES[t][0]}")
