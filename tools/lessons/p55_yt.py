YT = [
(1, "centre plus residual",
 "Write `split(v)`: for one unit vector `v`, return the number of its nearest centre in `Cn` (largest dot product) and the residual `v - Cn[that number]`. Adding the two back must give `v` exactly.",
'''def split(v):
    j = ...                      # the nearest centre's number
    return j, ...                # and the residual

j, r = split(TV[0]); print(j, np.round(np.linalg.norm(r), 3))''',
'''try:
    ok = True
    for i in (0, 10, 500, 3000):
        j, r = split(TV[i]); ok &= int(j) == int(np.argmax(Cn @ TV[i])) and np.allclose(Cn[j] + r, TV[i])
    if ok:
        j, r = split(TV[0]); print(f"Right: centre {j}, residual length {np.linalg.norm(r):.2f}. Averaged over all vectors the residual is {np.mean(np.linalg.norm(res, axis=1)):.2f} long against the vector's 1.0: these LSA word vectors cluster less tightly than ColBERT's, which is why the residual bits matter so much here.")
    else:
        print("Not yet. j = int(np.argmax(Cn @ v)); return j, v - Cn[j].")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first. j = int(np.argmax(Cn @ v)); return j, v - Cn[j].")''',
'''def split(v):
    j = int(np.argmax(Cn @ v))
    return j, v - Cn[j]'''),
(3, "the paper's index sizes",
 "The paper's MS MARCO index is 16 GiB at 1 bit and 25 GiB at 2 bits, 4.5 GiB of it the inverted list. Write `vectors_in_billions(total_gib, list_gib, bytes_per_vector)`: how many billion token vectors that leaves room for. Do the 1-bit and 2-bit answers agree?",
'''def vectors_in_billions(total_gib, list_gib, bytes_per_vector):
    return ...                   # (total - list) in bytes, divided by bytes per vector, in billions

print(round(vectors_in_billions(16, 4.5, 20), 2), round(vectors_in_billions(25, 4.5, 36), 2))''',
'''try:
    a = vectors_in_billions(16, 4.5, 20); b = vectors_in_billions(25, 4.5, 36)
    if abs(a - (16 - 4.5) * 2**30 / 20 / 1e9) < 1e-9 and abs(b - (25 - 4.5) * 2**30 / 36 / 1e9) < 1e-9:
        print(f"Right: about {a:.2f} and {b:.2f} billion. The two agree to within rounding of the paper's sizes: some 600 million token vectors in the index.")
    else:
        print("Not yet. Return (total_gib - list_gib) * 2**30 / bytes_per_vector / 1e9.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with (total_gib - list_gib) * 2**30 / bytes_per_vector / 1e9.")''',
'''def vectors_in_billions(total_gib, list_gib, bytes_per_vector):
    return (total_gib - list_gib) * 2**30 / bytes_per_vector / 1e9'''),
]
