try:
    S = cosine_matrix(pos)
    if S.shape == (16, 16) and np.allclose(np.diag(S), 1):
        rc = [(r, c) for r in range(4) for c in range(4)]
        dist = lambda i, j: abs(rc[i][0] - rc[j][0]) + abs(rc[i][1] - rc[j][1])
        near = np.mean([S[i, j] for i in range(16) for j in range(16) if dist(i, j) == 1])
        far = np.mean([S[i, j] for i in range(16) for j in range(16) if dist(i, j) >= 4])
        print(f"Right: every position matches itself (1.0). Neighbours average {near:.3f}, patches 4 or more steps apart {far:.3f}.")
        print("The paper's big models learn that neighbours look alike; ours, trained on 1,078 digits, has not.")
    else:
        print("Not yet: each row should be divided by its own length, so the diagonal is all ones.")
except (TypeError, NameError, ValueError, AttributeError):
    print("Not yet: run the cell above first, and replace the ... with E / np.linalg.norm(E, axis=1, keepdims=True).")
