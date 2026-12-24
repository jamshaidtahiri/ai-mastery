try:
    a = np.array([[0.0, 0.0], [3.0, 4.0]]); B = np.array([[0.0, 1.0], [3.0, 0.0]])
    got = np.asarray(nearest_distance(a, B), float)
    if got.shape == (2,) and np.allclose(got, [1.0, 4.0]):
        print(f"Right. Generated digits sit a median {np.median(gen_d):.2f} from their nearest training digit; real unseen test digits sit {np.median(test_d):.2f} away. "
              f"{np.sum(gen_d < 1.0)} of {len(gen_d)} generated digits are near-copies (closer than 1.0). The model makes new digits rather than copying.")
    else:
        print(f"Not yet: got {got}, expected [1, 4]. Take all pairwise distances, then the smallest along the rows of B.")
except (TypeError, NameError, ValueError):
    print("Not yet: run the cell above first. One answer: np.sqrt(((a[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min(1).")
