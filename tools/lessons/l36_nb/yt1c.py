try:
    a, b = patches(Xte[0], 2), patches(Xte[0], 4)
    if a.shape == (16, 4) and np.allclose(a, P) and b.shape == (4, 16) and np.allclose(b[1], Xte[0][:4, 4:].reshape(-1)):
        print("Right: 2 x 2 patches give 16 tokens of 4 numbers, 4 x 4 patches give 4 tokens of 16; the second 4 x 4 patch is the top-right corner.")
    else:
        print(f"Not yet: got shapes {getattr(a, 'shape', a)} and {getattr(b, 'shape', b)}. Use img.reshape(n, p, n, p).transpose(0, 2, 1, 3).reshape(n * n, p * p).")
except (TypeError, NameError, ValueError, AttributeError):
    print("Not yet: run the cells above first, and replace the ... with img.reshape(n, p, n, p).transpose(0, 2, 1, 3).reshape(n * n, p * p).")
