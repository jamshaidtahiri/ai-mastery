def patches(img, p):
    n = img.shape[0] // p
    return img.reshape(n, p, n, p).transpose(0, 2, 1, 3).reshape(n * n, p * p)
