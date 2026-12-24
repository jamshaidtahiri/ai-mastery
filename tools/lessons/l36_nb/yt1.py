def patches(img, p):
    """Cut a square picture into p x p patches, row by row, each flattened: (number of patches, p*p)."""
    n = img.shape[0] // p
    return ...                                # reshape to (n, p, n, p), swap the middle axes, then flatten each patch

print(patches(Xte[0], 4))
