def tokens(img_side, patch):
    """Tokens a ViT reads: one per patch, plus the class token."""
    return ...

for side, p in ((8, 2), (8, 4), (224, 16), (224, 8)):
    print(f"{side} x {side} picture, {p} x {p} patches: {tokens(side, p)} tokens")
