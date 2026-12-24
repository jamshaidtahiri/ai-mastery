YT = [
(1, "output size of a convolution",
 "A filter of size k with padding p and stride s turns an n-pixel side into (n + 2p − k) // s + 1 pixels. Complete `conv_out`.",
'''def conv_out(n, k, p=0, s=1):
    return ...

print(conv_out(5, 3), conv_out(8, 3, p=1), conv_out(224, 7, p=3, s=2))''',
'''try:
    a = (conv_out(5, 3), conv_out(8, 3, p=1), conv_out(224, 7, p=3, s=2))
    if a == (3, 8, 112):
        print("Right: 3 (the 3 x 3 output above), 8 (padding 1 keeps the size) and 112 (a common first layer halves a 224-pixel camera picture).")
    else:
        print(f"Not yet: got {a}, expected (3, 8, 112). Return (n + 2 * p - k) // s + 1.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with (n + 2 * p - k) // s + 1.")''',
'''def conv_out(n, k, p=0, s=1):
    return (n + 2 * p - k) // s + 1'''),
(5, "parameters of a convolution layer",
 "Each output channel has one k × k filter per input channel, plus one bias. Complete `conv_params` and check it against PyTorch.",
'''def conv_params(c_in, c_out, k):
    return ...

print(conv_params(1, 8, 3), conv_params(8, 16, 3))''',
'''try:
    a = (conv_params(1, 8, 3), conv_params(8, 16, 3)); big = conv_params(256, 256, 3)
    torch_says = (sum(p.numel() for p in nn.Conv2d(1, 8, 3).parameters()), sum(p.numel() for p in nn.Conv2d(8, 16, 3).parameters()))
    if a == torch_says == (80, 1168):
        print(f"Right: 80 and 1,168, as PyTorch counts. The count does not depend on picture size, which is why a CNN stays small; a 256-to-256 layer has {big:,}.")
    else:
        print(f"Not yet: got {a}, expected {torch_says}. Return c_in * c_out * k * k + c_out.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with c_in * c_out * k * k + c_out.")''',
'''def conv_params(c_in, c_out, k):
    return c_in * c_out * k * k + c_out'''),
]
