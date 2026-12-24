YT = [
(1, "backprop through one neuron, again",
 "Write the backward pass of section 1 as a function: it returns dL/dw and dL/db for a sigmoid neuron with squared error.",
'''def grads(x, w, b, t):
    y = sigmoid(w * x + b)
    dL_dz = ...                      # 2 (y - t) times the sigmoid's slope y (1 - y)
    return dL_dz * x, dL_dz

print(grads(1.5, 0.8, -0.2, 1.0))''',
'''try:
    gw, gb = grads(1.5, 0.8, -0.2, 1.0); f = lambda ww: (sigmoid(ww * 2.0 + 0.3) - 0.0) ** 2
    num = (f(0.5 + 1e-6) - f(0.5 - 1e-6)) / 2e-6; gw2, _ = grads(2.0, 0.5, 0.3, 0.0)
    if abs(gw - dL_dw) < 1e-9 and abs(gb - dL_db) < 1e-9 and abs(gw2 - num) < 1e-6:
        print(f"Right: ({gw:.4f}, {gb:.4f}) as in section 1, and a new neuron matches the nudge test ({gw2:.5f}). Autograd in Lesson 21 does exactly this, for every weight at once.")
    else:
        print(f"Not yet: got ({gw}, {gb}), expected ({dL_dw:.4f}, {dL_db:.4f}). dL_dz = 2 * (y - t) * y * (1 - y).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with 2 * (y - t) * y * (1 - y).")''',
'''def grads(x, w, b, t):
    y = sigmoid(w * x + b)
    dL_dz = 2 * (y - t) * y * (1 - y)
    return dL_dz * x, dL_dz'''),
(8, "how a slope shrinks through layers",
 "Each sigmoid layer multiplies the slope by at most 0.25. Complete `slope_after`: the slope left after n layers if each passes on a fraction `per_layer`.",
'''def slope_after(n, per_layer=0.25):
    return ...

print(slope_after(1), slope_after(10))''',
'''try:
    a = float(slope_after(1)); c = float(slope_after(10)); r = float(slope_after(10, 1.0))
    if abs(a - 0.25) < 1e-12 and abs(c - 0.25 ** 10) < 1e-15 and abs(r - 1) < 1e-12:
        print(f"Right: after 10 sigmoid layers at most {c:.1e} of the slope reaches the first layer, so it barely learns. ReLU passes 1 where it is active, which is why deep networks use it.")
    else:
        print(f"Not yet: got {a} and {c}. Return per_layer ** n.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with per_layer ** n.")''',
'''def slope_after(n, per_layer=0.25):
    return per_layer ** n'''),
]
