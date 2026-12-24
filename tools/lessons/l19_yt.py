YT = [
(1, "a neuron as a function",
 "Package section 1 into `neuron`: weighted sum plus bias, then the activation you pass in.",
'''def neuron(x, w, b, act):
    z = ...                          # weighted sum of the inputs, plus the bias
    return act(z)

print(neuron(x, w, b, relu), neuron(np.array([1.0, 2.0]), np.array([-1.0, 0.2]), 0.1, relu))''',
'''try:
    a = float(neuron(x, w, b, relu)); c = float(neuron(np.array([1.0, 2.0]), np.array([-1.0, 0.2]), 0.1, relu)); d = float(neuron(x, w, b, sigmoid))
    if abs(a - relu(z)) < 1e-9 and abs(c) < 1e-9 and abs(d - sigmoid(z)) < 1e-9:
        print(f"Right: ReLU gives {a:.2f}. The second neuron's sum is -0.5, so ReLU stays silent at 0: that neuron does not fire for this input.")
    else:
        print(f"Not yet: got {a} and {c}. z = w @ x + b.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with w @ x + b.")''',
'''def neuron(x, w, b, act):
    z = w @ x + b
    return act(z)'''),
(10, "how much memory a network needs",
 "Use `params` to work out memory in other number formats. Complete `megabytes`: parameters times bytes per number, divided by 1,000,000.",
'''def megabytes(sizes, bytes_per_number=4):
    return ...                       # params(sizes) times bytes per number, in millions

print(megabytes((784, 128, 10)), megabytes((784, 128, 10), 1))''',
'''try:
    a = float(megabytes((784, 128, 10))); c = float(megabytes((784, 128, 10), 1)); big = float(megabytes((4096, 4096, 4096), 2))
    if abs(a - 101770 * 4 / 1e6) < 1e-9 and abs(c - 0.10177) < 1e-9:
        print(f"Right: {a:.3f} MB in float32, {c:.3f} MB in int8. Two 4096-wide layers in float16 take {big:.1f} MB: this sum tells you whether a model fits a small board before you try it.")
    else:
        print(f"Not yet: got {a} and {c}, expected {101770 * 4 / 1e6:.3f} and 0.102. Return params(sizes) * bytes_per_number / 1e6.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with params(sizes) * bytes_per_number / 1e6.")''',
'''def megabytes(sizes, bytes_per_number=4):
    return params(sizes) * bytes_per_number / 1e6'''),
]
