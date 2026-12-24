YT = [
(7, "a rule against the numeric slope",
 "Use the shortcut rules of section 3 for f(x) = x³ − 2x. Complete `slope_rule`, then the check compares it with `numeric`.",
'''def slope_rule(x):
    """The derivative of x**3 - 2*x, from the power rule."""
    return ...

print(slope_rule(2))''',
'''try:
    f = lambda x: x ** 3 - 2 * x
    pts = [-2, -0.5, 0, 1, 2, 3.5]
    got = [float(slope_rule(p)) for p in pts]; want = [numeric(f, p) for p in pts]
    if np.allclose(got, want, atol=1e-4):
        print(f"Right: 3x² − 2, so the slope at 2 is {slope_rule(2):g}. The numeric slope agrees at every point, which is how you test a hand-written derivative.")
    else:
        print(f"Not yet: at x = 2 you gave {slope_rule(2)}, the numeric slope is {numeric(f, 2):.4f}. Each power drops by one and its old power multiplies: 3 * x**2 - 2.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with 3 * x**2 - 2.")''',
'''def slope_rule(x):
    return 3 * x**2 - 2'''),
(9, "the chain rule on a new function",
 "For y = (3x − 1)², write the slope by the chain rule: the outside slope times the inside slope.",
'''def dy_dx(x):
    u = 3 * x - 1                 # inside step
    outside = ...                 # dy/du for y = u**2
    inside = ...                  # du/dx for u = 3x - 1
    return outside * inside

try:
    print(dy_dx(1.0))
except TypeError:
    print("Fill in the ... above, then run this cell again.")''',
'''try:
    g = lambda x: (3 * x - 1) ** 2
    pts = [0.0, 1.0, 2.5, -1.0]
    got = [float(dy_dx(p)) for p in pts]; want = [numeric(g, p) for p in pts]
    if np.allclose(got, want, atol=1e-4):
        print(f"Right: 2u × 3 = 6(3x − 1), so {dy_dx(1.0):g} at x = 1. Backpropagation (Lesson 20) is this multiplication, done layer by layer.")
    else:
        print(f"Not yet: at x = 1 you gave {dy_dx(1.0)}, the numeric slope is {numeric(g, 1.0):.4f}. Outside: 2 * u. Inside: 3.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first. Outside is 2 * u and inside is 3.")''',
'''def dy_dx(x):
    u = 3 * x - 1
    outside = 2 * u
    inside = 3
    return outside * inside'''),
]
