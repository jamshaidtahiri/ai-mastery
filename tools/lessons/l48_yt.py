YT = [
(1, "grow a round obstacle",
 "Write `clear_of_circle(x, y, cx, cy, r, rad)`: True when a drone of radius `rad` centred at (x, y) does not touch a round obstacle of radius `r` at (cx, cy). Grow the obstacle by the drone's radius and test the centre as a point.",
'''def clear_of_circle(x, y, cx, cy, r, rad):
    return ...

print(clear_of_circle(10, 3.5, 12, 3.5, 1.2, 0.3), clear_of_circle(10, 3.5, 12, 3.5, 1.2, 0.9))''',
'''try:
    a = clear_of_circle(10, 3.5, 12, 3.5, 1.2, 0.3); b = clear_of_circle(10, 3.5, 12, 3.5, 1.2, 0.9)
    c = clear_of_circle(12, 5.0, 12, 3.5, 1.2, 0.3)
    if a is True or a == True:
        if not b and not c:
            print("Right: 2 m from the centre clears 1.2 + 0.3 = 1.5 m, but not 1.2 + 0.9 = 2.1 m; and 1.5 m away is touching, which counts as not clear.")
        else:
            print("Not yet. Return (x - cx) ** 2 + (y - cy) ** 2 > (r + rad) ** 2.")
    else:
        print("Not yet. Return (x - cx) ** 2 + (y - cy) ** 2 > (r + rad) ** 2.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with (x - cx) ** 2 + (y - cy) ** 2 > (r + rad) ** 2.")''',
'''def clear_of_circle(x, y, cx, cy, r, rad):
    return (x - cx) ** 2 + (y - cy) ** 2 > (r + rad) ** 2'''),
(5, "the nearest node",
 "The RRT spends much of its time finding the tree's node nearest to a random point. Write `nearest(nodes, q)` with NumPy: the index of the row of `nodes` (an array of points) closest to `q`.",
'''def nearest(nodes, q):
    nodes = np.asarray(nodes)
    return ...                       # index of the smallest squared distance

print(nearest([(0, 0), (3, 4), (1, 1)], (2.5, 3.0)))''',
'''try:
    rng = np.random.default_rng(1); pts = rng.random((500, 2)) * 20; q = (7.3, 11.1)
    want = min(range(500), key=lambda k: (pts[k][0] - q[0]) ** 2 + (pts[k][1] - q[1]) ** 2)
    if int(nearest([(0, 0), (3, 4), (1, 1)], (2.5, 3.0))) == 1 and int(nearest(pts, q)) == want:
        print("Right: one line of NumPy compares the point with every node at once. Real planners go further with a k-d tree, which skips most of them.")
    else:
        print("Not yet. Return int(np.argmin(((nodes - np.asarray(q)) ** 2).sum(axis=1))).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with int(np.argmin(((nodes - np.asarray(q)) ** 2).sum(axis=1))).")''',
'''def nearest(nodes, q):
    nodes = np.asarray(nodes)
    return int(np.argmin(((nodes - np.asarray(q)) ** 2).sum(axis=1)))'''),
(7, "one straight run",
 "From a stop, the drone speeds up at 2 m/s² to at most 3 m/s, cruises, and slows down to a stop. Write `run_time(L)`: the seconds for a straight run of L metres. A short run never reaches 3 m/s: it speeds up for half the distance and slows down for the other half.",
'''def run_time(L, vmax=3.0, amax=2.0):
    ramp = vmax ** 2 / amax                 # metres used speeding up and slowing down together
    if L >= ramp:
        return ...                          # time on the two ramps plus time cruising
    return 2 * math.sqrt(L / amax)

print(round(run_time(10), 3), round(run_time(2), 3))''',
'''try:
    a, b = run_time(10), run_time(2)
    if abs(a - (3.0 + 5.5 / 3)) < 1e-9 and abs(b - 2.0) < 1e-9:
        print(f"Right: {a:.2f} s for 10 m and {b:.2f} s for 2 m. Five 2 m hops take 10 s, the 10 m run 4.8 s: that is why stops cost so much.")
    else:
        print(f"Not yet: got {a}. Return 2 * vmax / amax + (L - ramp) / vmax.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with 2 * vmax / amax + (L - ramp) / vmax.")''',
'''def run_time(L, vmax=3.0, amax=2.0):
    ramp = vmax ** 2 / amax
    if L >= ramp:
        return 2 * vmax / amax + (L - ramp) / vmax
    return 2 * math.sqrt(L / amax)'''),
]
