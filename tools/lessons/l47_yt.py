YT = [
(3, "how fast a bias grows",
 "A constant bias b in the accelerometer, added up twice, puts the height off by ½ b t². Write `bias_drift(b, seconds)` and compare it with the measured drift.",
'''def bias_drift(b, seconds):
    return ...

print(bias_drift(0.05, 10), bias_drift(0.05, 60))''',
'''try:
    a, c = bias_drift(0.05, 10), bias_drift(0.05, 60)
    if abs(a - 2.5) < 1e-9 and abs(c - 90.0) < 1e-9:
        print(f"Right: {a:.1f} m after 10 s and {c:.0f} m after a minute from the bias alone; the simulation measured {abs(z_acc[1000] - Z[1000]):.1f} and {abs(z_acc[-1] - Z[-1]):.0f} m, the noise adding its own wander. Six times the time, 36 times the error.")
    else:
        print(f"Not yet: got {a} and {c}. Return 0.5 * b * seconds ** 2.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with 0.5 * b * seconds ** 2.")''',
'''def bias_drift(b, seconds):
    return 0.5 * b * seconds ** 2'''),
(7, "the correction step",
 "Complete `correct`: the gain K from the height spread P[0, 0] and the reading's variance r², then move x towards the reading and shrink P.",
'''def correct(x, P, reading, r):
    S = P[0, 0] + r * r
    K = ...                                   # a column: P[:, 0] / S
    return x + K * (reading - x[0]), P - np.outer(K, P[0])

x_new, P_new = correct(np.array([10.0, 0.0]), np.array([[4.0, 1.0], [1.0, 2.0]]), 12.0, 1.0)
print(x_new.round(3), P_new.round(3).tolist())''',
'''try:
    x_new, P_new = correct(np.array([10.0, 0.0]), np.array([[4.0, 1.0], [1.0, 2.0]]), 12.0, 1.0)
    if np.allclose(x_new, [11.6, 0.4]) and np.allclose(P_new, [[0.8, 0.2], [0.2, 1.8]]):
        print("Right: height 11.6 as in the worked example, and the speed moves too, to 0.4, through the 1.0 that links height and speed errors in P.")
    else:
        print("Not yet: got", x_new.round(3), ". K = P[:, 0] / S.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with P[:, 0] / S.")''',
'''def correct(x, P, reading, r):
    S = P[0, 0] + r * r
    K = P[:, 0] / S
    return x + K * (reading - x[0]), P - np.outer(K, P[0])'''),
(9, "throw out a wild reading",
 "A barometer can jump when the propellers blow on it. Write `believable(reading, x0, P00, r)`: True when the reading is within three spreads of the prediction, where the spread is the square root of P00 + r². Then run the filter on a flight with a 5 m spike.",
'''def believable(reading, x0, P00, r):
    return ...

def kalman_gated(acc, baro, q=0.3, r=0.3):
    F = np.array([[1, DT, -0.5 * DT * DT], [0, 1, -DT], [0, 0, 1]]); B = np.array([0.5 * DT * DT, DT, 0])
    x = np.zeros(3); P = np.diag([1.0, 1.0, 0.1]); Q = q**2 * np.outer(B, B) + np.diag([0, 0, 1e-8]); est = np.zeros(n)
    for k in range(n):
        x = F @ x + B * acc[k]; P = F @ P @ F.T + Q
        if not np.isnan(baro[k]) and believable(baro[k], x[0], P[0, 0], r):
            K = P[:, 0] / (P[0, 0] + r * r); x = x + K * (baro[k] - x[0]); P = P - np.outer(K, P[0])
        est[k] = x[0]
    return est

spiky = baro.copy(); spiky[1500] += 5.0                          # a 5 m jump at t = 15 s
print(np.abs(kalman_gated(acc, spiky) - Z)[1500:1600].max())''',
'''try:
    ok = believable(1.0, 1.0, 0.01, 0.3) and not believable(6.0, 1.0, 0.01, 0.3) and believable(1.85, 1.0, 0.0, 0.3) and not believable(1.95, 1.0, 0.0, 0.3)
    if ok:
        bad = np.abs(kalman(acc, spiky, with_bias=True)[0] - Z)[1500:1600].max(); good = np.abs(kalman_gated(acc, spiky) - Z)[1500:1600].max()
        print(f"Right: without the check the spike pulls the estimate {bad:.2f} m off; with it, the worst error in the next second is {good:.2f} m.")
    else:
        print("Not yet: return abs(reading - x0) < 3 * np.sqrt(P00 + r * r).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with abs(reading - x0) < 3 * np.sqrt(P00 + r * r).")''',
'''def believable(reading, x0, P00, r):
    return abs(reading - x0) < 3 * np.sqrt(P00 + r * r)'''),
]
