YT = [
(1, "your own rotation matrix",
 "Complete `my_rot2`: the 2 × 2 matrix whose first column is where x points after turning by theta, and whose second column is where y points.",
'''def my_rot2(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array(...)             # two rows: [c, ?] and [?, c]

print((my_rot2(np.radians(30)) @ [1, 0]).round(4), (my_rot2(np.radians(90)) @ [0, 1]).round(4))''',
'''try:
    M = my_rot2(np.radians(30)); N = my_rot2(np.radians(90))
    if np.allclose(M @ [1, 0], [0.8660254, 0.5]) and np.allclose(N @ [0, 1], [-1, 0]) and np.allclose(M.T @ M, np.eye(2)):
        print("Right: (1, 0) goes to (0.866, 0.5), and a quarter turn sends y to (-1, 0). Its transpose undoes it.")
    else:
        print("Not yet: got", np.round(M, 3).tolist(), ". The matrix is [[c, -s], [s, c]].")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with [[c, -s], [s, c]].")''',
'''def my_rot2(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])'''),
(3, "a camera on the drone",
 "The camera sits 0.2 m ahead of the drone’s centre, turned 30° to the left. Build `drone_from_camera` with `T2`, then chain it: where in the map is a point the camera sees 5 m straight ahead?",
'''drone_from_camera = ...              # T2(shift x, shift y, turn)

print((map_from_drone @ drone_from_camera @ [5, 0, 1])[:2].round(3))''',
'''try:
    want = map_from_drone @ T2(0.2, 0, np.radians(30)) @ [5, 0, 1]
    got = map_from_drone @ drone_from_camera @ [5, 0, 1]
    if np.allclose(got, want):
        print(f"Right: ({got[0]:.3f}, {got[1]:.3f}). The camera sits 0.2 m ahead of the drone and looks 30 degrees left of north, so the point is 5 m from it, to the north-west.")
    else:
        print("Not yet: got", got[:2].round(3), ". drone_from_camera = T2(0.2, 0, np.radians(30)).")
except (TypeError, ValueError, NameError):
    print("Not yet: run the cell above first, and replace the ... with T2(0.2, 0, np.radians(30)).")''',
'''drone_from_camera = T2(0.2, 0, np.radians(30))'''),
(9, "inverse kinematics by the triangle",
 "Complete `ik_triangle`: the elbow angle from the law of cosines (with `elbow` = +1 or -1 choosing the sign), then the shoulder angle. Return `None` when the target is out of reach.",
'''def ik_triangle(x, y, elbow=1):
    c2 = (x * x + y * y - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
    if abs(c2) > 1:
        return None
    t2 = elbow * np.arccos(c2)
    t1 = ...                          # angle to the target minus the angle the second link adds
    return t1, t2

print([np.degrees(ik_triangle(1.2, 0.6, e)).round(2) for e in (1, -1)], ik_triangle(1.9, 0))''',
'''try:
    a = ik_triangle(1.2, 0.6, 1); b = ik_triangle(1.2, 0.6, -1)
    if np.allclose(fk(*a), [1.2, 0.6]) and np.allclose(fk(*b), [1.2, 0.6]) and ik_triangle(1.9, 0) is None:
        print(f"Right: {np.degrees(a).round(2)} and {np.degrees(b).round(2)} degrees both put the tip on (1.2, 0.6), and (1.9, 0) is out of reach.")
    else:
        print("Not yet. t1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(t2), L1 + L2 * np.cos(t2)).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with np.arctan2(y, x) - np.arctan2(L2 * np.sin(t2), L1 + L2 * np.cos(t2)).")''',
'''def ik_triangle(x, y, elbow=1):
    c2 = (x * x + y * y - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
    if abs(c2) > 1:
        return None
    t2 = elbow * np.arccos(c2)
    t1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(t2), L1 + L2 * np.cos(t2))
    return t1, t2'''),
]
