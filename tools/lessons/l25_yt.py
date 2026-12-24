YT = [
(1, "centre format to corner format",
 "Detectors often predict a box as centre, width and height; IoU and drawing want the corners. Complete `to_corners`.",
'''def to_corners(cx, cy, w, h):
    x0, y0 = ..., ...                # half the width and height back from the centre
    return x0, y0, x0 + w, y0 + h

print(to_corners(12, 20, 8, 8))''',
'''try:
    a = tuple(to_corners(12, 20, 8, 8)); c = tuple(to_corners(16, 16, 16, 4))
    if a == (8, 16, 16, 24) and c == (8, 14, 24, 18):
        print("Right: (8, 16, 16, 24), a digit-sized box. Mixing the two formats is one of the commonest detector bugs; it shows as boxes shifted by half their size.")
    else:
        print(f"Not yet: got {a}, expected (8, 16, 16, 24). x0, y0 = cx - w / 2, cy - h / 2.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with cx - w / 2, cy - h / 2.")''',
'''def to_corners(cx, cy, w, h):
    x0, y0 = cx - w / 2, cy - h / 2
    return x0, y0, x0 + w, y0 + h'''),
(3, "how many objects were found",
 "Complete `found`: the number of true boxes that some detection covers with IoU of at least `thr` and the same class. Boxes are (x0, y0, x1, y1, class); detections add a score at the end.",
'''def found(dets, truths, thr=0.5):
    hits = 0
    for t in truths:
        if any(...  for d in dets):  # same class and IoU at least thr
            hits += 1
    return hits

print(found([A, D], [(20, 20, 60, 60, 0), (80, 30, 110, 60, 1)]))''',
'''try:
    a = found([A, D], [(20, 20, 60, 60, 0), (80, 30, 110, 60, 1)]); b = found([A, D], [(20, 20, 60, 60, 0), (80, 30, 110, 60, 0)]); c = found([C], [(20, 20, 60, 60, 0)], 0.7)
    if a == 1 and b == 2 and c == 0:
        print("Right: D sits on the second box but says digit 0, not 1, so only one object is found. Recall is found / number of true boxes.")
    else:
        print(f"Not yet: got {a}, {b}, {c}, expected 1, 2, 0. Use d[4] == t[4] and iou(d, t) >= thr.")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first, and replace the ... with d[4] == t[4] and iou(d, t) >= thr.")''',
'''def found(dets, truths, thr=0.5):
    hits = 0
    for t in truths:
        if any(d[4] == t[4] and iou(d, t) >= thr for d in dets):
            hits += 1
    return hits'''),
]
