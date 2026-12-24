YT = [
(1, "pixel accuracy",
 "Complete `pixel_accuracy`: the share of pixels where the predicted label equals the true one.",
'''def pixel_accuracy(pred, true):
    pred, true = np.asarray(pred), np.asarray(true)
    return ...

print(pixel_accuracy([[0, 1], [1, 1]], [[0, 1], [0, 1]]))''',
'''try:
    a = float(pixel_accuracy([[0, 1], [1, 1]], [[0, 1], [0, 1]])); z = np.zeros((10, 10), int); t = z.copy(); t[4, 4] = 1; b = float(pixel_accuracy(z, t))
    if abs(a - 0.75) < 1e-9 and abs(b - 0.99) < 1e-9:
        print("Right: 0.75. A mask of all background scores 99% on a 10 x 10 picture with one object pixel while finding nothing, which is why the next section uses IoU per class.")
    else:
        print(f"Not yet: got {a}, expected 0.75. Return (pred == true).mean().")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with (pred == true).mean().")''',
'''def pixel_accuracy(pred, true):
    pred, true = np.asarray(pred), np.asarray(true)
    return (pred == true).mean()'''),
(3, "IoU for one class",
 "Complete `class_iou_of`: pixels where both masks say class c, over pixels where either does. Return nan when the class appears in neither.",
'''def class_iou_of(pred, true, c):
    both = ((pred == c) & (true == c)).sum()
    either = ...                     # pixels where pred or true is c
    return both / either if either else float("nan")

print(class_iou_of(P, T, 1))''',
'''try:
    a = float(class_iou_of(P, T, 1)); b = float(class_iou_of(P, T, 0)); n = class_iou_of(P, T, 7)
    if abs(a - 3 / 5) < 1e-9 and abs(b - 11 / 13) < 1e-9 and n != n:
        print("Right: 3 / 5 = 0.600 for the square and 11 / 13 = 0.846 for the background, as above. The mean over classes is the mIoU in the tables below.")
    else:
        print(f"Not yet: got {a} and {b}, expected 0.600 and 0.846. either = ((pred == c) | (true == c)).sum().")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with ((pred == c) | (true == c)).sum().")''',
'''def class_iou_of(pred, true, c):
    both = ((pred == c) & (true == c)).sum()
    either = ((pred == c) | (true == c)).sum()
    return both / either if either else float("nan")'''),
]
