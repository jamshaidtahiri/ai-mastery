import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
digits = load_digits(); IMGS, LABS = digits.images / 16, digits.target
order = np.random.default_rng(0).permutation(len(IMGS)); POOL_TR, POOL_TE = order[:1200], order[1200:]
S, G = 32, 4; CELL = S // G

def scene(rng, pool):
    img, boxes = np.zeros((S, S), np.float32), []
    for _ in range(rng.integers(1, 4)):
        for _try in range(30):
            sc = int(rng.choice([1, 2])); sz = 8 * sc
            x0, y0 = int(rng.integers(0, S - sz + 1)), int(rng.integers(0, S - sz + 1))
            b = (x0, y0, x0 + sz, y0 + sz)
            if all(b[0] >= o[2] or b[2] <= o[0] or b[1] >= o[3] or b[3] <= o[1] for o in boxes):
                i = rng.choice(pool)
                img[y0:y0 + sz, x0:x0 + sz] = np.kron(IMGS[i], np.ones((sc, sc)))
                boxes.append((*b, int(LABS[i]))); break
    return img, boxes

def make_set(n, seed, pool):
    rng = np.random.default_rng(seed); X, B = [], []
    for _ in range(n):
        im, b = scene(rng, pool); X.append(im); B.append(b)
    return torch.tensor(np.array(X)).unsqueeze(1), B

def targets(B):
    T, C = torch.zeros(len(B), 5, G, G), torch.full((len(B), G, G), -100, dtype=torch.long)
    for k, bs in enumerate(B):
        for x0, y0, x1, y1, c in bs:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; i, j = int(cx // CELL), int(cy // CELL)
            T[k, :, j, i] = torch.tensor([1, cx / CELL - i, cy / CELL - j, (x1 - x0) / S, (y1 - y0) / S]); C[k, j, i] = c
    return T, C

Xtr, Btr = make_set(6000, 1, POOL_TR); Xva, Bva = make_set(600, 2, POOL_TR); Xte, Bte = make_set(600, 3, POOL_TE)

def detector():
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 15, 1))

def det_loss(out, T, C):
    has = T[:, 0] > 0
    obj = F.binary_cross_entropy_with_logits(out[:, 0], T[:, 0])
    box = F.mse_loss(torch.sigmoid(out[:, 1:5]).permute(0, 2, 3, 1)[has], T[:, 1:5].permute(0, 2, 3, 1)[has])
    cls = F.cross_entropy(out[:, 5:], C, ignore_index=-100)
    return obj + 10 * box + cls

def decode(out):
    p, bx, cl = torch.sigmoid(out[:, 0]), torch.sigmoid(out[:, 1:5]), out[:, 5:].softmax(1)
    res = []
    for k in range(out.shape[0]):
        L = []
        for j in range(G):
            for i in range(G):
                cx, cy = (i + bx[k, 0, j, i].item()) * CELL, (j + bx[k, 1, j, i].item()) * CELL
                w, h = bx[k, 2, j, i].item() * S, bx[k, 3, j, i].item() * S
                c = int(cl[k, :, j, i].argmax())
                L.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, c, p[k, j, i].item() * cl[k, c, j, i].item()))
        res.append(L)
    return res

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)

def nms(dets, thr):
    keep = []
    for d in sorted(dets, key=lambda t: -t[5]):
        if all(d[4] != k[4] or iou(d, k) < thr for k in keep): keep.append(d)
    return keep

def count(P, B, conf, nms_thr=0.5, iou_thr=0.5):
    tp = fp = fn = 0
    for preds, gt in zip(P, B):
        dets = [t for t in preds if t[5] >= conf]
        if nms_thr is not None: dets = nms(dets, nms_thr)
        used = set()
        for d in sorted(dets, key=lambda t: -t[5]):
            cand = [(iou(d, g), n) for n, g in enumerate(gt) if n not in used and g[4] == d[4]]
            best = max(cand, default=(0, None))
            if best[0] >= iou_thr: tp += 1; used.add(best[1])
            else: fp += 1
        fn += len(gt) - len(used)
    return tp, fp, fn

def mean_ap(P, B):
    aps = []
    for c in range(10):
        dets = [(d[5], k, d) for k, preds in enumerate(P) for d in nms([t for t in preds if t[5] >= 0.01], 0.5) if d[4] == c]
        npos = sum(g[4] == c for gt in B for g in gt); used = set(); hits = []
        for s, k, d in sorted(dets, key=lambda z: -z[0]):
            cand = [(iou(d, g), n) for n, g in enumerate(B[k]) if g[4] == c and (k, n) not in used]
            best = max(cand, default=(0, None))
            hits.append(best[0] >= 0.5)
            if best[0] >= 0.5: used.add((k, best[1]))
        tp = np.cumsum(hits); prec = tp / np.arange(1, len(hits) + 1); rec = tp / npos
        mrec, mpre = np.r_[0, rec, 1], np.r_[0, prec, 0]
        for i in range(len(mpre) - 2, -1, -1): mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        aps.append(float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])))
    return round(float(np.mean(aps)), 4)

def train_detector(epochs=25, seed=0):
    torch.manual_seed(seed); model = detector(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    T, C = targets(Btr)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, T, C), batch_size=64, shuffle=True,
                                         generator=torch.Generator().manual_seed(seed))
    log = []
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, tb, cb in loader:
            loss = det_loss(model(xb), tb, cb); opt.zero_grad(); loss.backward(); opt.step()
        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad(): tp, fp, fn = count(decode(model(Xva)), Bva, 0.5)
            log.append([epoch, round(loss.item(), 3), tp, fp, fn])
    return model, log
