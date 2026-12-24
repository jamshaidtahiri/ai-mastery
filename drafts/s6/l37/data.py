"""The course's own OCR practice set: short drone-part labels and random codes, drawn in open fonts with PIL."""
import random, numpy as np
from PIL import Image, ImageDraw, ImageFont
H, W = 32, 128
CHARS = " -./0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
TRAIN_FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
               "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]
NEW_FONT = "/usr/share/fonts/truetype/freefont/FreeSerif.ttf"          # never seen in training
WORDS = ["MOTOR", "PROP", "BATT", "ESC", "ARM", "GPS", "CAM", "FRAME", "RX", "VTX"]
def label(r):
    if r.random() < 0.5:                                               # a part label, such as MOTOR 2207
        w = r.choice(WORDS); n = "".join(r.choice("0123456789") for _ in range(r.randint(2, 4)))
        return f"{w} {n}" if r.random() < 0.7 else f"{w}-{n}"
    return "".join(r.choice(CHARS[4:]) for _ in range(r.randint(4, 9)))  # a random code: nothing to guess from
def render(text, font_path, r, noise=0.0):
    size = r.randint(15, 20); f = ImageFont.truetype(font_path, size)
    img = Image.new("L", (W, H), 0); d = ImageDraw.Draw(img)
    w = d.textlength(text, font=f)
    if w > W - 4:                                                      # shrink to fit
        f = ImageFont.truetype(font_path, max(10, int(size * (W - 4) / w))); w = d.textlength(text, font=f)
    x = r.uniform(1, max(1, W - w - 1)); y = r.uniform(2, 9)
    d.text((x, y), text, fill=int(r.uniform(180, 255)), font=f)
    a = np.asarray(img, np.float32) / 255
    if noise: a = np.clip(a + np.random.default_rng(r.randint(0, 10**9)).normal(0, noise, a.shape), 0, 1)
    return a
def make(n, seed, fonts=TRAIN_FONTS, noise=0.0):
    r = random.Random(seed); X = np.zeros((n, H, W), np.float32); T = []
    for i in range(n):
        t = label(r); X[i] = render(t, r.choice(fonts), r, noise); T.append(t)
    return X, T
if __name__ == "__main__":
    X, T = make(6, 1)
    for t in T: print(repr(t))
    Image.fromarray((np.vstack(X) * 255).astype(np.uint8)).save("sample.png")
