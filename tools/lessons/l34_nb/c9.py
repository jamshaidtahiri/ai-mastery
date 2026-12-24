def to_4bit(w, group=32):                    # the same 4-bit rule, so this cell works whatever happened above
    o, i = w.shape; g = np.pad(w, ((0, 0), (0, (-i) % group))).reshape(o, -1, group)
    s = np.abs(g).max(-1, keepdims=True) / 7; s[s == 0] = 1
    return (np.clip(np.round(g / s), -8, 7) * s).reshape(o, -1)[:, :i]
MATS = [k for k in BASE if k.startswith("blocks") and k.endswith(".weight")]
for k in MATS: W[k] = to_4bit(BASE[k])
err = np.mean([np.abs(W[k] - BASE[k]).mean() / np.abs(BASE[k]).mean() for k in MATS])
print(f"4-bit base: average change {100 * err:.1f}% of a weight's size | drone loss {loss(DRONE):.3f}, Shakespeare {loss(SHAKE):.3f}")
for n in NAMES:   # the adapter (trained on the full-precision base) placed on the 4-bit base
    l, m = n.split("."); key = f"blocks.{l}.{m}.weight"; W[key] = W[key] + SCALE * AD[n + ".B"] @ AD[n + ".A"]
print(f"4-bit base + the adapter: drone loss {loss(DRONE):.3f}")
print("   ", repr(greedy("PILOT:\nIs motor one safe to fly?\n\nMECHANIC:\n", 50)))
for k in BASE: W[k] = BASE[k].copy()
