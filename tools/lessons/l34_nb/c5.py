AD = np.load("data/lora-drone-r4.npz"); SCALE = float(AD["scale"])
NAMES = sorted({k[:-2] for k in AD.files if k.endswith(".A")})
print(len(NAMES), "matrices adapted, rank", int(AD["r"]), "| adapter numbers:", sum(AD[n + ".A"].size + AD[n + ".B"].size for n in NAMES),
      "| scale alpha/r =", SCALE)
def apply_adapter(strength):
    """Set every adapted weight to W0 + strength * scale * B A. BASE is never changed, so strength 0 gives the base back."""
    for n in NAMES:
        l, m = n.split("."); key = f"blocks.{l}.{m}.weight"
        W[key] = BASE[key] + strength * SCALE * AD[n + ".B"] @ AD[n + ".A"]
