a = np.ones(25_000_000); b = np.empty_like(a); speeds = []
for _ in range(4):
    t = time.perf_counter(); np.copyto(b, a); speeds.append(2 * a.nbytes / (time.perf_counter() - t) / 1e9)
bw = float(np.median(speeds[1:]))                        # the first copy also pays for fresh memory
print(f"this machine copies memory at about {bw:.0f} GB/s")
QWEN_WEIGHTS = 596_049_920                                 # Qwen3-0.6B, counted from its config in Lesson 34
for name, bits in (("F16", 16), ("Q8_0", 8.5), ("Q4_0", 4.5)):
    gb = QWEN_WEIGHTS * bits / 8 / 1e9
    print(f"Qwen3-0.6B in {name:4s}: about {gb:.2f} GB of weights -> at most about {bw / gb:.0f} new tokens a second here")
