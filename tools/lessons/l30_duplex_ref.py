"""Lesson 30, section 'Full duplex' (added Jan 2 2027): what the chunk length costs, worked out by simulation (seed 0), not timed on a device.
A full-duplex model can act only at a chunk boundary; our turn-taking loop does not listen while it speaks."""
import json, os
import numpy as np
rng = np.random.default_rng(0)
N, REPLY = 10_000, 2.0                                    # trials; length of the reply in seconds
def next_boundary(t, chunk):
    return np.ceil(np.round(t / chunk, 9)) * chunk        # the first chunk boundary at or after t
stops = rng.uniform(0, 10, N)                             # when you stop talking, in seconds
cut = rng.uniform(0, REPLY, N)                            # how far into its reply you cut in
DU = {"trials": N, "reply_s": REPLY, "half_talkover_mean_ms": round(float((REPLY - cut).mean()) * 1000), "chunks": {}}
for c in (1.0, 0.2, 0.1):
    react = next_boundary(stops, c) - stops               # wait until the model may speak
    start = next_boundary(stops, c)                       # its reply starts at a boundary
    heard = next_boundary(start + cut, c) - (start + cut)  # it hears you at the next boundary and stops
    DU["chunks"][str(c)] = dict(decisions_per_s=round(1 / c), react_mean_ms=round(float(react.mean()) * 1000),
                                react_max_ms=round(float(react.max()) * 1000), talkover_mean_ms=round(float(heard.mean()) * 1000))
print(json.dumps(DU, indent=1))
if __name__ == "__main__":
    json.dump(DU, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "l30_duplex.json"), "w"), indent=1)
