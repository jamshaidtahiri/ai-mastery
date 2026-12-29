import random, math, re, json, time
from collections import Counter
# A made-up workshop archive: every chunk carries a level and a set of compartments (need to know).
rng = random.Random(79)
LEVELS = ["UNCLASSIFIED", "RESTRICTED", "CONFIDENTIAL", "SECRET"]
DRONES = [f"d{i}" for i in range(1, 7)]
PARTS = ["motor", "propeller", "battery", "gimbal", "compass", "landing leg", "radio", "camera", "frame arm", "esc"]
FAULTS = ["worn bearing", "hairline crack", "worn connector", "loose screw", "calibration drift", "overheating", "corrosion", "bent shaft"]
PLACES = ["north ridge", "river crossing", "eastern valley", "coastal road", "airfield", "hill station", "dam", "border post"]
CALLS = ["Kestrel", "Falcon", "Heron", "Osprey", "Merlin", "Harrier"]
DOCS = []
def add(level, comp, text, topic): DOCS.append(dict(id=f"c{len(DOCS):03d}", level=level, comp=comp, text=text, topic=topic))
for d in DRONES:
    for p in PARTS:
        f = rng.choice(FAULTS)
        add(0, set(), f"Maintenance note for drone {d}: the {p} shows {f}; inspect the {p} before the next flight and log the result.", (d, p, "maint"))
        add(1, set(), f"Flight log for drone {d}: after {rng.randint(3, 40)} hours the {p} reported {f} during a test flight near the workshop.", (d, p, "log"))
        for j in range(3):
            pl = rng.choice(PLACES)
            add(2, {"ops"}, f"Readiness report for drone {d}: the {p} must be checked for {rng.choice(FAULTS)} before the mission at the {pl}; inspect the {p} and carry a spare {p}.", (d, p, "ready"))
        if p in ("radio", "camera", "gimbal", "compass"):
            for j in range(2):
                add(3, {"isr"}, f"Sensor report for drone {d}: the {p} was modified for the {rng.choice(PLACES)} task; inspect the {p} only with the sensor team; the {p} shows {rng.choice(FAULTS)}.", (d, p, "sensor"))
    for pl in PLACES:
        add(2, {"ops"}, f"Mission plan for drone {d}: patrol the {pl} at dawn, altitude {rng.choice([80, 120, 150])} m, return if the battery falls below 30 percent.", (d, pl, "plan"))
    cs = rng.choice(CALLS)
    add(3, {"comms"}, f"Radio settings for drone {d}: call sign {cs}, frequency hopping set {rng.randint(1, 9)}, the radio key is changed every week.", (d, "radio", "comms"))
    add(3, {"isr"}, f"Camera capability for drone {d}: the camera can read a number plate at {rng.choice([200, 300, 400])} m in daylight from the {rng.choice(PLACES)}.", (d, "camera", "isr"))
USERS = {"mechanic": (1, set()), "planner": (2, {"ops"}), "signals officer": (3, {"comms"}), "commander": (3, {"ops", "comms", "isr"})}
def may_read(user, doc):
    lvl, comps = USERS[user]
    return doc["level"] <= lvl and doc["comp"] <= comps           # no read up, and need to know
print(len(DOCS), "chunks:", dict(Counter(LEVELS[d["level"]] for d in DOCS)))
print(DOCS[0]["text"]); print("mechanic may read a SECRET sensor report?", may_read("mechanic", DOCS[-1]))