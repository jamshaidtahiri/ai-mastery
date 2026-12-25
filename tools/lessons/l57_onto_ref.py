"""A tiny drone ontology as triples, a pattern-matching query engine and RDFS-style inference (subclass, transitive part-of, domain/range)."""
import itertools, time
T = set()
def add(s, p, o): T.add((s, p, o))
# classes
for c, sup in [("Motor", "Actuator"), ("Actuator", "Component"), ("Sensor", "Component"), ("Barometer", "Sensor"), ("IMU", "Sensor"),
               ("Accelerometer", "Sensor"), ("Gyroscope", "Sensor"), ("Battery", "PowerSource"), ("PowerSource", "Component"),
               ("FlightController", "Computer"), ("CompanionComputer", "Computer"), ("Computer", "Component"), ("Propeller", "Component"),
               ("Frame", "Component"), ("Arm", "Frame"), ("Camera", "Sensor"), ("Quadcopter", "Drone"), ("Drone", "Vehicle"),
               ("Component", "Assembly"), ("Drone", "Assembly")]:
    add(c, "subClassOf", sup)
# property rules: domain and range, and which properties chain
for p, dom, rng in [("partOf", "Component", "Assembly"), ("mountedOn", "Component", "Frame"), ("measures", "Sensor", "Quantity"), ("runs", "Computer", "Software"),
                    ("poweredBy", "Component", "PowerSource"), ("hasFault", "Component", "Fault")]:
    add(p, "domain", dom); add(p, "range", rng)
add("partOf", "type", "TransitiveProperty"); add("mountedOn", "subPropertyOf", "partOf")
# one drone, its parts and facts
add("x500", "type", "Quadcopter")
for i in range(1, 5):
    add(f"arm{i}", "type", "Arm"); add(f"arm{i}", "partOf", "x500"); add(f"motor{i}", "type", "Motor"); add(f"motor{i}", "mountedOn", f"arm{i}")
    add(f"prop{i}", "type", "Propeller"); add(f"prop{i}", "partOf", f"motor{i}"); add(f"motor{i}", "poweredBy", "battery1")
add("battery1", "type", "Battery"); add("battery1", "partOf", "x500"); add("fc1", "type", "FlightController"); add("fc1", "partOf", "x500")
add("baro1", "partOf", "fc1"); add("baro1", "measures", "height"); add("imu1", "type", "IMU"); add("imu1", "partOf", "fc1")
add("fc1", "runs", "PX4"); add("pi1", "type", "CompanionComputer"); add("pi1", "partOf", "x500"); add("pi1", "runs", "ROS2")
add("motor3", "hasFault", "bearingWear"); add("cam1", "type", "Camera"); add("cam1", "mountedOn", "arm1")
BASE = len(T)
def infer(T):
    T = set(T); rounds = 0
    while True:
        new = set(); sub = {(s, o) for s, p, o in T if p == "subClassOf"}; trans = {s for s, p, o in T if p == "type" and o == "TransitiveProperty"}
        for a, b in sub:
            for b2, c in sub:
                if b == b2: new.add((a, "subClassOf", c))                         # subclass is transitive
        for s, p, o in T:
            if p == "type":
                for a, b in sub:
                    if a == o: new.add((s, "type", b))                            # a Motor is an Actuator
            for q, r, dom in T:
                if q == p and r == "domain": new.add((s, "type", dom))           # domain: whoever has p is a dom
                if q == p and r == "range": new.add((o, "type", dom))             # range: whatever p points to is a dom
            for q, r, sup in T:
                if q == p and r == "subPropertyOf": new.add((s, sup, o))         # mountedOn implies partOf
        for s, p, o in T:
            if p in trans:
                for s2, p2, o2 in T:
                    if p2 == p and s2 == o: new.add((s, p, o2))                  # partOf is transitive
        new -= T; rounds += 1
        if not new: return T, rounds
        T |= new
def match(T, patterns, binding=None):
    """patterns: list of (s, p, o); words starting with ? are variables. Returns every binding that satisfies all patterns."""
    binding = binding or {}
    if not patterns: yield dict(binding); return
    (s, p, o), rest = patterns[0], patterns[1:]
    for t in T:
        b = dict(binding); ok = True
        for x, v in zip((s, p, o), t):
            if x.startswith("?"):
                if b.get(x, v) != v: ok = False; break
                b[x] = v
            elif x != v: ok = False; break
        if ok: yield from match(T, rest, b)
