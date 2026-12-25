import json, time, sys
sys.path.insert(0, "/home/user/s9/l57")
from onto import *
R = {"base": BASE}
t0 = time.perf_counter(); TI, rounds = infer(T); R["infer_ms"] = round((time.perf_counter() - t0) * 1000, 1); R["inferred"] = len(TI) - BASE; R["rounds"] = rounds; R["total"] = len(TI)
R["sensors_raw"] = sorted(b["?x"] for b in match(T, [("?x", "type", "Sensor")]))
R["sensors_inf"] = sorted(b["?x"] for b in match(TI, [("?x", "type", "Sensor")]))
R["parts_raw"] = len(list(match(T, [("?x", "partOf", "x500")]))); R["parts_inf"] = len(list(match(TI, [("?x", "partOf", "x500")])))
R["faulty"] = [dict(b) for b in match(TI, [("?c", "hasFault", "?f"), ("?c", "partOf", "x500")])]
R["on_arm1"] = sorted(b["?x"] for b in match(TI, [("?x", "partOf", "arm1")]))
R["drones"] = sorted(b["?x"] for b in match(TI, [("?x", "type", "Drone")]))
t0 = time.perf_counter()
for _ in range(200): list(match(TI, [("?c", "hasFault", "?f"), ("?c", "partOf", "x500")]))
R["query_ms"] = round((time.perf_counter() - t0) / 200 * 1000, 3)
def unsafe(user):
    text = f"?c hasFault {user}"; parts = [tuple(x.split()) for x in text.split(" . ")]; return list(match(TI, parts))
import re
def safe(user):
    """The user's text can only ever be a constant name: anything else is refused before a query is built."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", user): return None
    return list(match(TI, [("?c", "hasFault", user)]))
R["unsafe_normal"] = len(unsafe("bearingWear")); R["unsafe_attack"] = len(unsafe("?f . ?s ?p ?o")); R["safe_normal"] = len(safe("bearingWear")); R["safe_attack"] = "refused" if safe("?f . ?s ?p ?o") is None else len(safe("?f . ?s ?p ?o"))
# the mistake: partOf's range written as Drone
TB = {t for t in T if t not in {("partOf", "range", "Assembly"), ("Component", "subClassOf", "Assembly"), ("Drone", "subClassOf", "Assembly")}} | {("partOf", "range", "Drone")}
TBI, _ = infer(TB); R["mistake_drones"] = sorted(b["?x"] for b in match(TBI, [("?x", "type", "Drone")]))
json.dump(R, open("/home/user/s9/l57/r2.json", "w"), indent=1); print(R)
