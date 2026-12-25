YT = [
(1, "a logger node",
 "Add a node without touching the others: write `make_counter()` so that it returns a function to subscribe and a dict holding how many messages it has seen.",
'''def make_counter():
    seen = {"count": 0}
    def on_message(msg):
        ...                              # add one to seen["count"]
    return on_message, seen

bus = Bus(); counter, seen = make_counter(); bus.subscribe("/hello", counter)
for i in range(5): bus.publish("/hello", i)
bus.deliver_until(0.0); print(seen)''',
'''try:
    b = Bus(); c, s = make_counter(); b.subscribe("/x", c); b.set_qos("/x", loss=0.5)
    for i in range(1000): b.publish("/x", i)
    b.deliver_until(0.0)
    if s["count"] == 1000 - b.lost.get("/x", 0) and 400 < s["count"] < 600:
        print(f"Right: on a link losing half the messages your logger saw {s['count']} of 1000, and no other node had to change.")
    else:
        print("Not yet: got", s, ". Inside on_message write seen['count'] += 1.")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cell above first, and replace the ... with seen['count'] += 1.")''',
'''def make_counter():
    seen = {"count": 0}
    def on_message(msg):
        seen["count"] += 1
    return on_message, seen'''),
(3, "the watchdog rule",
 "Write `should_descend(t, last_stamp)`: True once the flight is more than 1 s old and the latest estimate is more than 0.5 s old.",
'''def should_descend(t, last_stamp, limit=0.5, settle=1.0):
    return ...

print(should_descend(10.0, 9.8), should_descend(10.0, 9.2), should_descend(0.5, -1.0))''',
'''try:
    r = [should_descend(10.0, 9.8), should_descend(10.0, 9.2), should_descend(0.5, -1.0), should_descend(10.0, 9.5)]
    if [bool(x) for x in r] == [False, True, False, False]:
        print("Right: fresh estimate, carry on; 0.8 s old, descend; still starting up, wait. Exactly 0.5 s old is still allowed.")
    else:
        print("Not yet: got", r, ". Return t > settle and t - last_stamp > limit.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with t > settle and t - last_stamp > limit.")''',
'''def should_descend(t, last_stamp, limit=0.5, settle=1.0):
    return t > settle and t - last_stamp > limit'''),
(9, "how late is too late?",
 "Write `ok_with_delay(d)`: fly the stack with every estimate `d` seconds late and return True if the holding error stays under 0.3 m. Then list the delays that pass.",
'''def ok_with_delay(d):
    o = fly(delay=d)
    return ...

print([d for d in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3) if ok_with_delay(d)])''',
'''try:
    got = [d for d in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3) if ok_with_delay(d)]
    want = [d for d in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3) if score(fly(delay=d))["rms_hold"] < 0.3]
    if got == want and 0.3 not in got and 0.0 in got:
        print(f"Right: it copes with delays up to {max(got)} s and fails beyond. Lost messages hardly mattered; late ones do.")
    else:
        print(f"Not yet: got {got}. Return score(o)['rms_hold'] < 0.3.")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cell above first, and replace the ... with score(o)['rms_hold'] < 0.3.")''',
'''def ok_with_delay(d):
    o = fly(delay=d)
    return score(o)["rms_hold"] < 0.3'''),
]
