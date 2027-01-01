YT = [
(5, "lock out guessing",
 "Rate limits slow a guesser down; a lockout stops one. Write a class `Guard` with `failed(user, now)` to record a failed sign-in and `locked(user, now)`, which is True when the user has 5 or more failures in the last 900 seconds.",
'''class Guard:
    def __init__(self): self.fails = {}
    def failed(self, user, now): ...
    def locked(self, user, now): return ...

g = Guard()
for t in range(5): g.failed("amna", 100 + t)
print(g.locked("amna", 110), g.locked("amna", 1100))''',
'''try:
    g = Guard()
    for t in range(4): g.failed("amna", 100 + t)
    ok = g.locked("amna", 110) is False
    g.failed("amna", 104); ok = ok and g.locked("amna", 110) is True and g.locked("amna", 1100) is False and g.locked("bilal", 110) is False
    for t in (0, 300, 600, 950, 1000): g.failed("sara", t)
    ok = ok and g.locked("sara", 1001) is False
    if ok:
        print("Right: five failures in fifteen minutes lock the name, and old failures fall away. A lockout can itself be abused to lock someone out, so many systems slow down rather than lock, or lock by address as well as by name.")
    else:
        print("Not yet. Keep a list of failure times per user; locked counts those with now - t < 900 and compares with 5.")
except (TypeError, AttributeError):
    print("Not yet: locked must return True or False.")''',
'''class Guard:
    def __init__(self): self.fails = {}
    def failed(self, user, now): self.fails.setdefault(user, []).append(now)
    def locked(self, user, now): return sum(now - t < 900 for t in self.fails.get(user, [])) >= 5'''),
(11, "show an answer safely",
 "Write `render_answer(text, cites)`: return an HTML fragment `<p>TEXT</p><ul><li>CITE</li>…</ul>` with every piece of text escaped by `html.escape`, because the answer comes from documents anyone may have written.",
'''import html
def render_answer(text, cites):
    return ...

print(render_answer("Use <b>cosine</b>.", ["L01#8"]))''',
'''try:
    out = render_answer('<script>alert(1)</script> & "x"', ["L01#8", "<img src=x onerror=alert(1)>"])
    ok = "<script>" not in out and "&lt;script&gt;" in out and "<img" not in out and out.startswith("<p>") and out.count("<li>") == 2 and "&amp;" in out
    if ok:
        print("Right: markup in a passage is shown as text and never runs, in the answer and in the citations. Escape at the last moment, where text meets HTML.")
    else:
        print("Not yet. Wrap html.escape(text) in <p>, and each html.escape(c) in <li> inside one <ul>.")
except (TypeError, AttributeError):
    print("Not yet: return a string.")''',
'''import html
def render_answer(text, cites):
    return "<p>" + html.escape(text) + "</p><ul>" + "".join("<li>" + html.escape(c) + "</li>" for c in cites) + "</ul>"'''),
]
