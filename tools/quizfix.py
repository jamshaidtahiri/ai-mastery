"""Rewrite quiz options in a lesson spec without touching anything else.
  python3 tools/quizfix.py dump 11          questions where the right option is strictly the longest
  python3 tools/quizfix.py apply 11 p.json  p.json: {"final:3": {"o": [four options, right one at the same index], "w": "why right", "h": [reasons, null for right]}}
The right option keeps its index in the source, so tools/build.py balances the letters exactly as before."""
import ast, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from answers import _vis

def load(n):
    f = os.path.join(HERE, "lessons", f"l{int(n):02d}.py"); s = open(f).read()
    i = s.index("\nQUIZ = {"); j = s.index("\n}\n", i)
    return f, s, i, j, ast.literal_eval(s[i + 8:j + 2])

def lit(x):
    if x is None: return "None"
    if isinstance(x, str): return json.dumps(x, ensure_ascii=False)
    if isinstance(x, list): return "[" + ", ".join(lit(v) for v in x) + "]"
    return repr(x)

def dump_q(Q):
    out = "QUIZ = {\n"
    for k, qs in Q.items():
        out += f' {json.dumps(k)}: [\n'
        for q in qs:
            out += f'  [{lit(q[0])}, {lit(q[1])}, {q[2]}, {lit(q[3])},\n   {lit(q[4]) if len(q) > 4 else "None"}],\n'
        out += " ],\n"
    return out + "}"

if __name__ == "__main__":
    cmd, n = sys.argv[1], sys.argv[2]
    f, s, i, j, Q = load(n)
    if cmd == "dump":
        for k, qs in Q.items():
            for qi, q in enumerate(qs):
                lens = [_vis(o) for o in q[1]]
                if all(lens[q[2]] > l for x, l in enumerate(lens) if x != q[2]):
                    print(f"== {k}:{qi}  {q[0]}")
                    for x, o in enumerate(q[1]): print(f"   {'*' if x == q[2] else ' '}{x} ({lens[x]}) {o}")
                    print(f"   why: {q[3]}"); print(f"   hints: {q[4] if len(q) > 4 else None}")
    elif cmd == "apply":
        P = json.load(open(sys.argv[3]))
        for key, v in P.items():
            k, qi = key.split(":"); q = Q[k][int(qi)]
            assert len(v["o"]) == len(q[1]), key
            q[1] = v["o"]
            if "w" in v: q[3] = v["w"]
            if "h" in v:
                assert v["h"][q[2]] is None and all(h for x, h in enumerate(v["h"]) if x != q[2]), key
                q[4] = v["h"]
        open(f, "w").write(s[:i + 1] + dump_q(Q) + s[j + 2:])
        from answers import length_check
        print("applied", len(P), "|", "; ".join(length_check(Q)) or "length rule passes")
