YT = [
(3, "the hubs",
 "Write `hubs(G, k=8)`: the names of the `k` entities with the highest weighted degree (the sum of their edges' weights `w`), largest first. Which ideas hold the course together?",
'''def hubs(G, k=8):
    return ...                      # sort the nodes by G.degree(e, weight="w"), largest first

print(hubs(Gr))''',
'''try:
    want = [E[e]["name"] for e in sorted(Gr.nodes, key=lambda e: -Gr.degree(e, weight="w"))[:8]]
    got = hubs(Gr)
    if list(got) == want:
        print("Right:", ", ".join(got), "- the ideas most of the course leans on, and the first place a wrong edge would spread from.")
    else:
        print(f"Not yet: got {got}. Return [E[e]['name'] for e in sorted(G.nodes, key=lambda e: -G.degree(e, weight='w'))[:k]].")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cell above first, and return a list of names.")''',
'''def hubs(G, k=8):
    return [E[e]["name"] for e in sorted(G.nodes, key=lambda e: -G.degree(e, weight="w"))[:k]]'''),
(7, "explain the connection",
 "Write `explain(q)`: link the entities the question names, find the shortest path in `Gr` between the first two, and return it as names joined by \" → \". Return `None` if the question names fewer than two.",
'''def explain(q):
    ents = link(q)
    ...

print(explain("how is Sample rate connected to Mel spectrogram"))
print(explain("how is PID controller connected to Attention"))''',
'''try:
    def _ex(q):
        e = link(q)
        if len(e) < 2: return None
        return " → ".join(E[x]["name"] for x in nx.shortest_path(Gr, e[0], e[1]))
    qs = ["how is Sample rate connected to Mel spectrogram", "how is PID controller connected to Attention", "what is a vector", multi[3][3]]
    if all(explain(q) == _ex(q) for q in qs):
        print("Right:", explain(qs[0]), "|", explain(qs[1]), "| a one-entity question gives", explain(qs[2]))
    else:
        print("Not yet. If len(ents) < 2: return None; else return ' → '.join(E[x]['name'] for x in nx.shortest_path(Gr, ents[0], ents[1])).")
except (TypeError, ValueError, nx.NetworkXException):
    print("Not yet: run the cells above first, then fill in explain.")''',
'''def explain(q):
    ents = link(q)
    if len(ents) < 2: return None
    return " → ".join(E[x]["name"] for x in nx.shortest_path(Gr, ents[0], ents[1]))'''),
(9, "curated links only",
 "Build `Gc`, a graph with only the glossary's own links (`rel`, with every entity as a node), and write `steps(G, a, b)`: the number of edges on the shortest path, or `None` if there is none. Compare PID controller to agent in `Gr`, `Gp` and `Gc`.",
'''Gc = ...                            # nx.Graph with all of E as nodes and only the glossary's rel links as edges

def steps(G, a, b):
    ...

print(steps(Gr, "pid-controller", "agent"), steps(Gp, "pid-controller", "agent"), steps(Gc, "pid-controller", "agent"))''',
'''try:
    G2 = nx.Graph(); G2.add_nodes_from(E); G2.add_edges_from(rel.edges)
    def _st(G, a, b):
        try: return nx.shortest_path_length(G, a, b)
        except nx.NetworkXNoPath: return None
    pairs = [("pid-controller", "agent"), ("sample-rate", "mel-spectrogram"), ("pid-controller", "attention")]
    ok = set(Gc.edges) == set(G2.edges) or {frozenset(e) for e in Gc.edges} == {frozenset(e) for e in G2.edges}
    ok = ok and len(Gc) == len(E) and all(steps(G, a, b) == _st(G, a, b) for G in (Gr, Gp, Gc) for a, b in pairs)
    if ok:
        print(f"Right: {steps(Gr, 'pid-controller', 'agent')} steps in the course graph, {steps(Gp, 'pid-controller', 'agent')} after the planted page, {steps(Gc, 'pid-controller', 'agent')} with curated links only. Showing which kind of edge each step is lets a reader judge the path.")
    else:
        print("Not yet. Gc = nx.Graph(); Gc.add_nodes_from(E); Gc.add_edges_from(rel.edges). In steps, return nx.shortest_path_length(G, a, b), or None on nx.NetworkXNoPath.")
except (TypeError, ValueError, AttributeError, NameError):
    print("Not yet: run the cells above first. Gc = nx.Graph(); Gc.add_nodes_from(E); Gc.add_edges_from(rel.edges).")''',
'''Gc = nx.Graph(); Gc.add_nodes_from(E); Gc.add_edges_from(rel.edges)

def steps(G, a, b):
    try: return nx.shortest_path_length(G, a, b)
    except nx.NetworkXNoPath: return None'''),
]
