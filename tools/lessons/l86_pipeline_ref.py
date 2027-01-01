# ---------- the Stage 13 workflow, with a span round each step, named by the OpenTelemetry GenAI conventions v0.1.0
import time
VOCAB = set(bm.idf); STEMS = {w[:5] for w in VOCAB}
SLOW = {"on": False, "every": 10, "ms": 20.0, "n": 0}      # a planted fault for the lesson: every 10th support check waits 20 ms
def ask(query, tr, tau=1.5, k=5):
    with tr.span("invoke_workflow agentRAG", **{"gen_ai.operation.name": "invoke_workflow", "gen_ai.agent.name": "agentRAG"}) as root:
        with tr.span("execute_tool unknown_words", **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "unknown_words", "gen_ai.tool.type": "function"}) as s:
            unk = [w for w in set(tokens(query)) if w[:5] not in STEMS]; s["attributes"]["agentrag.unknown"] = len(unk)
        if unk:
            root["attributes"]["agentrag.refused"] = "unknown word"; return dict(refused=True, text="", cites=[])
        with tr.span("retrieval", **{"gen_ai.operation.name": "retrieval", "gen_ai.retrieval.top_k": k, "gen_ai.data_source.id": "course-lessons-1-50"}):
            idx, sc = search(query, k)
        with tr.span("execute_tool evidence_check", **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "evidence_check", "gen_ai.tool.type": "function"}) as s:
            ev = float(sc[idx[0]]) / max(1, len(set(tokens(query)))); s["attributes"]["agentrag.evidence"] = round(ev, 3)
        if ev < tau:
            root["attributes"]["agentrag.refused"] = "weak evidence"; return dict(refused=True, text="", cites=[])
        with tr.span("extract_answer", **{"agentrag.chunks": len(idx)}) as s:
            cands = [(sent_score(query, x) - 0.01 * r, x, i) for r, i in enumerate(idx) for x in sentences(C[i]["text"])]
            cands.sort(key=lambda c: -c[0]); best = cands[0][0]; keep = [c for c in cands[:3] if c[0] >= 0.5 * best]
            s["attributes"]["agentrag.sentences_scored"] = len(cands)
        with tr.span("execute_tool support_check", **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "support_check", "gen_ai.tool.type": "function"}) as s:
            if SLOW["on"]:
                SLOW["n"] += 1
                if SLOW["n"] % SLOW["every"] == 0: time.sleep(SLOW["ms"] / 1000)
            ok = all(set(tokens(c[1])) <= set(tokens(C[c[2]]["text"])) for c in keep); s["attributes"]["agentrag.supported"] = ok
        root["attributes"]["agentrag.refused"] = "no"
        return dict(refused=False, text=" ".join(c[1] for c in keep), cites=list(dict.fromkeys(C[c[2]]["id"] for c in keep)))
