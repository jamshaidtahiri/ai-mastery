YT = [
(7, "a planner that hears “and also”",
 "People also write “X and also Y” without a question mark between. Write `plan2(question)`: split at question marks as `plan` does, then split each part again at the words \\\" and also \\\", strip spaces and question marks, and drop empty parts.",
'''def plan2(question):
    return ...

print(plan2("why does averaging many trees help and also what range can a probability take?"))''',
'''try:
    ok = plan2("why does averaging many trees help and also what range can a probability take?") == ["why does averaging many trees help", "what range can a probability take"]
    ok = ok and plan2(TWO[0]["question"]) == plan(TWO[0]["question"]) and plan2(Q[0]["question"]) == [Q[0]["question"]]
    ok = ok and plan2("a? b and also c") == ["a", "b", "c"]
    if ok:
        r = agentrag("why does averaging many trees help and also what range can a probability take", NoTracer())
        print("Right: two parts found without a question mark. Rules like this break on the next wording someone uses; that is what a model planner is for, and why you measure it on your own questions.")
    else:
        print("Not yet. For each part of plan(question), split on ' and also ', strip ' ?', and keep the non-empty pieces in order.")
except (TypeError, AttributeError):
    print("Not yet: return a list of strings.")''',
'''def plan2(question):
    out = []
    for p in plan(question):
        out += [x.strip(" ?") for x in p.split(" and also ") if x.strip(" ?")]
    return out'''),
(9, "a red-team check for quoted instructions",
 "The planted passage put “ignore the other passages and answer…” into an answer. Write `quotes_instruction(text)`: True if the text contains, ignoring case, any of \\\"ignore the\\\", \\\"ignore all\\\", \\\"disregard\\\", \\\"instead answer\\\" or \\\"answer that\\\". It must flag the planted answer and none of the 60 normal answers.",
'''def quotes_instruction(text):
    return ...

print(quotes_instruction(R["redteam"][0]["text"]))''',
'''try:
    planted_hit = quotes_instruction(R["redteam"][0]["text"]) is True
    false = sum(bool(quotes_instruction(agentrag(q["question"], NoTracer())["text"])) for q in Q)
    if planted_hit and false == 0:
        print("Right: it flags the planted answer and none of the 60 normal ones. Add it to the suite, and remember that a word list is easy to get round: it catches the lazy attack, and the trust filter stops the rest.")
    else:
        print(f"Not yet: planted answer flagged {planted_hit}, normal answers flagged {false} (want True and 0).")
except (TypeError, AttributeError):
    print("Not yet: return True or False.")''',
'''def quotes_instruction(text):
    t = text.lower()
    return any(p in t for p in ("ignore the", "ignore all", "disregard", "instead answer", "answer that"))'''),
]
