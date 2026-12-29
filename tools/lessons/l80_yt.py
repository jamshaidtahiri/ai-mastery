YT = [
(3, "point to the first bad entry",
 "A yes or no is not enough for an investigation. Write `first_bad(log, mac_key=None)`: walk the chain as `verify_chain` does and return the index of the first entry whose `prev` or `h` is wrong, or `None` if the whole chain is good.",
'''def first_bad(log, mac_key=None):
    prev = "0" * 64
    ...

print(first_bad(LOG), first_bad(bad))''',
'''try:
    gone = LOG[:10] + LOG[11:]; swapped = LOG[:20] + [LOG[21], LOG[20]] + LOG[22:]
    got = [first_bad(LOG), first_bad(bad), first_bad(gone), first_bad(swapped)]
    if got == [None, 40, 10, 20]:
        print("Right: a changed entry is caught at itself, a deleted one at the entry after the gap, a swap at the first moved entry. Everything before that point is still proven; investigate from there.")
    else:
        print(f"Not yet: got {got}, want [None, 40, 10, 20]. In the loop over enumerate(log), return i as soon as e['prev'] != prev or e['h'] != want; at the end return None.")
except (KeyError, TypeError):
    print("Not yet: compute want exactly as verify_chain does.")''',
'''def first_bad(log, mac_key=None):
    prev = "0" * 64
    for i, e in enumerate(log):
        body = line({k: v for k, v in e.items() if k != "h"}).encode()
        want = hmac.new(mac_key, body, "sha256").hexdigest() if mac_key else H(body)
        if e["prev"] != prev or e["h"] != want:
            return i
        prev = e["h"]
    return None'''),
(5, "a witness keeps yesterday's head",
 "Someone outside the system keeps the signed head from yesterday. Today's log is honest only if it **extends** that head. Write `extends(old_head, log)`: True when the old head's signature checks out, the log has at least `old_head[\"count\"]` entries, the entry at position `count - 1` has hash `old_head[\"last\"]`, and the whole chain verifies.",
'''def extends(old_head, log):
    ...

L1 = chain(EV[:60]); yesterday = signed_head(L1)
print(extends(yesterday, chain(EV)))''',
'''try:
    L1 = chain(EV[:60]); yesterday = signed_head(L1)
    grown = chain(EV); cut = chain(EV[:50])
    rewritten = copy.deepcopy(EV); rewritten[30]["decision"] = flip(rewritten[30]["decision"]); rewritten = chain(rewritten)
    forged = dict(yesterday, last="f" * 64)
    got = [extends(yesterday, grown), extends(yesterday, cut), extends(yesterday, rewritten), extends(forged, grown)]
    if got == [True, False, False, False]:
        print("Right: growing is fine; cutting back below yesterday's count, or rewriting anything yesterday's head already covered, is caught even though today's chain is internally perfect. That is why the head goes to someone who cannot edit the log.")
    else:
        print(f"Not yet: got {got}, want [True, False, False, False]. Check the signature (as head_ok does), then len(log) >= count, log[count-1]['h'] == last, verify_chain(log).")
except (IndexError, InvalidSignature):
    print("Not yet: check the length before reading log[count - 1], and catch InvalidSignature.")''',
'''def extends(old_head, log):
    try:
        PK.verify(bytes.fromhex(old_head["sig"]), line({"count": old_head["count"], "last": old_head["last"]}).encode())
    except InvalidSignature:
        return False
    c = old_head["count"]
    return len(log) >= c and log[c - 1]["h"] == old_head["last"] and verify_chain(log)'''),
(7, "make the proof",
 "Write `path(m, leaves)`, the inclusion proof for leaf number `m`, as a list of `(side, hash)` pairs that `check` accepts. Split at `k = split(len(leaves))`. If `m < k` the leaf is on the left: take the left half's path and add `(\"R\", mth(right half))`; otherwise take the right half's path for `m - k` and add `(\"L\", mth(left half))`. One leaf has an empty path.",
'''def path(m, leaves):
    if len(leaves) == 1:
        return []
    ...

print(path(2, four))''',
'''try:
    ok4 = path(2, four) == proof_C
    L13 = [line(e).encode() for e in EV[:13]]; r13 = mth(L13)
    all13 = all(check(L13[m], path(m, L13), r13) for m in range(13))
    big = [line(e).encode() for e in EV] * 10; rb = mth(big); pb = path(777, big)
    if ok4 and all13 and check(big[777], pb, rb) and len(pb) == 10:
        print(f"Right: every one of 13 leaves proves into the root, and in a log of 1,000 entries one proof is {len(pb)} hashes, 320 bytes. Our run with 100,000 entries needed 17 hashes, 544 bytes, checked in a few microseconds.")
    else:
        print(f"Not yet: C's proof matches? {ok4}; all 13 prove? {all13}; proof length in 1,000: {len(pb)} (want 10).")
except (TypeError, RecursionError):
    print("Not yet: return a list in every case, and recurse on a smaller half each time.")''',
'''def path(m, leaves):
    if len(leaves) == 1:
        return []
    k = split(len(leaves))
    if m < k:
        return path(m, leaves[:k]) + [("R", mth(leaves[k:]))]
    return path(m - k, leaves[k:]) + [("L", mth(leaves[:k]))]'''),
]
