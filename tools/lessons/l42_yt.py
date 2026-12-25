YT = [
(1, "the Bradley-Terry chance",
 "Complete `prefer_chance`: the chance that reply A beats reply B, σ(rA − rB), and `bt_loss`, minus the log of that chance when A won.",
'''def prefer_chance(rA, rB):
    return ...                       # 1 / (1 + e to the minus (rA - rB))

def bt_loss(rA, rB):
    return float(-np.log(prefer_chance(rA, rB)))

print(round(prefer_chance(2.0, 1.0), 3), round(bt_loss(2.0, 1.0), 3))''',
'''try:
    a, b, c = prefer_chance(2.0, 1.0), prefer_chance(1.0, 1.0), bt_loss(2.0, 1.0)
    if abs(a - 0.7311) < 1e-3 and abs(b - 0.5) < 1e-9 and abs(c - 0.3133) < 1e-3:
        print("Right: 0.731 and a loss of 0.313, as on the page; equal scores give an even chance.")
    else:
        print(f"Not yet: got {a}. Return 1 / (1 + np.exp(-(rA - rB))).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with 1 / (1 + np.exp(-(rA - rB))).")''',
'''def prefer_chance(rA, rB):
    return 1 / (1 + np.exp(-(rA - rB)))

def bt_loss(rA, rB):
    return float(-np.log(prefer_chance(rA, rB)))'''),
(3, "the DPO loss for one pair",
 "Complete `dpo_pair_loss` from four log-chances: the chosen and rejected replies under the trained model and the frozen reference.",
'''def dpo_pair_loss(pol_w, ref_w, pol_l, ref_l, beta=0.1):
    z = ...                          # beta times (gain of the chosen reply minus gain of the rejected one)
    return float(np.log(1 + np.exp(-z)))     # the same as -ln sigma(z)

print(round(dpo_pair_loss(-40.0, -42.0, -45.0, -44.0), 3))''',
'''try:
    a = dpo_pair_loss(-40.0, -42.0, -45.0, -44.0); b = dpo_pair_loss(-42.0, -42.0, -44.0, -44.0); c = dpo_pair_loss(-40.0, -42.0, -45.0, -44.0, beta=1.0)
    if abs(a - 0.5544) < 1e-3 and abs(b - np.log(2)) < 1e-9 and abs(c - 0.0486) < 1e-3:
        print("Right: 0.554 as on the page; 0.693 (ln 2) when nothing has moved from the reference; and with beta 1 the same margin already gives a small loss of 0.049.")
    else:
        print(f"Not yet: got {a}. z = beta * ((pol_w - ref_w) - (pol_l - ref_l)).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with beta * ((pol_w - ref_w) - (pol_l - ref_l)).")''',
'''def dpo_pair_loss(pol_w, ref_w, pol_l, ref_l, beta=0.1):
    z = beta * ((pol_w - ref_w) - (pol_l - ref_l))
    return float(np.log(1 + np.exp(-z)))'''),
(7, "the hidden reward DPO learned",
 "DPO's model holds a reward: β × (log-chance under the tuned model − log-chance under the reference). Complete `implied_reward` and compare a kind and an unkind reply.",
'''def implied_reward(text, prompt="JULIET:\\n", beta=0.1):
    with torch.no_grad():
        gain = seq_logp(net, enc(prompt)[None], enc(text)[None]) - seq_logp(ref, enc(prompt)[None], enc(text)[None])
    return ...                       # beta times the gain, as a plain float

print(round(implied_reward("O gentle love, my sweet and noble friend."), 2), round(implied_reward("O bloody villain, death and foul murder."), 2))''',
'''try:
    k, u = implied_reward("O gentle love, my sweet and noble friend."), implied_reward("O bloody villain, death and foul murder.")
    if isinstance(k, float) and k > u:
        print(f"Right: the kind line gets {k:.2f}, the unkind one {u:.2f}. DPO's model really is its own reward model, as the paper's title says.")
    else:
        print(f"Not yet: got {k} and {u}. Return float(beta * gain).")
except (TypeError, ValueError):
    print("Not yet: run the cells above first, and replace the ... with float(beta * gain).")''',
'''def implied_reward(text, prompt="JULIET:\\n", beta=0.1):
    with torch.no_grad():
        gain = seq_logp(net, enc(prompt)[None], enc(text)[None]) - seq_logp(ref, enc(prompt)[None], enc(text)[None])
    return float(beta * gain)'''),
]
