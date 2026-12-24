YT = [
(1, "minimax on a two-level tree",
 "MAX picks a move, then MIN picks the leaf worst for MAX. Complete `best_move`: it returns the move whose worst outcome is best, and that outcome.",
'''def best_move(tree):
    worst = {move: ... for move, leaves in tree.items()}   # MIN's reply to each move
    move = max(worst, key=worst.get)
    return move, worst[move]

print(best_move(TREE))''',
'''try:
    a = best_move(TREE); b = best_move({"X": [3, 3], "Y": [100, -1]})
    if tuple(a) == ("B", 6) and tuple(b) == ("X", 3):
        print("Right: B, worth 6. In the second tree Y has the biggest prize but MIN will answer with -1, so X's sure 3 is the minimax choice.")
    else:
        print(f"Not yet: got {a} and {b}, expected ('B', 6) and ('X', 3). worst[move] = min(leaves).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with min(leaves).")''',
'''def best_move(tree):
    worst = {move: min(leaves) for move, leaves in tree.items()}
    move = max(worst, key=worst.get)
    return move, worst[move]'''),
(6, "which child MCTS visits next",
 "Complete `pick_child`: the child with the highest UCB score. Children that were never visited come first, since their score is infinite.",
'''def pick_child(children, parent_visits):
    """children: {name: (wins, visits)}"""
    def score(name):
        wins, visits = children[name]
        if visits == 0:
            return math.inf
        return ...                   # the ucb function above
    return max(children, key=score)

print(pick_child({"A": (6, 10), "B": (3, 4)}, 14))''',
'''try:
    a = pick_child({"A": (6, 10), "B": (3, 4)}, 14); b = pick_child({"A": (6, 10), "B": (3, 4), "C": (0, 0)}, 14); c = pick_child({"A": (80, 100), "B": (1, 20)}, 120)
    if a == "B" and b == "C" and c == "A":
        print("Right: B, whose fewer visits earn it a bigger exploring bonus; a new move C goes first; once A has 100 visits and an 80% win rate it beats a move that won 1 in 20. UCB balances trying and trusting.")
    else:
        print(f"Not yet: got {a}, {b}, {c}, expected B, C, A. Return ucb(wins, visits, parent_visits).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with ucb(wins, visits, parent_visits).")''',
'''def pick_child(children, parent_visits):
    def score(name):
        wins, visits = children[name]
        if visits == 0:
            return math.inf
        return ucb(wins, visits, parent_visits)
    return max(children, key=score)'''),
]
