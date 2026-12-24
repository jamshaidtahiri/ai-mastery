YT = [
(4, "what a route costs",
 "Searches return routes; you often need their cost. Complete `route_minutes`: add up the minutes of each hop, looking each one up in `E` in either direction.",
'''def route_minutes(route):
    total = 0
    for a, b in zip(route, route[1:]):
        total += ...                 # E[(a, b)] if that key exists, else E[(b, a)]
    return total

print(route_minutes(["D", "B", "F", "H", "C"]))''',
'''try:
    a = route_minutes(["D", "B", "F", "H", "C"]); b = route_minutes(["C", "M", "D"]); c = route_minutes(["D", "M", "C"])
    if a == 9 and b == 13 and c == 13:
        print("Right: 9 minutes through the Bridge, Farm and Hill, against 13 by the Market. Breadth-first finds the route with fewest hops; only uniform cost is sure to find the 9.")
    else:
        print(f"Not yet: got {a} and {b}, expected 9 and 13. total += E[(a, b)] if (a, b) in E else E[(b, a)].")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cell above first, and replace the ... with E[(a, b)] if (a, b) in E else E[(b, a)].")''',
'''def route_minutes(route):
    total = 0
    for a, b in zip(route, route[1:]):
        total += E[(a, b)] if (a, b) in E else E[(b, a)]
    return total'''),
(8, "how many states a search may touch",
 "A tree with b choices at every step has b^k states at depth k. Complete `states_to_depth`, the total from depth 0 to d, and see how one extra step of depth multiplies the work.",
'''def states_to_depth(b, d):
    return ...                       # sum of b**k for k = 0, 1, ..., d

print(states_to_depth(10, 5), states_to_depth(3, 4))''',
'''try:
    a = states_to_depth(10, 5); c = states_to_depth(3, 4)
    if a == bfs_states == 111111 and c == 121:
        print(f"Right: {a:,} states for b = 10 to depth 5, and {states_to_depth(10, 6):,} to depth 6: one more step costs ten times the work. That is why good heuristics (Lesson 15) matter.")
    else:
        print(f"Not yet: got {a} and {c}, expected 111111 and 121. Return sum(b ** k for k in range(d + 1)).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with sum(b ** k for k in range(d + 1)).")''',
'''def states_to_depth(b, d):
    return sum(b ** k for k in range(d + 1))'''),
]
