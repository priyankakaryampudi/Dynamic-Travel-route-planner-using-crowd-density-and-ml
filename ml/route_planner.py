"""
Small Dijkstra demonstration for crowd-aware route selection.

Edge weight = travel time + crowd penalty.
Lower crowd density therefore makes a route more attractive when
travel time is similar.
"""
import heapq

GRAPH = {
    "Delhi": [("Agra", 4.0, 0.81), ("Jaipur", 5.0, 0.74)],
    "Agra": [("Delhi", 4.0, 0.81), ("Jaipur", 4.5, 0.58)],
    "Jaipur": [("Delhi", 5.0, 0.74), ("Agra", 4.5, 0.58), ("Mumbai", 10.0, 0.65)],
    "Mumbai": [("Jaipur", 10.0, 0.65), ("Goa", 8.0, 0.57)],
    "Goa": [("Mumbai", 8.0, 0.57)]
}

def dijkstra(source, target, crowd_penalty=3.0):
    queue = [(0.0, source, [source])]
    best = {source: 0.0}
    while queue:
        cost, node, path = heapq.heappop(queue)
        if node == target:
            return cost, path
        if cost > best.get(node, float("inf")):
            continue
        for nxt, hours, density in GRAPH.get(node, []):
            weight = hours + crowd_penalty * density
            new_cost = cost + weight
            if new_cost < best.get(nxt, float("inf")):
                best[nxt] = new_cost
                heapq.heappush(queue, (new_cost, nxt, path + [nxt]))
    return None, []

if __name__ == "__main__":
    cost, path = dijkstra("Delhi", "Goa")
    print("Route:", " -> ".join(path))
    print("Crowd-aware cost:", round(cost, 2))
