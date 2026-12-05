"""Local greedy reference reconstruction, distinct from canonical RIVA MeanShift."""

from scipy.spatial import cKDTree
import numpy as np


def constrained_clusters(frame, radius):
    points = frame.to_dict("records")
    if len(points) < 2:
        return [[p] for p in points]
    xy = np.array([[p["x"], p["y"]] for p in points], float)
    pairs = cKDTree(xy).query_pairs(radius, output_type="ndarray")
    edges = sorted(
        (
            (float(np.linalg.norm(xy[i] - xy[j])), int(i), int(j))
            for i, j in pairs
            if points[int(i)]["annotator_id"] != points[int(j)]["annotator_id"]
        )
    )
    parent = list(range(len(points)))
    members = {i: [i] for i in range(len(points))}
    experts = {i: {points[i]["annotator_id"]} for i in range(len(points))}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, i, j in edges:
        a, b = (find(i), find(j))
        if a == b or experts[a] & experts[b]:
            continue
        if (
            max((np.linalg.norm(xy[x] - xy[y]) for x in members[a] for y in members[b]))
            > radius
        ):
            continue
        if b < a:
            a, b = (b, a)
        parent[b] = a
        members[a].extend(members.pop(b))
        experts[a].update(experts.pop(b))
    return [[points[i] for i in members[root]] for root in sorted(members)]
