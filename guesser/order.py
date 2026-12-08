"""Training-set order files.

The released members were trained on graphs in the order of the original cluster cache. `guesser build-graphs`
writes graphs grouped by PDB, so rebuilt graphs hold the same pairs in another order, and a seeded run then
draws different batches. An order file fixes that: one row per graph pair, in training order, with columns
pdb, mutation, occurrence (0 for the first pair with that pdb and mutation, 1 for the next, ...) and ddg.
`reorder` puts any list of graph pairs into that order, matching repeated measurements of the same mutation by
their label, as the cluster merge script did. Pass the file to `guesser train --order`.
"""
import collections
import csv


def _label(item):
    return float(item["graph_pair"][1].y.reshape(-1)[0])


def graph_order(graphs):
    """Rows (pdb, mutation, occurrence, ddg) describing the order of `graphs`."""
    seen = collections.Counter()
    rows = []
    for item in graphs:
        k = (item["pdb"], item["mutation"])
        rows.append({"pdb": k[0], "mutation": k[1], "occurrence": seen[k], "ddg": repr(_label(item))})
        seen[k] += 1
    return rows


def write_order(graphs, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pdb", "mutation", "occurrence", "ddg"])
        w.writeheader()
        w.writerows(graph_order(graphs))


def read_order(path):
    with open(path, newline="") as f:
        return [dict(r, occurrence=int(r["occurrence"]), ddg=float(r["ddg"])) for r in csv.DictReader(f)]


def reorder(graphs, order, atol=1e-5):
    """Return `graphs` in the order given by `order` (rows from read_order, or a path).

    Every row must be matched by exactly one graph pair and every pair must be used; otherwise ValueError.
    Pairs sharing (pdb, mutation) are matched to rows by their ddG label."""
    if isinstance(order, str):
        order = read_order(order)
    pool = collections.defaultdict(list)
    for item in graphs:
        pool[(item["pdb"], item["mutation"])].append(item)
    out, problems = [], []
    for r in order:
        cand = pool.get((r["pdb"], r["mutation"]), [])
        j = next((j for j, it in enumerate(cand) if abs(_label(it) - r["ddg"]) <= atol), None)
        if j is None:
            problems.append(f"{r['pdb']} {r['mutation']} (occurrence {r['occurrence']}, ddG {r['ddg']})")
            continue
        out.append(cand.pop(j))
    left = sum(len(v) for v in pool.values())
    if problems or left:
        raise ValueError(f"order file does not match the graphs: {len(problems)} rows unmatched "
                         f"(first: {problems[:3]}), {left} graph pairs not in the order file")
    return out
