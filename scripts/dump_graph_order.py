"""Write the order file of a graph cache (format: guesser/order.py). Needs only torch, so it runs on the cluster
without installing guesser. For the released members:
    python dump_graph_order.py ablations/graphs_clean/r9/train_physchem_v1.pt megascale_train_order.csv
"""
import collections
import csv
import sys

import torch

src, dst = sys.argv[1:3]
graphs = torch.load(src, weights_only=False)
seen = collections.Counter()
with open(dst, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pdb", "mutation", "occurrence", "ddg"])
    for item in graphs:
        k = (item["pdb"], item["mutation"])
        w.writerow([k[0], k[1], seen[k], repr(float(item["graph_pair"][1].y.reshape(-1)[0]))])
        seen[k] += 1
print(f"{len(graphs)} graph pairs -> {dst}")
