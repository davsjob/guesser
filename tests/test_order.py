"""Order files put rebuilt graph pairs back in training order (guesser/order.py)."""
import random

import numpy as np

from guesser.order import graph_order, read_order, reorder, write_order


class _G:
    def __init__(self, y):
        self.y = np.array([y])


def _item(pdb, mut, y):
    return {"pdb": pdb, "mutation": mut, "graph_pair": (_G(y), _G(y))}


def test_reorder_roundtrip(tmp_path):
    graphs = [_item(f"P{i % 7}.pdb", f"m{i % 11}", float(i)) for i in range(60)]
    graphs += [_item("P0.pdb", "m0", 100.5), _item("P0.pdb", "m0", -3.25)]   # repeated measurements
    path = tmp_path / "order.csv"
    write_order(graphs, path)
    shuffled = graphs[:]
    random.Random(0).shuffle(shuffled)
    back = reorder(shuffled, str(path))
    assert [id(g) for g in back] == [id(g) for g in graphs]
    assert graph_order(back) == graph_order(graphs)
    assert len(read_order(str(path))) == len(graphs)


def test_reorder_rejects_mismatch(tmp_path):
    graphs = [_item("A.pdb", "m1", 1.0), _item("A.pdb", "m2", 2.0)]
    path = tmp_path / "order.csv"
    write_order(graphs, path)
    try:
        reorder(graphs[:1], str(path))
    except ValueError:
        return
    raise AssertionError("missing pair not reported")
