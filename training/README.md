# Training order

Training order of the released members: one row per MegaScale train graph pair (186,617 singles +
85,253 doubles) in the order of the cluster cache they were trained on
(`ablations/graphs_clean/r9/train_physchem_v1.pt`), written by `scripts/dump_graph_order.py`.
Use with `guesser train --order training/megascale_train_order.csv`; format in `guesser/order.py`.
`occurrence` counts repeat measurements of one mutation (none in this set).
