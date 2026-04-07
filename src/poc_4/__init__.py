"""PoC4: cheap, data-centric hypotheses to boost metrics.

PoC4 focuses on:
- consistent implicit semantics (binarize + threshold)
- dataset filtering tricks (min user/item positives)
- NCF-style evaluation (leave-one-out + 99 negatives)
- lightweight ensembling/calibration (no reranker training)
- optional NCF pretraining (GMF + MLP -> NeuMF init)
"""

