"""Linker P/R/F1 scoring."""
from linker.types import LinkResult, GoldSpan


def score(predictions: list[LinkResult], gold: list[GoldSpan]) -> dict:
    """Compute precision, recall, F1 over (node_id, type_label) tuples.

    Triple-stated methodology (verbatim in lab-spec.md, lab guide page, and
    this docstring):

    - Predictions are filtered to the gold span set (same doc_id, start, end)
      before scoring; predictions on spans absent from gold are dropped.
    - A span is a true positive iff the predicted (node_id, type_label)
      EXACTLY matches gold AND gold is non-NIL.
    - A prediction of a wrong (node_id, type_label) on a non-NIL gold is a
      false positive AND a false negative on that span.
    - A NIL prediction on a non-NIL gold is a false negative only.
    - A non-NIL prediction on a NIL gold is a false positive only.
    - A NIL prediction on a NIL gold is a true negative (not counted in
      precision or recall).
    - Aggregation is macro-average across documents (per-doc P/R/F1 averaged
      with equal weight per doc; docs with no gold spans are skipped).

    Returns {'precision': float, 'recall': float, 'f1': float}.
    """
    gold_by_doc = {}
    for g in gold:
        gold_by_doc.setdefault(g.doc_id, []).append(g)

    pred_by_doc = {}
    for p in predictions:
        pred_by_doc.setdefault(p.doc_id, []).append(p)

    doc_precisions = []
    doc_recalls = []
    doc_f1s = []

    for doc_id, doc_gold in gold_by_doc.items():
        if not doc_gold:
            continue

        gold_map = {(g.start, g.end): g for g in doc_gold}
        doc_preds = pred_by_doc.get(doc_id, [])
        
        pred_map = {}
        for p in doc_preds:
            if (p.start, p.end) in gold_map:
                pred_map[(p.start, p.end)] = p

        tp = 0
        fp = 0
        fn = 0

        for (start, end), g in gold_map.items():
            p = pred_map.get((start, end))

            gold_id = g.gold_node_id
            gold_type = g.gold_type_label
            
            pred_id = p.predicted_node_id if p else None
            pred_type = p.predicted_type_label if p else None

            gold_is_nil = (gold_id is None)
            pred_is_nil = (pred_id is None)

            if not gold_is_nil and not pred_is_nil:
                if pred_id == gold_id and pred_type == gold_type:
                    tp += 1
                else:
                    fp += 1
                    fn += 1
            elif not gold_is_nil and pred_is_nil:
                fn += 1
            elif gold_is_nil and not pred_is_nil:
                fp += 1

        if (tp + fp) > 0:
            p_doc = tp / (tp + fp)
        else:
            p_doc = 0.0

        if (tp + fn) > 0:
            r_doc = tp / (tp + fn)
        else:
            r_doc = 0.0

        if (p_doc + r_doc) > 0:
            f1_doc = (2 * p_doc * r_doc) / (p_doc + r_doc)
        else:
            f1_doc = 0.0

        doc_precisions.append(p_doc)
        doc_recalls.append(r_doc)
        doc_f1s.append(f1_doc)

    if not doc_precisions:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    macro_p = sum(doc_precisions) / len(doc_precisions)
    macro_r = sum(doc_recalls) / len(doc_recalls)
    macro_f1 = sum(doc_f1s) / len(doc_f1s)

    return {"precision": macro_p, "recall": macro_r, "f1": macro_f1}