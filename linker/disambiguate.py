"""Disambiguation: pick a single candidate, or abstain (NIL).

Inputs to disambiguate():
  - candidates_ : the list returned by linker.candidates.candidates()
  - ner_label   : the spaCy NER label of the span (e.g., "ORG", "GPE", "FOOD")
  - doc_resolved: the list of LinkResult records already resolved in this
                  document (in document order). Used for co-occurrence
                  signal — a candidate that connects (1 hop in Cypher) to
                  an already-resolved entity is more likely correct.

Required signals (any subset whose combination cleanly resolves the
candidate set, in priority order):
  (a) Length-1 candidate list -> resolved-unique.
  (b) Type compatibility via NER_LABEL_TO_KG_TYPE -> resolved-by-type
      when exactly one candidate matches the allowed labels.
  (c) Hierarchical type compatibility via [:SUBCLASS_OF*0..] -> e.g.,
      a candidate of label :Cuisine resolves when ner_label is "FOOD"
      because :Cuisine is reachable under the type-compatible umbrella.
      reason token = "resolved-by-hierarchy".
  (d) Co-occurrence with doc_resolved entities via 1-hop Cypher MATCH:
      among the surviving candidates, prefer the one with the highest
      neighbour overlap. reason token = "resolved-by-context".
  (e) None of the above resolve -> (None, "nil-no-candidates") when
      candidates_ is empty, else (None, "nil-ambiguous").

Returns: (chosen_candidate_dict_or_None, reason_token).
"""


# NER label -> set of KG labels that are directly type-compatible.
# Learner extends this table for the full evaluation set; two seed entries
# are provided as exemplars.
NER_LABEL_TO_KG_TYPE: dict[str, set[str]] = {
    "PERSON": {"Author"},
    "ORG": {"Author"},
    "GPE": {"Cuisine"},
    "FOOD": {"Cuisine", "Ingredient"},
    "INGREDIENT": {"Ingredient"},
    "TECHNIQUE": {"Technique"},
}


def disambiguate(
    driver,
    candidates_: list[dict],
    ner_label: str,
    doc_resolved: list,
) -> tuple[dict | None, str]:
    """Return (chosen_candidate_or_None, reason_token).

    See the module docstring for the required signals and reason tokens.

    Implementation guidance:
      - Handle the trivial cases first (empty list, length-1 list).
      - Apply the NER_LABEL_TO_KG_TYPE filter. If exactly one candidate
        survives, return it with reason "resolved-by-type".
      - For the hierarchical case, the load-bearing Cypher shape is:
            MATCH (c:Entity {id: $cand_id})
            MATCH (c)-[:SUBCLASS_OF*0..]->(ancestor:Entity)
            RETURN collect(labels(ancestor)) AS ancestor_labels
        Then check whether ancestor labels intersect the type-compatible
        set. The "*0.." length means the candidate itself counts as a
        depth-0 ancestor, so a direct match resolves here too.
      - For co-occurrence, MATCH a 1-hop neighbourhood from each candidate
        and count how many doc_resolved node ids appear in it. Highest
        count wins; ties fall through to "nil-ambiguous".
    """
    if not candidates_:
        return (None, "nil-no-candidates")
        
    if len(candidates_) == 1:
        return (candidates_[0], "resolved-unique")

    allowed_types = NER_LABEL_TO_KG_TYPE.get(ner_label, set())

    type_survivors = []
    for cand in candidates_:
        if any(label in allowed_types for label in cand["labels"]):
            type_survivors.append(cand)
            
    if len(type_survivors) == 1:
        return (type_survivors[0], "resolved-by-type")

    hierarchy_survivors = []
    hierarchy_query = """
    MATCH (c:Entity {id: $cand_id})
    MATCH (c)-[:SUBCLASS_OF*0..]->(ancestor:Entity)
    RETURN collect(labels(ancestor)) AS ancestor_labels
    """
    
    with driver.session() as session:
        for cand in candidates_:
            res = session.run(hierarchy_query, cand_id=cand["id"])
            record = res.single()
            if record:
                all_ancestor_labels = set()
                for labels_list in record["ancestor_labels"]:
                    for label in labels_list:
                        if label != "Entity":
                            all_ancestor_labels.add(label)
                if any(label in allowed_types for label in all_ancestor_labels):
                    hierarchy_survivors.append(cand)

    if len(hierarchy_survivors) == 1:
        return (hierarchy_survivors[0], "resolved-by-hierarchy")

    pool_to_rank = hierarchy_survivors if hierarchy_survivors else type_survivors if type_survivors else candidates_

    resolved_ids = []
    for r in doc_resolved:
        if hasattr(r, 'predicted_node_id') and r.predicted_node_id is not None:
            resolved_ids.append(r.predicted_node_id)
        elif isinstance(r, dict) and r.get('predicted_node_id') is not None:
            resolved_ids.append(r['predicted_node_id'])

    if resolved_ids:
        cooccurrence_query = """
        MATCH (c:Entity {id: $cand_id})-[r]-(neighbor:Entity)
        WHERE neighbor.id IN $resolved_ids
        RETURN count(distinct neighbor) AS overlap
        """
        
        best_cand = None
        max_overlap = -1
        is_tie = False
        
        with driver.session() as session:
            for cand in pool_to_rank:
                res = session.run(cooccurrence_query, cand_id=cand["id"], resolved_ids=resolved_ids)
                record = res.single()
                overlap = record["overlap"] if record else 0
                
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_cand = cand
                    is_tie = False
                elif overlap == max_overlap and overlap > 0:
                    is_tie = True
                    
        if max_overlap > 0 and not is_tie:
            return (best_cand, "resolved-by-context")

    return (None, "nil-ambiguous")