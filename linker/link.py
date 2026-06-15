"""Orchestrator for the entity-linking pipeline."""

from linker.candidates import candidates
from linker.disambiguate import disambiguate


class LinkResult:
    """Structured record for one resolved NER span."""

    def __init__(
        self,
        doc_id: str,
        start: int,
        end: int,
        surface: str,
        predicted_node_id: str | None,
        predicted_type_label: str | None,
        reason: str,
    ):
        self.doc_id = doc_id
        self.start = start
        self.end = end
        self.surface = surface
        self.predicted_node_id = predicted_node_id
        self.predicted_type_label = predicted_type_label
        self.reason = reason

    def __repr__(self) -> str:
        return (
            f"LinkResult({self.surface!r} -> {self.predicted_node_id}, "
            f"type={self.predicted_type_label}, reason={self.reason})"
        )


def link(driver, doc_id: str, text: str, ner_spans: list[tuple]) -> list[LinkResult]:
    """Orchestrate candidate generation and disambiguation across NER spans.

    Iterate ner_spans in document order so that doc_resolved grows monotonically.
    """
    output_results = []

    for span in ner_spans:
        start, end, surface, ner_label = span

        cands = candidates(driver, surface)

        if not cands:
            result = LinkResult(
                doc_id=doc_id,
                start=start,
                end=end,
                surface=surface,
                predicted_node_id=None,
                predicted_type_label=None,
                reason="nil-no-candidates",
            )
        elif len(cands) == 1:
            result = LinkResult(
                doc_id=doc_id,
                start=start,
                end=end,
                surface=surface,
                predicted_node_id=cands[0]["id"],
                predicted_type_label=cands[0]["labels"][0],
                reason="resolved-unique",
            )
        else:
            chosen_cand, reason_token = disambiguate(
                driver, cands, ner_label, output_results
            )
            if chosen_cand:
                result = LinkResult(
                    doc_id=doc_id,
                    start=start,
                    end=end,
                    surface=surface,
                    predicted_node_id=chosen_cand["id"],
                    predicted_type_label=chosen_cand["labels"][0],
                    reason=reason_token,
                )
            else:
                result = LinkResult(
                    doc_id=doc_id,
                    start=start,
                    end=end,
                    surface=surface,
                    predicted_node_id=None,
                    predicted_type_label=None,
                    reason=reason_token,
                )

        output_results.append(result)

    return output_results