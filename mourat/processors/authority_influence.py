"""Authority influence assessment: Function adapter over comourat."""

from __future__ import annotations

import logging
import time

from comourat.influence.authority import (
    DEFAULT_SYSTEM_PROMPT,
    AuthorityInfluenceAssessorCore,
    AuthorityResult,
    AuthorityVerdict,
    _stable_identifier,
)
from comourat.models import PaperCandidate, PaperCandidateCollection

from mourat.base import Function
from mourat.monitoring import MonitoringHandler

logger = logging.getLogger(__name__)

__all__ = ["AuthorityInfluenceAssessor", "AuthorityResult", "AuthorityVerdict"]


def _format_author_details(paper: PaperCandidate) -> str:
    """Render authors and affiliations exactly as the core prompt sees them."""
    affiliations = getattr(paper, "affiliations", None)
    if affiliations:
        affiliation_text = "; ".join(
            f"{author}: {', '.join(institutions)}"
            for author, institutions in affiliations.items()
        )
    else:
        affiliation_text = "unknown"
    return f"  Authors: {paper.authors!r}\n  Affiliations: {affiliation_text}"


class AuthorityInfluenceAssessor(
    Function[PaperCandidateCollection, PaperCandidateCollection]
):
    """Write authority influence scores without assessing unknown affiliations.

    Candidates with available affiliations retain the Comourat core behavior,
    including score 0 after an assessment failure. Candidates with absent or
    empty affiliation mappings bypass the LLM and retain a null score. Every
    candidate is returned in its original order.
    """

    def __init__(
        self,
        monitoring_handler: MonitoringHandler,
        model,
        batch_size: int = 25,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        request_retries: int = 2,
        request_retry_delay_seconds: float = 2.0,
    ) -> None:
        self.core = AuthorityInfluenceAssessorCore(
            model=model,
            batch_size=batch_size,
            system_prompt=system_prompt,
            request_retries=request_retries,
            request_retry_delay_seconds=request_retry_delay_seconds,
        )
        self.core.time = time  # patch point: tests patch time.sleep here
        self.core.logger = logger  # patch point: tests patch logger.warning here
        super().__init__(monitoring_handler)

    def _run(
        self, data: PaperCandidateCollection
    ) -> tuple[PaperCandidateCollection, str]:
        known_indices = []
        unknown_indices = []
        for index, paper in enumerate(data.papers):
            if getattr(paper, "affiliations", None):
                known_indices.append(index)
            else:
                unknown_indices.append(index)

        # The neutral core sees a compacted collection. Keep the index mapping
        # so scores, rationales, and monitoring return to the original papers.
        known_collection = PaperCandidateCollection(
            papers=[data.papers[index] for index in known_indices]
        )
        affiliations = {
            known_position: getattr(data.papers[original_index], "affiliations")
            for known_position, original_index in enumerate(known_indices)
        }
        _, lines, core_verdicts = self.core.assess(known_collection, affiliations)
        assessment_lines = {
            original_index: lines[known_position + 1]
            for known_position, original_index in enumerate(known_indices)
        }
        verdicts_by_index = {
            known_indices[int(paper_id.removeprefix("paper_"))]: verdict
            for paper_id, verdict in core_verdicts.items()
        }
        failed_indices = [
            original_index
            for known_position, original_index in enumerate(known_indices)
            if f"paper_{known_position}" not in core_verdicts
        ]

        detailed_lines = [lines[0]]
        for index, paper in enumerate(data.papers):
            assessment_line = assessment_lines.get(index)
            if assessment_line is None:
                paper.influence_score = None
                assessment_line = (
                    f"- {_stable_identifier(paper)} | {paper.title} | "
                    "unassessable: unknown affiliations"
                )
            detailed_lines.append(assessment_line)
            detailed_lines.append(_format_author_details(paper))
            verdict = verdicts_by_index.get(index)
            if verdict is not None:
                rationale = " ".join((verdict.rationale or "").split())
                detailed_lines.append(f"  Rationale: {rationale or 'not provided'}")

        detailed_lines.append(
            f"Papers: {len(data.papers)}, scored: {len(core_verdicts)}, "
            "zero-scored (unassessable or failed): "
            f"{len(failed_indices)}"
        )
        detailed_lines.append(f"Unknown affiliations: {len(unknown_indices)}")
        if failed_indices:
            detailed_lines.append("Zero-scored papers:")
            detailed_lines.extend(
                f"- {data.papers[index].title}" for index in failed_indices
            )
        detailed_lines.append(lines[-1])
        return data, "\n".join(detailed_lines)
