"""Accident reasoning service — wraps src/reasoning and validates the structured report.

Provides a single public function :func:`analyze_accident` that produces a
structured liability assessment from the VLM description, tracking data, and
retrieved laws.

In mock mode a hard-coded :data:`_MOCK_REPORT` is returned immediately.  In
real mode the function calls
:func:`reasoning.reasoning_accident.analyze_accident` and validates the
response against :class:`~schemas.accident.ReasoningReport`.
"""
import re

_MOCK_REPORT = {
    "overall_assessment": (
        "Based on the video analysis and tracking data, Vehicle 1 appears to have failed to "
        "yield at the intersection, resulting in a collision with Vehicle 2. The evidence "
        "suggests primary fault lies with Vehicle 1."
    ),
    "vehicles": [
        {
            "id": 1,
            "role": "primary_at_fault",
            "violations": ["failure_to_yield", "speeding"],
            "fault_percentage": 75,
        },
        {
            "id": 2,
            "role": "secondary",
            "violations": [],
            "fault_percentage": 25,
        },
    ],
    "violations": [
        {
            "law_section": "1110",
            "description": "Failure to obey traffic control device",
            "severity": "major",
        },
        {
            "law_section": "1111",
            "description": "Unsafe speed for conditions",
            "severity": "moderate",
        },
    ],
    "confidence": 0.72,
    "limitations": [
        "Video resolution limits precise speed estimation",
        "Partial occlusion during critical moment",
        "Mock analysis — real OpenAI reasoning not enabled",
    ],
}
"""Canned liability report returned when ``settings.reasoning_mock = True``."""


def _canonical_section(value: str) -> str:
    """Normalize a law citation to a comparable section ID.

    Handles ``VTL-1111``, ``VTL § 1111``, ``1111(a)1``, ``1111-a-1``, and
    ``1111A1`` all collapsing to the same dashed form.
    """
    text = str(value or "").strip().upper()
    text = re.sub(r"^(?:VTL|SECTION)\b[-\s]*", "", text)
    text = text.replace("§", "")
    text = re.sub(r"[()]", "-", text)
    text = re.sub(r"[^A-Z0-9]+", "-", text)
    text = re.sub(r"(?<=\d)(?=[A-Z])|(?<=[A-Z])(?=\d)", "-", text)
    return re.sub(r"-+", "-", text).strip("-")


def _is_retrieved_section(citation: str, known_sections: set[str]) -> bool:
    """Return whether a citation refers to a retrieved section or its subdivision.

    A model often expands ``VTL § 1111`` into ``1111(a)1``.  Such a
    parenthetical subdivision is accepted when the retrieved base section
    (``1111``) or one of its retrieved subdivisions (``1111-a``) is present.
    A separate lettered section such as ``1111-f`` still requires an exact
    match, so unretrieved owner-liability sections are not accepted merely
    because the base section was retrieved.
    """
    raw = str(citation or "").strip()
    cited = _canonical_section(raw)
    if not cited:
        return False
    known = {_canonical_section(value) for value in known_sections}
    known.discard("")
    if cited in known:
        return True
    if "(" in raw or ")" in raw:
        return any(
            cited == section or cited.startswith(f"{section}-")
            for section in known
        )
    return False


def analyze_accident(
    description: str,
    tracking_data: dict,
    laws: list[dict],
    settings,
    user_context: dict | None = None,
) -> dict:
    """Return a structured liability assessment dict.

    In mock mode returns :data:`_MOCK_REPORT` immediately.  In real mode:
    1. Calls :func:`reasoning.reasoning_accident.analyze_accident` with the
       description, compressed tracking summary, and retrieved laws.
    2. Validates the raw response against
       :class:`~schemas.accident.ReasoningReport` to ensure it is well-formed.
    3. Raises :class:`RuntimeError` on validation errors so the pipeline
       marks the accident as failed rather than storing malformed data.

    Args:
        description: VLM scene description string from the VLM service.
        tracking_data: Full tracking result dict from the tracking service.
        laws: List of retrieved traffic-law entry dicts.
        settings: Application settings with reasoning API credentials and
            model selection.
        user_context: Optional dict with user-supplied context fields such as
            ``location``, ``date_time``, ``description``, and ``notes``.

    Returns:
        A dict matching the :class:`~schemas.accident.ReasoningReport` shape.

    Raises:
        RuntimeError: If the reasoning module raises, or if the response fails
            schema validation.
    """
    if settings.reasoning_mock:
        return _MOCK_REPORT

    from src.reasoning.reasoning_accident import analyze_accident as run_reasoning

    from ..schemas.accident import ReasoningReport
    from .tracking_service import summarize_tracking

    try:
        raw = run_reasoning(
            description,
            summarize_tracking(tracking_data),
            laws,
            user_context=user_context,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.reasoning_model,
            max_tokens=getattr(settings, "reasoning_max_tokens", 4096),
            fact_max_tokens=getattr(settings, "reasoning_fact_max_tokens", 4096),
        )
        report = ReasoningReport.model_validate(raw)
        if not report.overall_assessment.strip():
            raise ValueError("Reasoning returned an empty assessment.")
        known_sections = {
            _canonical_section(law.get("section_id") or law.get("id") or "")
            for law in laws
        }
        known_sections.discard("")
        for violation in report.violations:
            if not violation.law_section or not _is_retrieved_section(
                violation.law_section, known_sections
            ):
                raise ValueError(f"Reasoning cited an unretrieved law: {violation.law_section!r}.")
        known_vehicles = {str(track["id"]) for track in tracking_data.get("trajectories", [])}
        if any(str(vehicle.id) not in known_vehicles for vehicle in report.vehicles):
            raise ValueError("Reasoning attributed responsibility to an unknown track ID.")
        return report.model_dump()
    except RuntimeError:
        raise
    except (ValueError, TypeError) as exc:
        raise RuntimeError(f"Invalid reasoning model response: {exc}") from exc
