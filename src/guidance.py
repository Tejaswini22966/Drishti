"""Approved static medical screening text, urgent symptom warnings, and disclaimers."""

from __future__ import annotations

from dataclasses import dataclass

# Exact approved wording from SPEC.md Section 8 (do not alter medical claims)
CLASS_GUIDANCE: dict[str, tuple[str, str]] = {
    "normal": (
        "None of the four categories this prototype recognises was flagged. This does not rule "
        "out eye disease. Regular eye check-ups are still recommended.",
        "Routine",
    ),
    "cataract": (
        "A cataract is a clouding of the eye's natural lens, which can make vision blurry or dim. "
        "Common symptoms include cloudy or blurred vision, glare from lights and faded colours. "
        "An eye-care professional can assess it with an eye examination. (Note: cataract mainly "
        "affects the lens, so classifying it from retinal photographs has limits.)",
        "Soon",
    ),
    "glaucoma": (
        "Glaucoma is a group of conditions that damage the optic nerve, often linked with raised "
        "pressure inside the eye. It can progress without early symptoms, and side vision may be "
        "lost gradually, which is why regular eye examinations matter.",
        "Soon",
    ),
    "diabetic_retinopathy": (
        "Diabetic retinopathy is damage to the small blood vessels of the retina linked with "
        "long-term high blood sugar. Early stages may cause no symptoms. Later signs can include "
        "blurred vision, floaters or dark patches. People with diabetes are generally advised to "
        "have regular dilated eye examinations.",
        "Soon",
    ),
}

UNCERTAIN_OR_POOR_QUALITY_TEXT = "Please consult an eye-care professional."
UNCERTAIN_OR_POOR_QUALITY_LEVEL = "Soon"

UNCERTAIN_RESULT_HEADLINE = "Uncertain Result: Please Consult an Eye-Care Professional"

LOW_CONFIDENCE_OR_POOR_QUALITY_NOTICE = (
    "This image could not be reliably classified by the screening model. "
    "Please upload a suitable retinal fundus image or consult an eye-care professional."
)

URGENT_SYMPTOMS_BOX = (
    "If you have sudden vision loss, sudden severe eye pain, a sudden shower of floaters "
    "or flashes of light, or a curtain-like shadow over your vision, seek prompt evaluation "
    "from an eye-care professional or emergency care."
)

URGENT_SYMPTOM_CHECKBOX_LABELS = [
    "Sudden vision loss",
    "Sudden severe eye pain",
    "Sudden shower of floaters or flashes of light",
    "Curtain-like shadow over your vision",
]

REQUIRED_RESULT_DISCLAIMER = (
    "Drishti is an experimental AI screening-support prototype and is not clinically validated. "
    "It does not provide a diagnosis, medical advice, or treatment recommendations. "
    "A qualified ophthalmologist should evaluate any concerns. "
    "A normal or uncertain result does not rule out eye disease."
)

HOME_DISCLAIMER = (
    "Drishti is an experimental AI-based screening-support prototype. It is not a medical "
    "diagnostic system and does not replace professional eye examination. Predictions may be "
    "inaccurate. Consult a qualified eye-care professional for medical advice."
)

PERFORMANCE_RECALL_NOTE = (
    "Recall is an important metric for screening because false negatives may cause potentially "
    "concerning cases to be missed. However, precision, specificity, calibration, and clinical "
    "validation are also important."
)

ABOUT_AUDIT_CAUTION = (
    "The audit ratio is not directly comparable across versions because v2 masks the image "
    "corners by design. The model may still partly rely on source-specific colour or brightness "
    "cues (for example uneven lighting), and no external validation was performed."
)


@dataclass
class GuidanceOutcome:
    """Resolved care guidance level and approved text."""

    level: str
    text: str


def resolve_guidance(
    predicted_class: str | None,
    is_uncertain: bool,
    quality_passed: bool,
    has_urgent_symptoms: bool,
) -> GuidanceOutcome:
    """Resolve guidance level (Routine / Soon / Urgent) and approved static text."""
    if not quality_passed or is_uncertain or predicted_class not in CLASS_GUIDANCE:
        text = UNCERTAIN_OR_POOR_QUALITY_TEXT
        level = UNCERTAIN_OR_POOR_QUALITY_LEVEL
    else:
        text, level = CLASS_GUIDANCE[predicted_class]

    if has_urgent_symptoms:
        level = "Urgent"

    return GuidanceOutcome(level=level, text=text)
