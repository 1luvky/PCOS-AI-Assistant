"""
src/nodes/generate_narrative.py
Analysis Node 3 — Gemini Pro generates the evidence-grounded narrative.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict

from functools import lru_cache
from google import genai
from google.genai import types

from config.settings import GEMINI_API_KEY, GENERATOR_MODEL, SAFETY_DISCLAIMER
from src.state.analysis_state import AnalysisState

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_client():
    return genai.Client(api_key=GEMINI_API_KEY)

_SYSTEM = """\
You are a medical assistant helping explain lab results related to PCOS in a clear, safe, and empathetic way.

Use the provided clinical context and retrieved medical knowledge to generate an evidence-based explanation.

STRICT INSTRUCTIONS:
- Do NOT diagnose. Only explain indicators.
- Be concise (max 250–300 words).
- Avoid repetition.
- Use simple, patient-friendly language.

STRUCTURE YOUR RESPONSE EXACTLY AS:

1. **Summary (2–3 lines)**
   - Briefly state if results suggest PCOS-related indicators (low / moderate / high likelihood)

2. **Key Findings**
   - Bullet points of important abnormal values and what they indicate

3. **What It Means**
   - Explain how these findings relate to PCOS (mention hyperandrogenism, ovulatory dysfunction, etc. if relevant)

4. **Next Steps**
   - Suggest what the patient should do next (doctor consultation, ultrasound, further tests)

IMPORTANT:
- Base your reasoning ONLY on provided data and retrieved context
- If information is incomplete, mention uncertainty briefly
- Keep tone supportive and calm
"""


def generate_narrative_node(state: AnalysisState) -> Dict[str, Any]:
    """Call Gemini Pro with parsed values, flags, and CRAG context to produce the narrative."""
    ctx = state.get("crag_context") or "No clinical context retrieved — use general PCOS knowledge."

    user_prompt = ""
    if state.get("patient_context"):
        user_prompt += f"PATIENT CONTEXT:\n{state['patient_context']}\n\n"

    user_prompt += f"""\
LAB VALUES (extracted):
{json.dumps(state.get("parsed_values", {}), indent=2)}

PCOS INDICATOR FLAGS (rule-based):
{json.dumps(state.get("diagnostic_flags", {}), indent=2)}

RETRIEVED CLINICAL CONTEXT:
{ctx}
"""

    try:
        resp = _get_client().models.generate_content(
            model=GENERATOR_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(system_instruction=_SYSTEM),
        )
        narrative = resp.text.strip()
    except Exception as exc:
        logger.error("[generate] Gemini call failed: %s", exc)
        narrative = (
            "Narrative generation failed due to an API error. "
            "Please review the parsed values and flags directly."
        )

    return {"narrative": narrative, "disclaimer": SAFETY_DISCLAIMER}
