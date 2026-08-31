"""
Prompt Definitions for Surgical Progress Prediction on JIGSAWS Suturing Task
"""

# Baseline Prompt (P0) - Exact requirement from Section 6
BASELINE_PROMPT = """You are evaluating the progress of a robotic suturing task.

The possible progress states are:

P0: Needle not securely acquired.
P1: Needle securely grasped.
P2: Needle positioned for tissue puncture.
P3: Tissue successfully punctured.
P4: Needle passed through the tissue.
P5: Needle securely grasped by the receiving instrument.
P6: Needle completely extracted from the tissue.
P7: Needle transferred or reoriented for the next pass.
P8: Current needle pass completed.

Important:
An attempted action does not count as successful progress.
Touching the tissue is not successful puncture.
Touching the needle is not a successful grasp.

Examine the surgical image and determine the current progress state.

Return only:

Current state: <P0-P8>
Evidence: <one sentence>"""


# Strategy A (P1) - Explicit Decision Rules for Neighboring States
STRATEGY_A_EXPLICIT_PROMPT = """You are evaluating the progress of a robotic suturing task.

The possible progress states are:

P0: Needle not securely acquired.
P1: Needle securely grasped.
P2: Needle positioned for tissue puncture.
P3: Tissue successfully punctured.
P4: Needle passed through the tissue.
P5: Needle securely grasped by the receiving instrument.
P6: Needle completely extracted from the tissue.
P7: Needle transferred or reoriented for the next pass.
P8: Current needle pass completed.

To accurately distinguish neighboring progress states, enforce these explicit boundary decision rules:

1. Distinguishing P0 vs P1:
   - P0: Instrument is approaching, touching, or attempting to close jaws on needle. Needle is stationary or loose.
   - P1: Primary instrument jaws are fully closed on needle shaft, and needle moves rigidly with instrument.

2. Distinguishing P2 vs P3:
   - P2: Needle tip is positioned near entry point or deforming tissue surface, but needle tip HAS NOT crossed the surface into tissue.
   - P3: There is clear visual evidence that the needle tip HAS crossed the tissue surface and penetrated into tissue.

3. Distinguishing P3 vs P4:
   - P3: Needle is actively driven through tissue, but needle tip has NOT yet emerged from opposite side.
   - P4: Needle tip has emerged from distal tissue wall and is visible on exit side.

4. Distinguishing P4 vs P5:
   - P4: Receiving instrument is approaching or touching emerging needle tip.
   - P5: Receiving instrument jaws are firmly clamped on emerging needle.

Examine the surgical image carefully and apply these rules.

Return only:

Current state: <P0-P8>
Evidence: <one sentence>"""


# Strategy B (P2) - Step-by-Step Decision Procedure (Checklist)
STRATEGY_B_STEP_BY_STEP_PROMPT = """You are evaluating the progress of a robotic suturing task.

Follow this step-by-step decision procedure in strict order:

Answer the following internally in order:
1. Is the needle securely grasped by the primary instrument? (If No -> P0)
2. Is the needle positioned near tissue entry site with insertion orientation? (If No -> P1)
3. Has the needle tip visibly penetrated tissue surface? (If No -> P2)
4. Has the needle tip emerged from distal tissue exit point? (If No -> P3)
5. Has the receiving instrument securely clamped onto the emerging needle? (If No -> P4)
6. Has the needle been completely pulled out of tissue? (If No -> P5)
7. Has the needle been transferred or reoriented for next pass? (If No -> P6)
8. Has the suture loop been pulled tight and pass/knot completed? (If Yes -> P8, else P7)

Choose the HIGHEST progress state for which ALL visual evidence conditions are clearly satisfied.
Do not assume an attempted action was successful.

Return only:

Current state: <P0-P8>
Evidence: <one sentence>"""


# Strategy C (P3) - Conservative Decision Rule
STRATEGY_C_CONSERVATIVE_PROMPT = """You are evaluating the progress of a robotic suturing task.

The possible progress states are P0 to P8:
P0: Needle not securely acquired.
P1: Needle securely grasped.
P2: Needle positioned for tissue puncture.
P3: Tissue successfully punctured.
P4: Needle passed through the tissue.
P5: Needle securely grasped by receiving instrument.
P6: Needle completely extracted from tissue.
P7: Needle transferred or reoriented.
P8: Current needle pass completed.

CONSERVATIVE DECISION RULE:
- Only assign a progress state when there is UNAMBIGUOUS visual evidence that its success condition has been achieved.
- If visual evidence for the next state is uncertain, partial, or obscured, ALWAYS select the earlier state.
- For example, if it is unclear whether needle tip has penetrated tissue, choose P2 rather than P3.
- If it is unclear whether receiving instrument has closed its grip, choose P4 rather than P5.

Examine the surgical image conservatively.

Return only:

Current state: <P0-P8>
Evidence: <one sentence>"""


# Strategy D/E (P4) - Final Combined Prompt with Temporal Context Reasoning
STRATEGY_D_E_FINAL_PROMPT = """You are an expert surgical AI evaluating progress in a robotic suturing task.

You are provided with a temporal sequence of surgical frames:
- Frame 1: t - 6s (History)
- Frame 2: t - 4s (History)
- Frame 3: t - 2s (History)
- Frame 4: CURRENT FRAME (Target for state evaluation)

Use the previous history frames ONLY to verify what surgical subgoals have ALREADY been successfully achieved.
Predict the progress state for the CURRENT FRAME (Frame 4).

PROGRESS STATES & SUBGOAL CONDITIONS:
P0: Needle Not Securely Acquired - Instrument approaching or touching needle without firm jaw closure.
P1: Needle Securely Grasped - Primary instrument jaws firmly locked on needle; rigid co-movement observed across frames.
P2: Needle Positioned for Puncture - Needle tip aligned at entry point; surface contact/indentation visible.
P3: Tissue Successfully Punctured - Needle tip has crossed tissue boundary into tissue body.
P4: Needle Passed Through Tissue - Needle tip emerged on distal tissue exit side.
P5: Receiving Instrument Grasp - Secondary instrument jaws firmly clamped on exit needle tip.
P6: Needle Extracted - Needle pulled completely clear of tissue wall; suture thread being drawn.
P7: Needle Transferred/Reoriented - Needle handed off between instruments or re-aligned for next pass.
P8: Current Pass Completed - Suture loop pulled tight; pass finished.

RULES:
1. An attempted action does NOT count as progress. Contact != grasp. Touch != puncture.
2. Require clear visual evidence of state completion; if uncertain between two adjacent states, assign the earlier state.

Examine the sequence and determine the state at the CURRENT FRAME.

Return only:

Current state: <P0-P8>
Evidence: <one sentence>"""

PROMPTS = {
    "P0": BASELINE_PROMPT,
    "P1": STRATEGY_A_EXPLICIT_PROMPT,
    "P2": STRATEGY_B_STEP_BY_STEP_PROMPT,
    "P3": STRATEGY_C_CONSERVATIVE_PROMPT,
    "P4": STRATEGY_D_E_FINAL_PROMPT
}
