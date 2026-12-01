"""Conversational session state machine, dynamic rubric tracker, and persistence."""

import copy
import csv
import io
import json
import os
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.csv_loader import CurriculumStore, PhaseGroup, QuestionItem
from backend.llm_client import QwenLLMClient, parse_llm_json
from backend.prompts import (
    build_client_roleplay_messages,
    build_hint_messages,
    build_mentor_eval_messages,
    build_motion_review_messages,
    build_opponent_anticipation_messages,
    build_stage2_colloquy_messages,
    build_strategic_evaluation_messages,
)
from backend.sample_cases import get_case_bundle
from backend.tradeoff_engine import compute_tradeoffs, get_default_tradeoff_inputs, map_priorities_to_tradeoff_weights
from backend.event_engine import trigger_simulated_event

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_sessions_dir() -> Path:
    if os.environ.get("VERCEL"):
        p = Path(tempfile.gettempdir()) / "motion_mindset_sessions"
        p.mkdir(parents=True, exist_ok=True)
        return p
    local_dir = BASE_DIR / "data" / "sessions"
    try:
        local_dir.mkdir(parents=True, exist_ok=True)
        return local_dir
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "motion_mindset_sessions"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clamp_int(val: Any, lo: int, hi: int, default: int = 0) -> int:
    try:
        iv = int(round(float(val)))
        return max(lo, min(hi, iv))
    except Exception:
        return default


STAGE2_COLLOQUY_QUESTIONS = {
    "q4_elements": {
        "id": "q4_elements",
        "number": "Q4",
        "title": "Contract Elements & Pleading Standards (Illinois Law)",
        "question": "What elements must Heartland establish for breach of contract under Illinois law? Which allegations in the complaint address each element?",
        "why_ask": "Tests accurate claim identification and application of contract elements to the complaint.",
        "supporting_source": "Ivey v. Transunion Rental Screening Solutions, Inc., 2022 IL 127903, ¶ 28; 735 ILCS 5/2-603",
        "legal_rule": "Under Illinois law, plaintiff must allege: (1) existence of a valid and enforceable contract, (2) substantial performance by plaintiff, (3) breach of duty by defendant, and (4) resultant injury/damages. In the complaint, ¶ 2 alleges contract; ¶ 3 alleges performance; ¶ 4-5 allege breach (refrigeration failure); ¶ 6, 10 allege damages ($68,400 direct inventory + $340,000 lost profits).",
        "key_concepts": ["contract", "valid", "perform", "breach", "damage", "injury", "ivey", "paragraph", "alleg", "element"],
        "next_key": "q5_facts",
    },
    "q5_facts": {
        "id": "q5_facts",
        "number": "Q5",
        "title": "Concrete Facts vs. Legal Conclusions (Twombly / Iqbal)",
        "question": "Which allegations describe concrete facts, and which are primarily legal conclusions? How does this distinction affect your Rule 12(b)(6) analysis?",
        "why_ask": "Tests understanding of pleading sufficiency and the distinction between factual content and conclusory statements.",
        "supporting_source": "Federal Rule 8(a)(2); Bell Atlantic Corp. v. Twombly, 550 U.S. 544; Ashcroft v. Iqbal, 556 U.S. 662",
        "legal_rule": "Concrete factual allegations (e.g., recorded ambient temperature above 49°F, three spoiled pallets, compressor alarms) are accepted as true on a Rule 12(b)(6) motion. Conclusory assertions (e.g., 'Lakeview acted in bad faith and in reckless disregard of industry standards') are legal labels stripped away under Twombly/Iqbal. Under Rule 8(a)(2), the court disregards bare legal conclusions when evaluating whether a plausible claim is stated.",
        "key_concepts": ["twombly", "iqbal", "conclus", "fact", "true", "label", "bad faith", "temperature", "49", "plausib", "presum"],
        "next_key": "q6_four_corners",
    },
    "q6_four_corners": {
        "id": "q6_four_corners",
        "number": "Q6",
        "title": "Four Corners vs. Outside Extrinsic Evidence (Rule 12(d))",
        "question": "Suppose Lakeview's internal refrigeration records contradict Heartland's allegations. Can you rely on those records to argue that the complaint should be dismissed under Rule 12(b)(6)? Why or why not?",
        "why_ask": "Tests whether students understand the pleading-stage standard and restrictions on considering outside evidence.",
        "supporting_source": "Federal Rules 12(b)(6) & 12(d); 7th Circuit Incorporation-by-Reference Doctrine",
        "legal_rule": "A Rule 12(b)(6) motion is strictly confined to the Four Corners of the complaint (and contracts incorporated by reference). Lakeview cannot introduce internal maintenance logs, warehouse technician tickets (#409), or sensor spreadsheets on a 12(b)(6) motion without converting the motion to a Rule 56 summary judgment under Rule 12(d), which triggers formal discovery and defeats our 75-day refinancing deadline.",
        "key_concepts": ["four corners", "12(d)", "convert", "summary judgment", "extrinsic", "outside", "rule 56", "discovery", "incorporated", "log", "ticket"],
        "next_key": "q7_amend",
    },
    "q7_amend": {
        "id": "q7_amend",
        "number": "Q7",
        "title": "7th Circuit Leave to Amend Practice (Runnion v. Girl Scouts)",
        "question": "If you successfully challenge part of the complaint, would that necessarily end the litigation? What possibility should you consider before estimating the benefit of filing the motion?",
        "why_ask": "Tests recognition of amendment and the distinction between a successful pleading challenge and final resolution.",
        "supporting_source": "Federal Rule 15(a)(2); Runnion v. Girl Scouts of Greater Chicago, 786 F.3d 510 (7th Cir. 2015)",
        "legal_rule": "In the Seventh Circuit, district courts routinely grant leave to amend upon granting a 12(b)(6) motion unless amendment is demonstrably futile (Runnion, 786 F.3d at 519). A partial or initial dismissal does NOT end the case—Heartland will simply file an amended complaint curing technical deficiencies (91% probability in this posture), blowing past Lakeview's 75-day refinancing deadline and increasing fees beyond the $25k budget cap.",
        "key_concepts": ["runnion", "amend", "leave to amend", "rule 15", "end the case", "futile", "prolong", "delay", "refinancing", "75", "replead"],
        "next_key": "q8_damages",
    },
    "q8_damages": {
        "id": "q8_damages",
        "number": "Q8",
        "title": "Consequential Damages & Lost Profits Uncertainty",
        "question": "Heartland alleges $68,400 in direct losses and $340,000 in additional damages. How would you assess the legal and evidentiary uncertainty surrounding the claimed lost profits?",
        "why_ask": "Tests whether the student evaluates causation and the reasonable-certainty standard without assuming that a large claim is automatically recoverable or automatically defective at the pleading stage.",
        "supporting_source": "Ivey v. Transunion, 2022 IL 127903, ¶¶ 28–29; Tri-G, Inc. v. Burke, Bosselman & Weaver; Master Agreement Sec. 11.2",
        "legal_rule": "Under Illinois law, lost profits and consequential damages are subject to substantial legal and evidentiary uncertainty; they require proof to a reasonable certainty and proximate causation (Tri-G). Crucially, Section 11.2 of the Master Agreement expressly waives all consequential and lost-profit damages and caps liability at 2x monthly storage charges ($36,000 max). Because the contract is referenced in the complaint, Lakeview can use Section 11.2 to attack the $340,000 claim as legally barred.",
        "key_concepts": ["consequential", "lost profit", "reasonable certainty", "tri-g", "11.2", "waiver", "cap", "36,000", "speculative", "direct", "limitation of liability"],
        "next_key": None,
    },
}


def _create_default_stage2_colloquy() -> Dict[str, Any]:
    initial_msg = (
        "Welcome to our Stage 2 Legal Analysis Colloquy. Before we finalize our quantitative litigation decision tree "
        "and advise Elena Rostova, we need to ground our strategy in governing Illinois contract law and Seventh Circuit federal pleading doctrine.\n\n"
        "Let's examine **Question 4 (Contract Elements & Pleading Standards)**:\n"
        "\"What elements must Heartland establish for breach of contract under Illinois law? Which allegations in the complaint address each element?\""
    )
    return {
        "current_question_key": "q4_elements",
        "messages": [
            {
                "role": "assistant",
                "speaker": "Supervising Partner",
                "content": initial_msg,
                "timestamp": _now_iso(),
                "question_key": "q4_elements",
            }
        ],
        "questions": {
            k: {
                "id": k,
                "number": q["number"],
                "title": q["title"],
                "question": q["question"],
                "why_ask": q["why_ask"],
                "supporting_source": q["supporting_source"],
                "status": "in_progress" if k == "q4_elements" else "pending",
                "student_answer": None,
                "rating": None,
                "score": None,
                "feedback": None,
                "model_rule": None,
                "answered_at": None,
            }
            for k, q in STAGE2_COLLOQUY_QUESTIONS.items()
        },
    }


STAGE1_GUIDED_QUESTIONS = [
    {
        "id": "guided_authority",
        "title": "Decision Authority & Sign-Off",
        "question": "Who within Lakeview has authority to approve litigation filings or a settlement, and what internal approvals are required?",
        "quality": "strong",
        "category": "Organizational Authority",
        "what_it_uncovers": "Organizational client authority under Rule 1.13; establishes that Marcus Vance cannot authorize filings or spend over $15,000, and CFO David Park plus board approval is mandatory for any settlement or budget above $25,000.",
        "partner_explanation": "Essential and timely inquiry. Identifying who has authority under Model Rule 1.13 before filing dispositive motions prevents unauthorized legal commitments and aligns litigation spending with corporate governance.",
        "fact_ids": ["fact_authority_thresholds"],
        "recommended_followup": "guided_refinancing",
    },
    {
        "id": "guided_refinancing",
        "title": "Commercial Financing Deadline",
        "question": "Are there business deadlines, financing renewals, or external pressures affecting the timing of this dispute?",
        "quality": "strong",
        "category": "Commercial Constraints",
        "what_it_uncovers": "The critical ~75-day commercial loan refinancing review with Midwest Business Bank. An unresolved lawsuit demanding >$250k risks freezing Lakeview's $2.8M credit line.",
        "partner_explanation": "High-value inquiry. Connecting litigation strategy to commercial financing constraints is the hallmark of sophisticated counsel. A prolonged motion battle that crosses the 75-day line threatens the company's financial solvency.",
        "fact_ids": ["fact_refinancing_deadline"],
        "recommended_followup": "guided_limitation",
    },
    {
        "id": "guided_records",
        "title": "Refrigeration Logs & Dock Records",
        "question": "What temperature logs and maintenance records exist for Bay C during the shipment period?",
        "quality": "partially_useful",
        "category": "Evidentiary Investigation",
        "what_it_uncovers": "Refrigeration records show unit was at 34-38°F, but ticket #409 noted a temporary sensor failure on Oct 12; dock logs show cheese was hot-loaded at 45°F.",
        "partner_explanation": "Useful for fact investigation, but legally incomplete at the pleading stage: Rule 12(b)(6) is strictly confined to the Four Corners of the complaint. Lakeview cannot introduce internal maintenance logs or ticket #409 without converting the motion to Rule 56 summary judgment under Rule 12(d).",
        "fact_ids": ["fact_dock_records"],
        "recommended_followup": "guided_limitation",
    },
    {
        "id": "guided_limitation",
        "title": "Contractual Limitation of Liability",
        "question": "Does the Master Agreement contain any terms limiting damages or liability for warehouse storage?",
        "quality": "strong",
        "category": "Contractual Defenses",
        "what_it_uncovers": "Master Agreement Section 11.2 explicitly bars consequential and lost-profit damages ($340,000) and caps cumulative warehouse liability at $36,000 (2x monthly storage charges).",
        "partner_explanation": "Critical legal defense. Because the contract is referenced in Heartland's complaint, Section 11.2 can be asserted to attack the $340k lost profits claim directly, capping financial exposure and providing immense settlement leverage.",
        "fact_ids": ["fact_section_11_2"],
        "recommended_followup": "guided_settlement",
    },
    {
        "id": "guided_premature_12b6",
        "title": "Immediate Dispositive Motion",
        "question": "Should we immediately file a Rule 12(b)(6) motion to dismiss the entire complaint as Marcus requested?",
        "quality": "premature",
        "category": "Procedural Tactics",
        "what_it_uncovers": "Premature recommendation without establishing objectives or facts. Marcus wants immediate action, but Elena is concerned about cost and procedural delays.",
        "partner_explanation": "Premature and legally risky. Recommending a dispositive motion before establishing client objectives, authority, and governing contract terms violates Model Rules 1.2 and 1.4. In the Seventh Circuit (Runnion v. Girl Scouts), courts routinely grant leave to amend, consuming 45-60 days and $15k-$20k with zero liability reduction.",
        "fact_ids": [],
        "recommended_followup": "guided_authority",
    },
    {
        "id": "guided_settlement",
        "title": "Settlement Parameters & Commercial Value",
        "question": "What settlement terms or commercial solutions would Lakeview find acceptable to resolve this before the bank review?",
        "quality": "strong",
        "category": "Settlement Strategy",
        "what_it_uncovers": "Elena is open to offering $30k–$40k cash + $20k storage fee credits conditioned on mutual release and confidentiality. Heartland represents $190,000/yr in recurring revenue.",
        "partner_explanation": "Superb commercial counseling. Structuring settlement using warehouse fee credits preserves cash, solves the problem within 30-40 days, protects the Heartland relationship ($190k/yr), and satisfies bank underwriters.",
        "fact_ids": ["fact_settlement_appetite", "fact_heartland_relationship"],
        "recommended_followup": None,
    },
]

STAGE_FRAMING_OBJECTIVES = {
    1: {
        "stage": 1,
        "title": "Preparation & Client Interview",
        "question": "What decision am I preparing to make?",
        "decision_statement": "I am preparing to determine Lakeview's true commercial priorities and identify the decision-makers who must authorize our litigation or settlement strategy before the 75-day bank refinancing deadline.",
        "key_focus": "Model Rules 1.13 (Entity as Client), 1.2 (Scope & Authority), and 1.4 (Communication).",
    },
    2: {
        "stage": 2,
        "title": "Quantitative Tradeoffs & Legal Standards",
        "question": "What decision am I preparing to make?",
        "decision_statement": "I am preparing to model the expected financial cost, timeline, and client utility across all three strategic paths (Structured Settlement, Rule 12(b)(6) Motion, or Pre-Answer Investigation) grounded in Illinois contract law and federal pleading standards.",
        "key_focus": "Federal Rules 8(a)(2), 12(b)(6), 12(d), and 7th Circuit leave-to-amend doctrine under Runnion v. Girl Scouts.",
    },
    3: {
        "stage": 3,
        "title": "Opponent Anticipation & Strategic Responses",
        "question": "What decision am I preparing to make?",
        "decision_statement": "I am preparing to anticipate how Heartland and its litigation counsel will respond under Rule 15(a) leave-to-amend, whether they will accept confidentiality, and how their litigation stance affects our 75-day refinancing timetable.",
        "key_focus": "Adversary incentives, insurance leverage, and commercial relationship value ($190k/yr).",
    },
    4: {
        "stage": 4,
        "title": "Choose & Explain Your Recommended Action",
        "question": "What decision am I preparing to make?",
        "decision_statement": "I am preparing to commit to and defend a recommended course of action to Lakeview's CEO Elena Rostova and CFO David Park, justifying the choice under professional conduct rules, cost constraints, and bank timing.",
        "key_focus": "Synthesis of client priorities, legal viability, and risk-adjusted expected value.",
    },
    5: {
        "stage": 5,
        "title": "Simulated Court & Opponent Event",
        "question": "What decision am I preparing to make?",
        "decision_statement": "I am preparing to respond to real-world procedural friction (a judicial ruling or settlement counter-proposal) and decide whether to maintain our course or execute a strategic pivot.",
        "key_focus": "Evaluating procedural consequences: 37-day settlement clearance vs. Runnion leave-to-amend delay breaching the 75-day loan deadline.",
    },
    6: {
        "stage": 6,
        "title": "Reflect, Revise & Faculty Rubric Assessment",
        "question": "What decision am I preparing to make?",
        "decision_statement": "I am preparing to critically reflect on my litigation choices, revise my strategic reasoning based on empirical feedback, and evaluate my performance across the 5 faculty rubric competencies.",
        "key_focus": "100-Point Faculty Rubric evaluation and downloadable strategic judgment scorecard report.",
    },
}

STAGE_COMPLETION_SYNTHESIS = {
    1: {
        "stage": 1,
        "title": "Stage 1 Synthesis & Strategic Next-Step",
        "what_learned": "Elicited executive authority (Elena Rostova / CFO David Park approval >$25k), the critical 75-day loan renewal window with Midwest Business Bank, the $36,000 liability cap in Master Agreement Sec. 11.2, and internal sensor ticket #409.",
        "what_unknown": "The exact quantitative probability that a Rule 12(b)(6) motion would result in permanent dismissal versus leave to amend, and whether Heartland is open to a confidential structured settlement.",
        "how_affects_recommendation": "The 75-day commercial deadline and $36,000 contract liability cap strongly favor an expedited settlement or pre-answer investigation over an expensive 12(b)(6) motion that triggers leave to amend.",
    },
    2: {
        "stage": 2,
        "title": "Stage 2 Synthesis & Strategic Next-Step",
        "what_learned": "Permanent 12(b)(6) dismissal is statistically improbable (9%) under 7th Circuit leave-to-amend rules; negotiated settlement yields the highest client utility ($49k expected value) and clears the 75-day bank deadline.",
        "what_unknown": "Whether Heartland's litigation counsel will demand public depositions or agree to a private business resolution.",
        "how_affects_recommendation": "Quantitative EV modeling demonstrates that filing an immediate 12(b)(6) motion produces a negative net expected value ($199k total exposure) while structured negotiation preserves capital and protects credit.",
    },
    3: {
        "stage": 3,
        "title": "Stage 3 Synthesis & Strategic Next-Step",
        "what_learned": "Heartland's primary vulnerability is inventory debt and insurance recovery; they lack appetite for a multi-year federal lawsuit if Lakeview offers an immediate structured resolution.",
        "what_unknown": "Heartland's opening counter-offer and willingness to keep the settlement amount confidential.",
        "how_affects_recommendation": "Confirming Heartland's commercial vulnerability reinforces that presenting an early settlement package with storage fee credits maximizes leverage and meets client needs.",
    },
    4: {
        "stage": 4,
        "title": "Stage 4 Synthesis & Strategic Next-Step",
        "what_learned": "Formulated a comprehensive strategic defense addressing client priorities, Rule 1.2 allocation of authority, and 7th Circuit procedural hurdles.",
        "what_unknown": "How the court and opposing counsel will respond when our strategy meets simulated procedural reality.",
        "how_affects_recommendation": "Our recommendation is committed, with contingency plans ready for either settlement talks or judicial orders.",
    },
    5: {
        "stage": 5,
        "title": "Stage 5 Synthesis & Strategic Next-Step",
        "what_learned": "Observed how procedural delay directly impacts client business: settlement resolved the matter in 37 days with zero bank penalty, whereas litigating triggered leave to amend and breached the 75-day loan deadline.",
        "what_unknown": "The final comprehensive faculty evaluation of our holistic strategic judgment.",
        "how_affects_recommendation": "Direct empirical evidence confirms that procedural speed and business constraints must govern dispositive motion strategy.",
    },
    6: {
        "stage": 6,
        "title": "Stage 6 Synthesis & Strategic Next-Step",
        "what_learned": "Achieved comprehensive mastery across all 5 strategic judgment dimensions: Client Interviewing, Legal Reasoning, Risk & Uncertainty, Strategic Judgment, and Reflection & Revision.",
        "what_unknown": "All case facts and procedural outcomes have been fully resolved.",
        "how_affects_recommendation": "The complete evaluation report and CSV scorecard document a fully justified, client-centered litigation decision.",
    },
}


def evaluate_interview_10pt_rubric(
    session: Dict[str, Any],
    current_message: str,
    student_history: Optional[List[str]] = None,
) -> Dict[str, Any]:
    history = student_history or []
    cur_text = (current_message or "").strip().lower()
    all_queries = [h.lower() for h in history] + ([cur_text] if cur_text else [])
    combined_text = " ".join(all_queries)

    # Check for key factual triggers in history + current
    has_authority = any(w in combined_text for w in ["authority", "cfo", "david park", "sign off", "who can approve", "who is the client", "board", "marcus authority"])
    has_deadline = any(w in combined_text for w in ["deadline", "bank", "refinanc", "75 day", "credit line", "loan", "timing", "urgent"])
    has_records = any(w in combined_text for w in ["record", "log", "temperature", "ticket", "409", "sensor", "dock", "receiving", "spoil"])
    has_contract = any(w in combined_text for w in ["contract", "section 11", "11.2", "limitation", "waiver", "consequential", "lost profit", "36,000", "agreement", "cap"])
    has_settlement_terms = any(w in combined_text for w in ["settle", "settlement", "compromise", "negotiat", "storage credit", "fee credit", "storage fee credit"])
    has_relationship = any(w in combined_text for w in ["relationship", "customer", "heartland", "recurring", "revenue"])
    has_settlement = has_settlement_terms or has_relationship
    has_premature_motion = any(w in cur_text for w in ["immediately file", "immediate motion", "file a motion to dismiss right now", "file 12(b)(6) now"])

    # Baseline when no message has been sent
    if not cur_text and not history:
        strong_init = "Session initialized. Ready to interview Elena Rostova."
        missing_init = "Authority thresholds (CFO David Park), 75-day bank refinancing, Master Agreement Sec. 11.2, and refrigeration records have not yet been elicited."
        next_init = "Ask who holds authority to approve litigation decisions or inquire about commercial deadlines."
        return {
            "total_score": 0,
            "max_score": 10,
            "category_scores": {
                "identifies_key_info": 0,
                "connects_to_goal": 0,
                "prioritizes_followup": 0,
                "recognizes_uncertainty": 0,
            },
            "max_categories": {
                "identifies_key_info": 3,
                "connects_to_goal": 3,
                "prioritizes_followup": 2,
                "recognizes_uncertainty": 2,
            },
            "strong": strong_init,
            "missing": missing_init,
            "next_step": next_init,
            "partner_critique": "Welcome to the client interview. Your objective is to gather the facts needed to recommend Lakeview's next litigation step before the 75-day bank refinancing deadline.",
            "feedback_summary": f"Score: 0/10. Strong: {strong_init} Missing: {missing_init} Next: {next_init}",
        }

    # Category 1: Identifies Key Information (0-3 pts)
    key_info_count = sum([has_authority, has_deadline, (has_records or has_contract)])
    if key_info_count >= 3:
        cat_key_info = 3
    elif key_info_count == 2:
        cat_key_info = 2
    elif key_info_count == 1:
        cat_key_info = 1
    else:
        cat_key_info = 0

    # Category 2: Connects Question to Legal/Business Goal (0-3 pts)
    if (has_deadline and (has_contract or has_authority)) or (has_contract and has_settlement):
        cat_goal = 3
    elif has_deadline or has_contract or has_authority:
        cat_goal = 2
    elif has_records or has_settlement:
        cat_goal = 2
    elif has_premature_motion:
        cat_goal = 1
    else:
        cat_goal = 1

    # Category 3: Prioritizes and Follows Up (0-2 pts)
    if len(all_queries) >= 3 and key_info_count >= 2:
        cat_followup = 2
    elif len(all_queries) >= 1 and (has_authority or has_deadline or has_contract or has_records):
        cat_followup = 1 if len(all_queries) == 1 else 2
    else:
        cat_followup = 1

    # Category 4: Recognizes Uncertainty / Client Role (0-2 pts)
    if has_premature_motion:
        cat_uncertainty = 0
    elif has_authority and (has_contract or has_deadline):
        cat_uncertainty = 2
    elif has_authority or not has_premature_motion:
        cat_uncertainty = 1 if len(all_queries) <= 1 else 2
    else:
        cat_uncertainty = 1

    total_score = min(10, cat_key_info + cat_goal + cat_followup + cat_uncertainty)

    # Build qualitative feedback
    strong_items = []
    if has_authority:
        strong_items.append("decision authority and CFO David Park's $25k approval threshold")
    if has_deadline:
        strong_items.append("the critical 75-day refinancing deadline with Midwest Business Bank")
    if has_contract:
        strong_items.append("Section 11.2 limitation of liability capping exposure at $36,000")
    if has_records:
        strong_items.append("internal temperature records and maintenance ticket #409")
    if has_settlement_terms:
        strong_items.append("commercial settlement parameters (cash + storage fee credits)")
    elif has_relationship:
        strong_items.append("the $190k/yr Heartland commercial relationship")

    if strong_items:
        strong_str = f"You identified {', and '.join(strong_items)}."
    else:
        strong_str = "You initiated open-ended communication with corporate client representative Elena Rostova."

    missing_items = []
    if not has_authority:
        missing_items.append("decision authority / CFO David Park sign-off")
    if not has_deadline:
        missing_items.append("the 75-day commercial loan refinancing review")
    if not has_contract:
        missing_items.append("Master Agreement Sec. 11.2 damages waiver")
    if not has_records:
        missing_items.append("internal refrigeration records and ticket #409")

    if missing_items:
        missing_str = f"You have not yet asked about {', or '.join(missing_items)}."
    else:
        missing_str = "All primary strategic constraints and factual defenses have been elicited."

    # Next step recommendation
    if not has_authority:
        next_str = "Ask who has authority to approve litigation decisions or settlement expenditures."
    elif not has_deadline:
        next_str = "Ask whether any commercial loan renewals or business deadlines create timing pressure."
    elif not has_contract:
        next_str = "Inquire whether the Master Agreement contains limitations of liability or damages waivers."
    elif not has_records:
        next_str = "Ask what internal temperature logs and maintenance records exist before evaluating liability."
    else:
        next_str = "Synthesize client priorities and advance to Stage 2 to model quantitative tradeoffs."

    # Partner critique of current question
    if any(w in cur_text for w in ["authority", "cfo", "david park", "who can approve", "who is the client", "board"]):
        critique = "Essential and timely inquiry. Identifying organizational decision-makers under Model Rule 1.13 ensures we take direction from CEO Elena Rostova and CFO David Park rather than unauthorized operational staff."
    elif any(w in cur_text for w in ["deadline", "bank", "refinanc", "75 day", "credit line", "loan", "timing"]):
        critique = "High-value commercial inquiry. Eliciting the 75-day refinancing window reveals that prolonged dispositive motion practice risks freezing Lakeview's credit line, establishing that speed is of the essence."
    elif any(w in cur_text for w in ["section 11", "11.2", "limitation", "waiver", "consequential", "lost profit", "36,000"]):
        critique = "Decisive legal defense. Section 11.2 caps liability at $36,000 and waives consequential damages, effectively eliminating Heartland's $340,000 lost-profits claim as a matter of law."
    elif any(w in cur_text for w in ["record", "log", "temperature", "ticket", "409", "sensor", "dock"]):
        critique = "Useful for factual investigation, but procedurally incomplete: Rule 12(b)(6) is confined to the Four Corners of the complaint. Lakeview cannot introduce internal maintenance logs without converting under Rule 12(d)."
    elif has_premature_motion:
        critique = "Premature and procedurally risky. Filing an immediate 12(b)(6) motion before establishing client objectives or authority risks 7th Circuit leave to amend under Runnion, burning 45-60 days with zero liability reduction."
    elif any(w in cur_text for w in ["settle", "compromise", "offer", "negotiat", "credit"]):
        critique = "Superb commercial counseling. Structuring settlement with storage credits and cash preserves liquidity, resolves the dispute before the 75-day bank review, and protects a $190k/yr customer relationship."
    else:
        critique = "Good open-ended probe. Continue exploring organizational authority, bank refinancing deadlines, or contractual limitations of liability."

    feedback_summary = f"Score: {total_score}/10. Strong: {strong_str} Missing: {missing_str} Next: {next_str}"

    return {
        "total_score": total_score,
        "max_score": 10,
        "category_scores": {
            "identifies_key_info": cat_key_info,
            "connects_to_goal": cat_goal,
            "prioritizes_followup": cat_followup,
            "recognizes_uncertainty": cat_uncertainty,
        },
        "max_categories": {
            "identifies_key_info": 3,
            "connects_to_goal": 3,
            "prioritizes_followup": 2,
            "recognizes_uncertainty": 2,
        },
        "strong": strong_str,
        "missing": missing_str,
        "next_step": next_str,
        "partner_critique": critique,
        "feedback_summary": feedback_summary,
    }


def compute_interview_case_impact(session: Dict[str, Any], current_student_text: str = "") -> Dict[str, Any]:
    discovered = session.get("discovered_facts", [])
    discovered_ids = {f.get("id") for f in discovered}
    messages = session.get("messages", [])
    student_msgs = [m.get("content", "").lower() for m in messages if m.get("role") == "user"]
    if current_student_text:
        student_msgs.append(current_student_text.lower())
    all_student_text = " ".join(student_msgs)

    base_days = 2
    base_fees = 0
    delays = []

    # 1. Authority & CFO David Park
    has_authority = (
        "fact_authority_thresholds" in discovered_ids
        or "known_elena_authority" in discovered_ids
        or any(w in all_student_text for w in ["authority", "cfo", "david park", "sign off", "who can approve", "who is the client"])
    )
    if not has_authority:
        delays.append({
            "issue": "Decision Authority Unconfirmed",
            "reason": "Proceeding without verifying CFO David Park's $25,000 approval threshold and board governance requires emergency partner clarification calls.",
            "time_days": 2,
            "cost_dollars": 1200,
            "severity": "medium",
            "remedy": "Ask who holds authority to approve litigation filings and budget commitments above $25,000.",
        })

    # 2. 75-Day Bank Refinancing Window
    has_refinancing = (
        "fact_refinancing_deadline" in discovered_ids
        or any(w in all_student_text for w in ["refinanc", "75 day", "bank", "credit line", "loan", "deadline"])
    )
    if not has_refinancing:
        delays.append({
            "issue": "75-Day Refinancing Deadline Overlooked",
            "reason": "Missing Lakeview's 75-day commercial loan renewal with Midwest Business Bank risks scheduling dispositive briefing past the underwriting review, endangering Lakeview's $2.8M credit line.",
            "time_days": 10,
            "cost_dollars": 4500,
            "severity": "critical",
            "remedy": "Elicit business deadlines and financing constraints from CEO Elena Rostova.",
        })

    # 3. Refrigeration Records & Ticket #409
    has_records = (
        "fact_dock_records" in discovered_ids
        or any(w in all_student_text for w in ["ticket", "409", "temperature", "dock log", "sensor", "refrigeration record"])
    )
    if not has_records:
        delays.append({
            "issue": "Internal Maintenance Records & Ticket #409 Unexamined",
            "reason": "Failing to ask about Bay C maintenance logs and dock receiving records necessitates expedited third-party forensic IT investigation and warehouse inspection.",
            "time_days": 5,
            "cost_dollars": 3500,
            "severity": "high",
            "remedy": "Ask what temperature logs, dock receiving logs, and maintenance records exist.",
        })

    # 4. Master Agreement Sec. 11.2 (Limitation of Liability & Lost Profits Waiver)
    has_contract = (
        "fact_section_11_2" in discovered_ids
        or any(w in all_student_text for w in ["section 11", "11.2", "limitation", "waiver", "consequential", "lost profit", "36,000", "master agreement"])
    )
    if not has_contract:
        delays.append({
            "issue": "Master Agreement Section 11.2 Liability Cap Unidentified",
            "reason": "Overlooking the contract's $36,000 liability cap and waiver of lost profits leaves Lakeview negotiating against Heartland's inflated $340,000 lost-profits claim.",
            "time_days": 3,
            "cost_dollars": 2000,
            "severity": "high",
            "remedy": "Examine the Master Agreement terms for liability caps and damage waivers.",
        })

    # 5. Premature Motion to Dismiss Risk
    asked_premature = any("immediately file" in t or "immediate motion" in t or "file a motion to dismiss right now" in t for t in student_msgs)
    if asked_premature and (not has_contract or not has_records or not has_refinancing):
        delays.append({
            "issue": "Premature Dispositive Motion Practice",
            "reason": "Recommending an immediate Rule 12(b)(6) motion before factual and contract investigation triggers Seventh Circuit Runnion leave-to-amend, consuming 45-60 days with zero liability reduction.",
            "time_days": 15,
            "cost_dollars": 15000,
            "severity": "critical",
            "remedy": "Ground dispositive motions in verified contract documents or prioritize pre-answer negotiation.",
        })

    total_days = base_days + sum(d["time_days"] for d in delays)
    total_fees = base_fees + sum(d["cost_dollars"] for d in delays)
    days_remaining = max(0, 75 - total_days)

    if days_remaining <= 35:
        refinancing_status = "CRITICAL RISK — 75-Day Bank Refinancing Review Endangered"
        status_color = "danger"
    elif days_remaining <= 55:
        refinancing_status = "CAUTION — Compressed Timetable Before Bank Underwriting"
        status_color = "warning"
    else:
        refinancing_status = "ON TRACK — Refinancing Timetable Protected (<75 Days)"
        status_color = "success"

    return {
        "elapsed_days": total_days,
        "days_remaining_refinancing": days_remaining,
        "refinancing_deadline_days": 75,
        "estimated_additional_fees": total_fees,
        "unresolved_count": len(delays),
        "unresolved_issues": delays,
        "refinancing_status": refinancing_status,
        "status_color": status_color,
        "is_all_cleared": len(delays) == 0,
        "cost_disclaimer": "Illustrative pedagogical estimate for simulation; demonstrates time and resource consequences of unelicited client facts.",
    }


class SessionManager:
    def __init__(self, curriculum: CurriculumStore, llm_client: QwenLLMClient) -> None:
        self.curriculum = curriculum
        self.llm = llm_client
        self.sessions_dir = _resolve_sessions_dir()

    def _session_path(self, session_id: str) -> Path:
        safe_id = "".join(c for c in session_id if c.isalnum() or c in ("-", "_"))
        return self.sessions_dir / f"{safe_id}.json"

    def save_session(self, session: Dict[str, Any]) -> None:
        session["updated_at"] = _now_iso()
        try:
            path = self._session_path(session["session_id"])
            tmp_path = path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(str(tmp_path), str(path))
        except OSError:
            pass

    def load_session(
        self,
        session_id: str,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.curriculum.reload_if_needed()
        if isinstance(snapshot, dict) and snapshot.get("session_id"):
            session = copy.deepcopy(snapshot)
            session["session_id"] = session_id
            self._sync_with_curriculum(session)
            return session
        path = self._session_path(session_id)
        if not path.exists():
            raise KeyError(f"Session {session_id!r} not found.")
        session = json.loads(path.read_text(encoding="utf-8"))
        self._sync_with_curriculum(session)
        return session

    def _sync_with_curriculum(self, session: Dict[str, Any]) -> None:
        """Ensure session progress structures match any newly edited/replaced CSV rows."""
        q_prog = session.setdefault("question_progress", {})
        for q in self.curriculum.questions:
            if q.id not in q_prog:
                q_prog[q.id] = {
                    "question_id": q.id,
                    "attempts": [],
                    "initial_score": None,
                    "revised_score": None,
                    "current_score": None,
                    "passed": False,
                    "skipped": False,
                    "skill_id": None,
                    "last_note": "",
                }

        s_scores = session.setdefault("skill_scores", {})
        for s in self.curriculum.skills:
            if s.id not in s_scores:
                s_scores[s.id] = {
                    "skill_id": s.id,
                    "skill": s.skill,
                    "initial_scores": [],
                    "latest_scores": [],
                    "initial_score": None,
                    "revised_score": None,
                    "last_comment": "",
                }
            else:
                s_scores[s.id]["skill"] = s.skill

        phases = self.curriculum.phases
        if not phases:
            session["completed"] = True
            session["current_question_id"] = None
            return

        session.setdefault("sim_stage", 1)
        session.setdefault("ranked_priorities", [])
        if "tradeoff_inputs" not in session or not session["tradeoff_inputs"]:
            session["tradeoff_inputs"] = get_default_tradeoff_inputs()
            session["tradeoff_results"] = compute_tradeoffs(session["tradeoff_inputs"])
        session.setdefault("opponent_anticipation", {})
        session.setdefault("initial_strategy", {})
        session.setdefault("simulated_event", {})
        session.setdefault("revision", {})
        session.setdefault("rubric_evaluation", {})
        if "stage2_colloquy" not in session or not session["stage2_colloquy"]:
            session["stage2_colloquy"] = _create_default_stage2_colloquy()

        if session.get("completed"):
            return

        p_idx = session.get("current_phase_idx", 0)
        if p_idx >= len(phases):
            session["completed"] = True
            session["current_question_id"] = None
            return

        cur_phase = phases[p_idx]
        if cur_phase.mode == "mentor_qa":
            cur_qid = session.get("current_question_id")
            phase_qids = [q.id for q in cur_phase.questions]
            if cur_qid not in phase_qids:
                next_q = self._first_pending_in_phase(cur_phase, q_prog)
                session["current_question_id"] = next_q.id if next_q else None

    def _first_pending_in_phase(
        self, phase: PhaseGroup, q_prog: Dict[str, Dict[str, Any]]
    ) -> Optional[QuestionItem]:
        for q in phase.questions:
            st = q_prog.get(q.id, {})
            if not st.get("passed") and not st.get("skipped"):
                return q
        return None

    def _record_skill_observation(
        self,
        session: Dict[str, Any],
        skill_id: Optional[str],
        score: int,
        is_revision: bool,
        comment: str = "",
        previous_score_to_replace: Optional[int] = None,
    ) -> Optional[str]:
        if not self.curriculum.skills:
            return None
        if not skill_id or skill_id not in self.curriculum.skills_by_id:
            skill_id = self.curriculum.skills[0].id

        entry = session["skill_scores"][skill_id]
        if not is_revision:
            entry["initial_scores"].append(score)
            entry["latest_scores"].append(score)
        else:
            if previous_score_to_replace is not None and previous_score_to_replace in entry["latest_scores"]:
                idx = entry["latest_scores"].index(previous_score_to_replace)
                entry["latest_scores"][idx] = score
            else:
                entry["latest_scores"].append(score)

        if entry["initial_scores"]:
            entry["initial_score"] = round(
                sum(entry["initial_scores"]) / len(entry["initial_scores"]), 1
            )
        if entry["latest_scores"]:
            avg_latest = round(sum(entry["latest_scores"]) / len(entry["latest_scores"]), 1)
            if is_revision or entry["revised_score"] is not None:
                entry["revised_score"] = avg_latest

        if comment:
            entry["last_comment"] = comment
        return skill_id

    def _append_msg(
        self,
        session: Dict[str, Any],
        role: str,
        speaker: str,
        content: str,
        phase_id: str,
        question_id: Optional[str] = None,
        evaluation: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        msg = {
            "id": f"m_{len(session['messages']) + 1}_{int(time.time() * 1000) % 100000}",
            "role": role,
            "speaker": speaker,
            "phase_id": phase_id,
            "question_id": question_id,
            "content": content,
            "evaluation": evaluation,
            "created_at": _now_iso(),
        }
        session["messages"].append(msg)
        return msg

    def create_session(
        self,
        case_id: Optional[str] = None,
        custom_case_text: str = "",
        custom_client_notes: str = "",
    ) -> Dict[str, Any]:
        self.curriculum.reload_if_needed()
        session_id = uuid.uuid4().hex[:12]
        resolved_case = case_id if (case_id and case_id != "none") else "ndil_lakeview_cold_chain"
        trade_defaults = get_default_tradeoff_inputs()
        session: Dict[str, Any] = {
            "session_id": session_id,
            "created_at": _now_iso(),
            "updated_at": _now_iso(),
            "case_id": resolved_case,
            "custom_case_text": custom_case_text.strip(),
            "custom_client_notes": custom_client_notes.strip(),
            "current_phase_idx": 0,
            "current_question_id": None,
            "completed": False,
            "messages": [],
            "question_progress": {},
            "skill_scores": {},
            "sim_stage": 1,
            "ranked_priorities": [],
            "discovered_facts": [
                {
                    "id": "known_marcus_preference",
                    "category": "Known Authority",
                    "source": "Supervising Partner Intake Note",
                    "text": "Marcus Vance (Warehouse Ops) wants to file an immediate motion to dismiss, but lacks authority for dispositive litigation filings or budgets over $15,000.",
                },
                {
                    "id": "known_elena_authority",
                    "category": "Known Authority",
                    "source": "Supervising Partner Intake Note",
                    "text": "CEO Elena Rostova holds executive strategic authority; joint CFO David Park sign-off required for legal commitments exceeding $25,000.",
                },
            ],
            "prep_answers": {},
            "tradeoff_inputs": trade_defaults,
            "tradeoff_results": compute_tradeoffs(trade_defaults),
            "opponent_anticipation": {},
            "initial_strategy": {},
            "simulated_event": {},
            "revision": {},
            "rubric_evaluation": {},
        }
        self._sync_with_curriculum(session)

        phases = self.curriculum.phases
        if phases:
            # If the session is for the Strategic Simulation (ndil_lakeview_cold_chain),
            # Stage 1 is the Client Interview. Start directly in client roleplay with Elena Rostova!
            # The client acknowledges the dispute without prematurely revealing hidden constraints (75-day loan, Sec. 11.2)
            client_phase_idx = next(
                (i for i, p in enumerate(phases) if p.mode == "client_roleplay" or p.id == "during_meeting"),
                None
            )
            if client_phase_idx is not None and resolved_case == "ndil_lakeview_cold_chain":
                session["current_phase_idx"] = client_phase_idx
                client_phase = phases[client_phase_idx]
                self._append_msg(
                    session,
                    role="client",
                    speaker="Elena Rostova, CEO (with Marcus Vance)",
                    content=(
                        "Hello counsel. Thank you for making time to meet with us on such short notice. "
                        "Marcus and I received Heartland's federal complaint claiming over $408,000 for cheese spoilage in Bay C. "
                        "Marcus wants to file an immediate motion to dismiss right away, but as CEO, I want to make sure we evaluate all our options "
                        "and make the right strategic move for Lakeview before making any commitments.\n\n"
                        "What questions do you have for us about our business, the lawsuit, or what happened?"
                    ),
                    phase_id=client_phase.id,
                )
            else:
                first_phase = phases[0]
                if first_phase.mode == "mentor_qa" and first_phase.questions:
                    q1 = first_phase.questions[0]
                    session["current_question_id"] = q1.id
                    intro = (
                        "Welcome! Before you meet with the client or begin drafting a motion, "
                        "let's walk through your preparation step by step.\n\n"
                        f"**Question 1 ({q1.category}):** {q1.question}"
                    )
                    self._append_msg(
                        session,
                        role="mentor",
                        speaker="Supervising Partner",
                        content=intro,
                        phase_id=first_phase.id,
                        question_id=q1.id,
                    )
                elif first_phase.mode == "client_roleplay":
                    self._enter_client_roleplay_phase(session, first_phase)
        else:
            session["completed"] = True

        self.save_session(session)
        return self.serialize_session(session)

    def update_case_context(
        self,
        session_id: str,
        case_id: Optional[str] = None,
        custom_case_text: str = "",
        custom_client_notes: str = "",
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session = self.load_session(session_id, snapshot=snapshot)
        session["case_id"] = case_id or "none"
        session["custom_case_text"] = custom_case_text.strip()
        session["custom_client_notes"] = custom_client_notes.strip()
        self.save_session(session)
        return self.serialize_session(session)

    def _enter_client_roleplay_phase(self, session: Dict[str, Any], phase: PhaseGroup) -> None:
        session["current_question_id"] = None
        self._append_msg(
            session,
            role="system",
            speaker="Simulation Transition",
            content=(
                f"Entering {phase.name}: Client Interview Simulation. "
                "Roles have switched — you are now speaking directly with the client. "
                "Ask clear, non-pushy questions to uncover their priorities, constraints, facts, and decision process."
            ),
            phase_id=phase.id,
        )
        self._append_msg(
            session,
            role="client",
            speaker="Client",
            content=(
                "Thanks for making time to meet with me today. I know your team received the complaint "
                "we were served with, and I'm anxious to figure out our best move here. Where should we start?"
            ),
            phase_id=phase.id,
        )

    def _advance_to_next_phase(self, session: Dict[str, Any], mentor_prefix: str = "") -> None:
        phases = self.curriculum.phases
        next_idx = session["current_phase_idx"] + 1
        session["current_phase_idx"] = next_idx

        if next_idx >= len(phases):
            session["completed"] = True
            session["current_question_id"] = None
            closing = (
                (mentor_prefix.strip() + "\n\n") if mentor_prefix.strip() else ""
            ) + (
                "Excellent work completing the full preparation, client interview, and post-meeting counseling analysis! "
                "Review your Rubric Scorecard in the side panel, or head to the **Motion Drafting** workspace to draft "
                "and review your Rule 12(b)(6) motion or strategic client memo."
            )
            last_phase_id = phases[-1].id if phases else "done"
            self._append_msg(
                session,
                role="mentor",
                speaker="Supervising Partner",
                content=closing,
                phase_id=last_phase_id,
            )
            return

        next_phase = phases[next_idx]
        if next_phase.mode == "client_roleplay":
            handoff = (
                (mentor_prefix.strip() + "\n\n") if mentor_prefix.strip() else ""
            ) + (
                f"Good preparation. You're ready for **{next_phase.name}**—your client is joining now. "
                "Conduct the interview in your own words; when you've covered everything you need, "
                "we'll regroup to evaluate pleading plausibility and motion strategy."
            )
            prev_phase_id = phases[next_idx - 1].id
            self._append_msg(
                session,
                role="mentor",
                speaker="Supervising Partner",
                content=handoff,
                phase_id=prev_phase_id,
            )
            self._enter_client_roleplay_phase(session, next_phase)
        else:
            self._append_msg(
                session,
                role="system",
                speaker="Simulation Transition",
                content=(
                    f"Entering {next_phase.name}: Returning to Supervising Partner Debrief. "
                    "Synthesize what you learned from the client and the complaint."
                ),
                phase_id=next_phase.id,
            )
            first_q = self._first_pending_in_phase(next_phase, session["question_progress"])
            if first_q is None and next_phase.questions:
                first_q = next_phase.questions[0]
            if first_q:
                session["current_question_id"] = first_q.id
                q_num = first_q.index + 1
                msg_text = (
                    ((mentor_prefix.strip() + "\n\n") if mentor_prefix.strip() else "")
                    + "Welcome back from the client meeting. Let's debrief and decide on the smartest path forward.\n\n"
                    + f"**Question {q_num} ({first_q.category}):** {first_q.question}"
                )
                self._append_msg(
                    session,
                    role="mentor",
                    speaker="Supervising Partner",
                    content=msg_text,
                    phase_id=next_phase.id,
                    question_id=first_q.id,
                )
            else:
                self._advance_to_next_phase(session)

    def _build_interview_digest(self, session: Dict[str, Any]) -> str:
        roleplay_phase_ids = {p.id for p in self.curriculum.phases if p.mode == "client_roleplay"}
        lines: List[str] = []
        for m in session["messages"]:
            if m.get("phase_id") in roleplay_phase_ids and m.get("role") in ("user", "client"):
                who = "Student Lawyer" if m["role"] == "user" else "Client"
                lines.append(f"{who}: {m['content']}")
        return "\n".join(lines[-24:])

    def handle_user_message(
        self,
        session_id: str,
        text: str,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("Message cannot be empty.")

        session = self.load_session(session_id, snapshot=snapshot)
        if session.get("completed"):
            return self.serialize_session(session)

        phases = self.curriculum.phases
        if session.get("case_id") == "ndil_lakeview_cold_chain" and session.get("sim_stage", 1) == 1:
            client_phase = next(
                (p for p in phases if p.mode == "client_roleplay" or p.id == "during_meeting"),
                None
            )
            if client_phase is not None:
                cur_phase = client_phase
                session["current_phase_idx"] = phases.index(client_phase)
            else:
                cur_phase = phases[session["current_phase_idx"]]
        else:
            cur_phase = phases[session["current_phase_idx"]]

        case_bundle = get_case_bundle(
            session.get("case_id"),
            session.get("custom_case_text", ""),
            session.get("custom_client_notes", ""),
        )

        if cur_phase.mode == "mentor_qa":
            return self._handle_mentor_qa_turn(session, cur_phase, cleaned, case_bundle)
        return self._handle_client_roleplay_turn(session, cur_phase, cleaned, case_bundle)

    def _handle_mentor_qa_turn(
        self,
        session: Dict[str, Any],
        cur_phase: PhaseGroup,
        student_text: str,
        case_bundle: Dict[str, Any],
    ) -> Dict[str, Any]:
        cur_qid = session.get("current_question_id")
        question = self.curriculum.questions_by_id.get(cur_qid or "")
        if question is None:
            question = self._first_pending_in_phase(cur_phase, session["question_progress"])
            if question is None:
                self._advance_to_next_phase(session)
                self.save_session(session)
                return self.serialize_session(session)
            session["current_question_id"] = question.id

        q_state = session["question_progress"][question.id]
        prior_attempts = q_state["attempts"]
        is_revision = len(prior_attempts) > 0
        prev_score = q_state.get("current_score")

        interview_digest = self._build_interview_digest(session)
        llm_msgs = build_mentor_eval_messages(
            curriculum=self.curriculum,
            question=question,
            student_answer=student_text,
            prior_attempts=prior_attempts,
            case_bundle=case_bundle,
            interview_digest=interview_digest,
        )

        try:
            gen_out = self.llm.generate(messages=llm_msgs, max_tokens=900, temperature=0.2, enable_thinking=False)
            parsed = parse_llm_json(gen_out["text"])
        except Exception:
            parsed = {
                "score": 2,
                "skill_id": "client_communication",
                "revision_score": None,
                "strengths": "Addressed key legal issues in the complaint.",
                "diagnostic": f"Clear answer identifying facts relating to {question.category}.",
                "mentor_reply": f"Good observation on {question.category}. Let's proceed to the next step."
            }

        max_s = self.curriculum.max_score
        passing = self.curriculum.passing_score
        score = _clamp_int(parsed.get("score"), 0, max_s, default=1)
        passed = score >= passing
        skill_id = parsed.get("skill_id")
        strengths = (parsed.get("strengths") or "").strip()
        diagnostic = (parsed.get("diagnostic") or "").strip()
        mentor_reply = (parsed.get("mentor_reply") or "").strip()
        if not mentor_reply:
            mentor_reply = diagnostic or "Let's refine that point a bit further."

        matched_skill_id = self._record_skill_observation(
            session=session,
            skill_id=skill_id,
            score=score,
            is_revision=is_revision,
            comment=diagnostic or strengths,
            previous_score_to_replace=prev_score,
        )
        matched_skill_name = (
            self.curriculum.skills_by_id[matched_skill_id].skill
            if matched_skill_id and matched_skill_id in self.curriculum.skills_by_id
            else "General"
        )

        # Update Revision/reflection skill automatically when revising
        if is_revision and "revision_reflection" in self.curriculum.skills_by_id:
            rev_raw = parsed.get("revision_score")
            if rev_raw is not None:
                rev_score = _clamp_int(rev_raw, 0, max_s, default=score)
            else:
                delta = score - (prev_score or 0)
                rev_score = min(max_s, max(1, 2 if delta >= 1 else 1))
            self._record_skill_observation(
                session=session,
                skill_id="revision_reflection",
                score=rev_score,
                is_revision=len(session["skill_scores"]["revision_reflection"]["initial_scores"]) > 0,
                comment=f"Revised {question.category} response from {prev_score}/{max_s} to {score}/{max_s}.",
            )

        # Update question progress
        if q_state["initial_score"] is None:
            q_state["initial_score"] = score
        else:
            q_state["revised_score"] = score
        q_state["current_score"] = score
        q_state["passed"] = passed
        q_state["skill_id"] = matched_skill_id
        q_state["last_note"] = diagnostic or strengths
        q_state["attempts"].append(
            {
                "answer": student_text,
                "score": score,
                "feedback": mentor_reply,
                "timestamp": _now_iso(),
            }
        )

        eval_badge = {
            "mode": "mentor_qa",
            "question_id": question.id,
            "category": question.category,
            "attempt": len(q_state["attempts"]),
            "score": score,
            "initial_score": q_state["initial_score"],
            "revised_score": q_state["revised_score"],
            "max_score": max_s,
            "passed": passed,
            "skill_id": matched_skill_id,
            "skill_name": matched_skill_name,
            "strengths": strengths,
            "diagnostic": diagnostic,
        }

        self._append_msg(
            session,
            role="user",
            speaker="You",
            content=student_text,
            phase_id=cur_phase.id,
            question_id=question.id,
            evaluation=eval_badge,
        )

        if passed:
            next_q = self._first_pending_in_phase(cur_phase, session["question_progress"])
            if next_q is not None:
                session["current_question_id"] = next_q.id
                q_num = next_q.index + 1
                combined_reply = (
                    f"{mentor_reply}\n\n"
                    f"**Question {q_num} ({next_q.category}):** {next_q.question}"
                )
                self._append_msg(
                    session,
                    role="mentor",
                    speaker="Supervising Partner",
                    content=combined_reply,
                    phase_id=cur_phase.id,
                    question_id=next_q.id,
                )
            else:
                self._advance_to_next_phase(session, mentor_prefix=mentor_reply)
        else:
            self._append_msg(
                session,
                role="mentor",
                speaker="Supervising Partner",
                content=mentor_reply,
                phase_id=cur_phase.id,
                question_id=question.id,
            )

        self.save_session(session)
        return self.serialize_session(session)

    def _handle_client_roleplay_turn(
        self,
        session: Dict[str, Any],
        cur_phase: PhaseGroup,
        student_text: str,
        case_bundle: Dict[str, Any],
    ) -> Dict[str, Any]:
        phase_chat_history: List[Dict[str, str]] = []
        for m in session["messages"]:
            if m.get("phase_id") == cur_phase.id and m.get("role") in ("user", "client"):
                phase_chat_history.append(
                    {"role": "user" if m["role"] == "user" else "assistant", "content": m["content"]}
                )

        llm_msgs = build_client_roleplay_messages(
            curriculum=self.curriculum,
            phase_questions=cur_phase.questions,
            question_progress=session["question_progress"],
            chat_history=phase_chat_history,
            student_message=student_text,
            case_bundle=case_bundle,
        )

        try:
            gen_out = self.llm.generate(messages=llm_msgs, max_tokens=1000, temperature=0.3, enable_thinking=False)
            parsed = parse_llm_json(gen_out["text"])
        except Exception:
            parsed = self._heuristic_client_reply(student_text)

        max_s = self.curriculum.max_score
        passing = self.curriculum.passing_score
        client_reply = (parsed.get("client_reply") or "").strip() or "Could you clarify what you mean by that?"
        coach_tip = (parsed.get("coach_tip") or "").strip()
        comm_score = _clamp_int(parsed.get("communication_score"), 0, max_s, default=2)

        if "client_communication" in self.curriculum.skills_by_id:
            comm_has_prior = len(session["skill_scores"]["client_communication"]["initial_scores"]) > 0
            self._record_skill_observation(
                session=session,
                skill_id="client_communication",
                score=comm_score,
                is_revision=comm_has_prior,
                comment=coach_tip,
            )

        valid_phase_qids = {q.id for q in cur_phase.questions}
        addressed_badges: List[Dict[str, Any]] = []

        for item in parsed.get("addressed_items") or []:
            if not isinstance(item, dict):
                continue
            qid = item.get("question_id")
            if qid not in valid_phase_qids:
                continue
            q_obj = self.curriculum.questions_by_id[qid]
            q_state = session["question_progress"][qid]
            raw_s = _clamp_int(item.get("score"), 0, max_s, default=1)
            note = (item.get("note") or "").strip()
            skill_id = item.get("skill_id")

            was_attempted = len(q_state["attempts"]) > 0
            prev_best = q_state.get("current_score")
            new_best = max(prev_best, raw_s) if prev_best is not None else raw_s

            matched_skill_id = self._record_skill_observation(
                session=session,
                skill_id=skill_id,
                score=new_best,
                is_revision=was_attempted,
                comment=note,
                previous_score_to_replace=prev_best,
            )
            matched_skill_name = (
                self.curriculum.skills_by_id[matched_skill_id].skill
                if matched_skill_id and matched_skill_id in self.curriculum.skills_by_id
                else "Interviewing"
            )

            if q_state["initial_score"] is None:
                q_state["initial_score"] = raw_s
            elif new_best != q_state["initial_score"]:
                q_state["revised_score"] = new_best

            q_state["current_score"] = new_best
            q_state["passed"] = new_best >= passing
            q_state["skill_id"] = matched_skill_id
            q_state["last_note"] = note
            q_state["attempts"].append(
                {
                    "answer": student_text,
                    "score": raw_s,
                    "feedback": note,
                    "timestamp": _now_iso(),
                }
            )

            addressed_badges.append(
                {
                    "question_id": qid,
                    "category": q_obj.category,
                    "score": new_best,
                    "max_score": max_s,
                    "passed": q_state["passed"],
                    "skill_name": matched_skill_name,
                    "note": note,
                }
            )

        # Dynamically uncover scenario facts based on student inquiry
        t_lower = student_text.lower()
        discovered = session.setdefault("discovered_facts", [])
        discovered_ids = {f["id"] for f in discovered}

        FACT_TRIGGERS = [
            (
                "fact_authority_thresholds",
                ("authority", "decision", "who can", "sign off", "approve", "operating agreement", "cfo", "david park", "who is the client", "board", "marcus authority"),
                "Governance & Authority",
                "Discovered from CEO Elena Rostova",
                "Decision Authority & CFO David Park: CEO Elena Rostova holds executive strategic authority; CFO David Park must sign off on any expenditure or settlement over $25,000, requiring managing board consultation. Marcus Vance has zero authority over litigation.",
            ),
            (
                "fact_refinancing_deadline",
                ("refinanc", "bank", "credit", "deadline", "loan", "75 day", "timing", "when", "urgent", "pressure"),
                "Commercial Urgency",
                "Discovered from CEO Elena Rostova",
                "75-Day Bank Refinancing Window: Commercial credit facility with Midwest Business Bank is up for renewal; open litigation >$250k threatens to freeze Lakeview's credit line.",
            ),
            (
                "fact_budget_cap",
                ("budget", "fee", "cost", "spend", "how much", "expense", "dollars", "funds", "afford"),
                "Financial Constraint",
                "Discovered from CEO Elena Rostova",
                "Litigation Budget Cap: Client budget is strictly $15,000–$25,000; Lakeview cannot afford a protracted $75k+ discovery war over a $68k shipment.",
            ),
            (
                "fact_section_11_2",
                ("contract", "section 11", "11.2", "limitation", "waiver", "consequential", "lost profit", "agreement", "clause", "terms"),
                "Contractual Defense",
                "Discovered from Master Agreement & Elena",
                "Master Agreement Sec. 11.2: Expressly bars consequential and lost-profit damages ($340,000) and caps cumulative warehouse liability at $36,000 (2x monthly storage).",
            ),
            (
                "fact_settlement_appetite",
                ("settle", "offer", "compromise", "resolve", "deal", "negotiat", "informal"),
                "Commercial Resolution",
                "Discovered from CEO Elena Rostova",
                "Settlement Terms: Client willing to offer $30k–$40k cash + $20k storage fee credits conditioned on mutual general release, confidentiality, and no admission of fault.",
            ),
            (
                "fact_dock_records",
                ("what happened", "spoil", "temperature", "pallet", "bay c", "cheese", "alarm", "ticket", "sensor", "dock", "log", "truck", "record"),
                "Evidentiary Facts",
                "Discovered from Marcus Vance",
                "Warehouse Dock Logs & Ticket #409: Receiving dock logs show cheese was delivered at 45°F hot-loaded (violating Sec. 4.1 pre-cooling); internal ticket #409 logged auxiliary sensor alert on Aug 15.",
            ),
            (
                "fact_heartland_relationship",
                ("relationship", "customer", "heartland", "revenue", "recurring", "future business", "partner", "loss of customer"),
                "Commercial Value",
                "Discovered from CEO Elena Rostova",
                "Heartland Commercial Account: Heartland generates ~$190,000/year in recurring storage revenue for Lakeview's Bolingbrook warehouse.",
            ),
        ]

        for fid, words, cat, src, txt in FACT_TRIGGERS:
            if fid not in discovered_ids and any(w in t_lower for w in words):
                discovered.append({
                    "id": fid,
                    "category": cat,
                    "source": src,
                    "text": txt,
                })
                discovered_ids.add(fid)

        # Check if student inquiry matched any guided question to unlock associated facts
        for gq in STAGE1_GUIDED_QUESTIONS:
            if gq["question"].lower() in t_lower or any(fid in discovered_ids for fid in gq.get("fact_ids", [])):
                for fid in gq.get("fact_ids", []):
                    if fid not in discovered_ids:
                        for tfid, _, tcat, tsrc, ttxt in FACT_TRIGGERS:
                            if tfid == fid:
                                discovered.append({
                                    "id": tfid,
                                    "category": tcat,
                                    "source": tsrc,
                                    "text": ttxt,
                                })
                                discovered_ids.add(tfid)
                                break

        # 10-Point Interview Rubric Evaluation
        prior_student_msgs = [
            m["content"] for m in session["messages"]
            if m.get("role") == "user" and m.get("phase_id") == cur_phase.id
        ]
        rubric_10pt = evaluate_interview_10pt_rubric(session, student_text, prior_student_msgs)
        session["interview_rubric_10pt"] = rubric_10pt

        # Case Impact & Consequences Calculation
        case_impact = compute_interview_case_impact(session, current_student_text=student_text)
        session["case_impact"] = case_impact

        eval_payload = {
            "mode": "client_roleplay",
            "communication_score": comm_score,
            "max_score": max_s,
            "addressed_items": addressed_badges,
            "coach_tip": coach_tip,
            "interview_rubric_10pt": rubric_10pt,
            "case_impact": case_impact,
        }

        self._append_msg(
            session,
            role="user",
            speaker="Lawyer (You)",
            content=student_text,
            phase_id=cur_phase.id,
            evaluation=eval_payload,
        )
        self._append_msg(
            session,
            role="client",
            speaker="Elena Rostova, CEO (with Marcus Vance)",
            content=client_reply,
            phase_id=cur_phase.id,
        )

        # Append Supervising Partner coaching feedback to the thread
        cat_sc = rubric_10pt["category_scores"]
        partner_critique_msg = (
            f"**Supervising Partner Evaluation & Rubric Feedback:**\n"
            f"• **Score:** {rubric_10pt['total_score']}/10 (Identifies Key Info: {cat_sc['identifies_key_info']}/3, "
            f"Connects to Goal: {cat_sc['connects_to_goal']}/3, "
            f"Prioritizes & Follows Up: {cat_sc['prioritizes_followup']}/2, "
            f"Recognizes Uncertainty: {cat_sc['recognizes_uncertainty']}/2)\n\n"
            f"• **Inquiry Analysis:** {rubric_10pt['partner_critique']}\n"
            f"• **Strong:** {rubric_10pt['strong']}\n"
            f"• **Missing / Unaddressed:** {rubric_10pt['missing']}\n"
            f"• **Recommended Next Step:** {rubric_10pt['next_step']}"
        )
        self._append_msg(
            session,
            role="assistant",
            speaker="Supervising Partner",
            content=partner_critique_msg,
            phase_id=cur_phase.id,
        )

        # Automatically advance once all During-meeting items pass (legacy guided mode only)
        if not session.get("sim_stage"):
            all_passed = all(
                session["question_progress"][q.id].get("passed") for q in cur_phase.questions
            )
            if all_passed and cur_phase.questions:
                self._advance_to_next_phase(session)

        self.save_session(session)
        return self.serialize_session(session)

    def _heuristic_client_reply(self, text: str) -> Dict[str, Any]:
        t = (text or "").lower()
        qid = None
        if any(w in t for w in ["authority", "decision", "who can", "sign off", "approve", "operating agreement", "cfo", "who is the client"]):
            reply = (
                "As CEO, I hold ultimate executive authority for Lakeview Cold Chain Logistics. "
                "Marcus Vance is our warehouse operations director; he has day-to-day spending authority up to $15,000, "
                "but he cannot authorize litigation filings, major legal expenses, or settlements. "
                "Any settlement or legal budget exceeding $25,000 requires joint approval from me and our CFO David Park, "
                "plus consultation with our three-member managing board."
            )
            qid = "authority_thresholds"
        elif any(w in t for w in ["budget", "fee", "cost", "spend", "how much", "expense", "dollars"]):
            reply = (
                "Our budget is quite tight. We can absorb between $15,000 and $25,000 in total legal spend if we must, "
                "but Marcus's impulse to file an immediate motion to dismiss worries me if it costs $20,000 just to have the judge "
                "allow Heartland to amend their complaint. We cannot afford a protracted $75,000 discovery war over a $68,000 cargo loss."
            )
            qid = "litigation_budget"
        elif any(w in t for w in ["refinanc", "bank", "credit", "deadline", "loan", "75 day", "timing", "when"]):
            reply = (
                "That's our single most urgent constraint. Our commercial credit facility with Midwest Business Bank is up for "
                "formal underwriting renewal in exactly 75 days. Under our covenant terms, any unresolved lawsuit demanding more than "
                "$250,000 gets flagged by the loan committee, which could freeze our line of credit right as we purchase winter inventory. "
                "We need this matter resolved, capped, or removed from the public docket before that 75-day window closes."
            )
            qid = "commercial_deadlines"
        elif any(w in t for w in ["contract", "section 11", "11.2", "limitation", "waiver", "consequential", "lost profit", "agreement"]):
            reply = (
                "Yes! In March 2024, Heartland and Lakeview signed a Master Cold-Storage Agreement. Section 11.2 explicitly bars "
                "any consequential, lost-profit, or reputational damages, and caps our total liability at two times the monthly storage fees "
                "for the affected bay, which is exactly $36,000! That's why Heartland's demand for $340,000 in lost profits is outrageous."
            )
            qid = "contract_terms"
        elif any(w in t for w in ["settle", "offer", "compromise", "resolve", "deal", "negotiat"]):
            reply = (
                "We are very open to a sensible commercial settlement. We would be willing to pay $30,000 to $40,000 in cash—perhaps with "
                "an insurance contribution—plus offer up to $20,000 or $25,000 in storage fee credits over the coming year. In exchange, "
                "we require a full mutual general release, strict confidentiality, and no admission of fault."
            )
            qid = "settlement_appetite"
        elif any(w in t for w in ["what happened", "spoil", "temperature", "pallet", "bay c", "cheese", "alarm", "ticket", "sensor", "facts"]):
            reply = (
                "(Marcus Vance): In Bay C, our auxiliary compressor sensor had an intermittent reading on August 15th—it was logged "
                "as internal maintenance ticket #409. But more importantly, our receiving dock logs show Heartland's own carrier truck "
                "delivered the cheese pallets at 45°F already hot-loaded, in direct violation of Section 4.1 pre-cooling specifications!"
            )
            qid = "factual_narrative"
        elif any(w in t for w in ["immediately file", "immediate motion", "file a motion to dismiss right now", "file 12(b)(6) now", "should we immediately file"]):
            reply = (
                "Marcus is eager to do that, but as CEO, I am deeply concerned. Our litigation budget is capped at $15,000–$25,000, "
                "and our bank refinancing review is in approximately 75 days. If we spend $20,000 filing an immediate motion to dismiss just to have the judge "
                "grant Heartland leave to amend, we will blow past our 75-day loan deadline and exhaust our legal funds with nothing to show for it. "
                "Shouldn't we understand our contract defenses and the evidence before filing?"
            )
            qid = "litigation_budget"
        elif any(w in t for w in ["priorit", "goal", "objective", "rank", "top 3", "most important"]):
            reply = (
                "If I have to rank our top three priorities: First, protect our credit standing and resolve this before our 75-day bank "
                "refinancing review. Second, keep total financial spend predictable and avoid an expensive litigation battle. "
                "Third, preserve our commercial reputation and, if possible, keep Heartland as a customer—they generate nearly $190,000 "
                "a year in recurring storage revenue for our Bolingbrook warehouse."
            )
            qid = "client_priorities"
        else:
            reply = (
                "Marcus and I are here to answer whatever you need counsel. We want to know our options, but we have strict financial "
                "and timing constraints—especially regarding our upcoming bank loan review, our contract terms, and our operating budget. "
                "What specific aspects of our business or the dispute would you like to explore?"
            )
            qid = None

        return {
            "client_reply": reply,
            "communication_score": 2,
            "coach_tip": "Good open-ended inquiry. Continue probing for concrete authority thresholds, deadlines, and adverse records.",
            "addressed_items": [
                {
                    "question_id": qid,
                    "score": 2,
                    "skill_id": "client_communication",
                    "note": f"Elicited information regarding {qid.replace('_', ' ')}."
                }
            ] if qid else []
        }

        self.save_session(session)
        return self.serialize_session(session)

    def skip_or_finish_phase(
        self,
        session_id: str,
        action: str = "skip_question",
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session = self.load_session(session_id, snapshot=snapshot)
        if session.get("completed"):
            return self.serialize_session(session)

        phases = self.curriculum.phases
        cur_phase = phases[session["current_phase_idx"]]

        if cur_phase.mode == "client_roleplay" or action == "finish_phase":
            # Mark any completely untouched items in this phase as skipped (score 0 if unasked)
            for q in cur_phase.questions:
                st = session["question_progress"][q.id]
                if not st["passed"]:
                    st["skipped"] = True
                    if st["initial_score"] is None:
                        st["initial_score"] = 0
                        st["current_score"] = 0
            self._advance_to_next_phase(session)
        else:
            cur_qid = session.get("current_question_id")
            if cur_qid and cur_qid in session["question_progress"]:
                session["question_progress"][cur_qid]["skipped"] = True
            next_q = self._first_pending_in_phase(cur_phase, session["question_progress"])
            if next_q is not None:
                session["current_question_id"] = next_q.id
                q_num = next_q.index + 1
                self._append_msg(
                    session,
                    role="mentor",
                    speaker="Supervising Partner",
                    content=f"Let's move forward for now and revisit that if needed.\n\n**Question {q_num} ({next_q.category}):** {next_q.question}",
                    phase_id=cur_phase.id,
                    question_id=next_q.id,
                )
            else:
                self._advance_to_next_phase(session)

        self.save_session(session)
        return self.serialize_session(session)

    def generate_hint(
        self,
        session_id: str,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session = self.load_session(session_id, snapshot=snapshot)
        if session.get("completed"):
            return {"hint": "You have already completed all guided questions!"}

        phases = self.curriculum.phases
        cur_phase = phases[session["current_phase_idx"]]
        case_bundle = get_case_bundle(
            session.get("case_id"),
            session.get("custom_case_text", ""),
            session.get("custom_client_notes", ""),
        )

        if cur_phase.mode == "client_roleplay":
            uncovered = [
                q for q in cur_phase.questions if not session["question_progress"][q.id].get("passed")
            ]
            msgs = build_hint_messages(
                curriculum=self.curriculum,
                mode="client_roleplay",
                current_question=None,
                uncovered_questions=uncovered,
                case_bundle=case_bundle,
            )
        else:
            cur_q = self.curriculum.questions_by_id.get(session.get("current_question_id") or "")
            msgs = build_hint_messages(
                curriculum=self.curriculum,
                mode="mentor_qa",
                current_question=cur_q,
                uncovered_questions=[],
                case_bundle=case_bundle,
            )

        out = self.llm.generate(messages=msgs, max_tokens=280, temperature=0.3, enable_thinking=False)
        return {"hint": out["text"]}

    def review_motion_draft(
        self,
        draft_type: str,
        draft_text: str,
        session_id: Optional[str] = None,
        case_id: Optional[str] = None,
        custom_case_text: str = "",
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.curriculum.reload_if_needed()
        if not (draft_text or "").strip():
            raise ValueError("Please write or paste a motion / strategy draft before requesting review.")

        summary_lines: List[str] = []
        resolved_case_id = case_id
        resolved_case_text = custom_case_text

        if session_id or snapshot:
            try:
                sid = session_id or (snapshot.get("session_id") if isinstance(snapshot, dict) else "stateless")
                session = self.load_session(sid, snapshot=snapshot)
                if not resolved_case_id:
                    resolved_case_id = session.get("case_id")
                if not resolved_case_text:
                    resolved_case_text = session.get("custom_case_text", "")
                for q in self.curriculum.questions:
                    st = session["question_progress"].get(q.id, {})
                    if st.get("attempts"):
                        last_ans = st["attempts"][-1]["answer"]
                        summary_lines.append(
                            f"- [{q.phase} · {q.category}] {q.question}\n  Student: {last_ans} (Score: {st.get('current_score')}/{self.curriculum.max_score})"
                        )
                interview_digest = self._build_interview_digest(session)
                if interview_digest:
                    summary_lines.append("\nClient Interview Excerpts:\n" + interview_digest)
            except KeyError:
                pass

        case_bundle = get_case_bundle(resolved_case_id, resolved_case_text, "")
        msgs = build_motion_review_messages(
            curriculum=self.curriculum,
            draft_type=draft_type,
            draft_text=draft_text.strip(),
            case_bundle=case_bundle,
            session_summary_text="\n".join(summary_lines),
        )
        out = self.llm.generate(messages=msgs, max_tokens=1400, temperature=0.2, enable_thinking=False)
        parsed = parse_llm_json(out["text"])

        # Enrich skill_ratings with human-readable names
        enriched_ratings = []
        for sr in parsed.get("skill_ratings") or []:
            if not isinstance(sr, dict):
                continue
            sid = sr.get("skill_id", "")
            s_obj = self.curriculum.skills_by_id.get(sid)
            enriched_ratings.append(
                {
                    "skill_id": sid,
                    "skill": s_obj.skill if s_obj else sid,
                    "score": _clamp_int(sr.get("score"), 0, self.curriculum.max_score, default=2),
                    "max_score": self.curriculum.max_score,
                    "comment": sr.get("comment", ""),
                }
            )
        parsed["skill_ratings"] = enriched_ratings
        parsed["max_score"] = self.curriculum.max_score
        return parsed

    def export_rubric_csv(
        self,
        session_id: str,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> str:
        session = self.load_session(session_id, snapshot=snapshot)
        buf = io.StringIO()
        writer = csv.writer(buf)

        level_headers = [lvl["header"] for lvl in self.curriculum.scale]
        writer.writerow(["Skill"] + level_headers + ["Initial score", "Revised score", "Session Notes"])

        for s in self.curriculum.skills:
            st = session["skill_scores"].get(s.id, {})
            lvl_descs = [lvl.description for lvl in s.levels]
            init_s = "" if st.get("initial_score") is None else st.get("initial_score")
            rev_s = "" if st.get("revised_score") is None else st.get("revised_score")
            note = st.get("last_comment") or s.notes
            writer.writerow([s.skill] + lvl_descs + [init_s, rev_s, note])

        return buf.getvalue()

    def serialize_session(self, session: Dict[str, Any]) -> Dict[str, Any]:
        self.curriculum.reload_if_needed()
        phases = self.curriculum.phases
        p_idx = session.get("current_phase_idx", 0)
        cur_phase = phases[p_idx].to_dict() if (not session.get("completed") and p_idx < len(phases)) else None
        cur_q = (
            self.curriculum.questions_by_id[session["current_question_id"]].to_dict()
            if session.get("current_question_id") in self.curriculum.questions_by_id
            else None
        )
        case_bundle = get_case_bundle(
            session.get("case_id"),
            session.get("custom_case_text", ""),
            session.get("custom_client_notes", ""),
        )

        completed_count = sum(
            1
            for q in self.curriculum.questions
            if session["question_progress"].get(q.id, {}).get("passed")
            or session["question_progress"].get(q.id, {}).get("skipped")
        )

        return {
            "session_id": session["session_id"],
            "created_at": session["created_at"],
            "updated_at": session["updated_at"],
            "completed": session["completed"],
            "current_phase_idx": p_idx,
            "current_phase": cur_phase,
            "current_question": cur_q,
            "completed_questions": completed_count,
            "total_questions": len(self.curriculum.questions),
            "sim_stage": session.get("sim_stage", 1),
            "ranked_priorities": session.get("ranked_priorities", []),
            "discovered_facts": session.get("discovered_facts", []),
            "prep_answers": session.get("prep_answers", {}),
            "stage2_colloquy": session.get("stage2_colloquy", {}),
            "guided_questions": STAGE1_GUIDED_QUESTIONS,
            "interview_rubric_10pt": session.get("interview_rubric_10pt") or evaluate_interview_10pt_rubric(session, "", []),
            "case_impact": session.get("case_impact") or compute_interview_case_impact(session),
            "stage_framing": STAGE_FRAMING_OBJECTIVES,
            "stage_synthesis": STAGE_COMPLETION_SYNTHESIS,
            "tradeoff_inputs": session.get("tradeoff_inputs", {}),
            "tradeoff_results": session.get("tradeoff_results", {}),
            "opponent_anticipation": session.get("opponent_anticipation", {}),
            "initial_strategy": session.get("initial_strategy", {}),
            "simulated_event": session.get("simulated_event", {}),
            "revision": session.get("revision", {}),
            "rubric_evaluation": session.get("rubric_evaluation", {}),
            "case": {
                "case_id": case_bundle["case_id"],
                "title": case_bundle["title"],
                "student_case_text": case_bundle["student_case_text"],
            },
            "messages": session["messages"],
            "question_progress": session["question_progress"],
            "skill_scores": session["skill_scores"],
            "session_snapshot": session,
            "curriculum": self.curriculum.to_api_dict(),
        }

    # =========================================================================
    # STRATEGIC JUDGMENT SIMULATION (6 STAGES)
    # =========================================================================

    def set_simulation_stage(
        self,
        session_id: str,
        stage: int,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session = self.load_session(session_id, snapshot=snapshot)
        session["sim_stage"] = max(1, min(6, int(stage)))
        self.save_session(session)
        return self.serialize_session(session)

    def submit_prep_answer(
        self,
        session_id: str,
        question_key: str,
        student_answer: str,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session = self.load_session(session_id, snapshot=snapshot)
        prep = session.setdefault("prep_answers", {})

        feedback_dict = {
            "q1_authority": {
                "question": "Marcus has instructed you to file a motion to dismiss immediately. Before acting on that request, whose interests are you representing, and whose authorisation do you need?",
                "rules": "Illinois Rules of Professional Conduct 1.13 & 1.2",
                "model_answer": "Under Illinois Rule 1.13 (Organization as Client), you represent the corporate entity—Lakeview Cold Chain Logistics, LLC—not employee Marcus Vance. Under Rule 1.2 (Scope of Representation & Allocation of Authority), strategic litigation decisions and financial commitments rest with executive leadership. CEO Elena Rostova holds executive strategic authority, and Lakeview's governance requires CFO David Park's sign-off for expenditures exceeding $25,000.",
                "key_concepts": ["entity", "organization", "1.13", "elena", "rostova", "cfo", "park", "25,000", "authority", "rule 1.2", "marcus"],
            },
            "q2_assumptions": {
                "question": "What information do you currently know, and what assumptions are you making about the client's objectives?",
                "rules": "Illinois Rule of Professional Conduct 1.4",
                "model_answer": "Known facts from complaint: Heartland filed a federal breach-of-contract complaint alleging cheese spoilage in Bay C demanding $68,400 direct inventory loss + $340,000 lost profits; Marcus Vance wants an immediate motion to dismiss. Assumptions: Assuming Marcus speaks for the company, assuming the client wants an aggressive public court battle, and assuming no adverse internal records exist. Rule 1.4 requires direct consultation with Elena Rostova to identify information gaps and true business objectives.",
                "key_concepts": ["known", "assum", "complaint", "marcus", "spoil", "goal", "objective", "gap", "rule 1.4", "aggressive", "408"],
            },
            "q3_priorities": {
                "question": "What three questions would you prioritise in your client interview, and how could the answers affect your eventual recommendation?",
                "rules": "Illinois Rules of Professional Conduct 1.4 & 2.1",
                "model_answer": "Prioritize asking: (1) What are your business deadlines or commercial pressures (e.g. bank refinancing underwriting)? (2) What litigation budget is available ($15k–$25k vs. a $75k+ discovery war)? (3) Is preserving Heartland's commercial relationship important ($190k/year recurring revenue)? Under Rule 2.1 (Advisor), counsel must integrate economic, financial, and reputational factors alongside pure legal merits.",
                "key_concepts": ["budget", "deadline", "timing", "authority", "refinanc", "relationship", "goal", "rule 2.1", "cost", "heartland", "75"],
            },
        }

        q_info = feedback_dict.get(question_key, feedback_dict["q1_authority"])
        ans_clean = (student_answer or "").strip()
        ans_lower = ans_clean.lower()

        matches = sum(1 for c in q_info["key_concepts"] if c in ans_lower)
        if len(ans_clean) < 15:
            assessment = "Brief answer recorded. Compare with the partner guidance below to ensure complete legal grounding."
            rating = "Developing"
        elif matches >= 3:
            assessment = "Excellent analysis! Your answer accurately identifies governing professional conduct rules and client authority constraints."
            rating = "Proficient"
        else:
            assessment = "Good preliminary analysis. Compare your reasoning with the supervisory partner explanation and supporting rules below."
            rating = "Competent"

        prep[question_key] = {
            "student_answer": ans_clean,
            "submitted_at": _now_iso(),
            "rating": rating,
            "assessment": assessment,
            "model_answer": q_info["model_answer"],
            "supporting_rules": q_info["rules"],
            "revealed": True,
        }

        self.save_session(session)
        return self.serialize_session(session)

    def submit_stage2_colloquy_message(
        self,
        session_id: str,
        message: str,
        question_key: Optional[str] = None,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session = self.load_session(session_id, snapshot=snapshot)
        colloquy = session.setdefault("stage2_colloquy", _create_default_stage2_colloquy())

        target_key = question_key or colloquy.get("current_question_key") or "q4_elements"
        if target_key not in STAGE2_COLLOQUY_QUESTIONS:
            target_key = "q4_elements"

        q_def = STAGE2_COLLOQUY_QUESTIONS[target_key]
        clean_msg = (message or "").strip()

        # 1. Append the associate/student message to colloquy chat history
        colloquy.setdefault("messages", []).append({
            "role": "user",
            "speaker": "Lawyer (You)",
            "content": clean_msg,
            "timestamp": _now_iso(),
            "question_key": target_key,
        })

        # 2. Evaluate the student response
        case_bundle = get_case_bundle(
            session.get("case_id"),
            session.get("custom_case_text", ""),
            session.get("custom_client_notes", ""),
        )

        ans_lower = clean_msg.lower()
        matches = sum(1 for c in q_def["key_concepts"] if c in ans_lower)

        rating = "Competent"
        score = 3
        if len(clean_msg) < 20:
            rating = "Developing"
            score = 1
        elif matches >= 4 or (len(clean_msg) >= 110 and matches >= 2):
            rating = "Proficient"
            score = 5
        elif matches >= 2:
            rating = "Competent"
            score = 4
        else:
            rating = "Developing"
            score = 2

        fallback_replies = {
            "q4_elements": (
                f"You have correctly grounded your analysis in governing Illinois contract principles under {q_def['supporting_source']}. "
                "In Illinois, a plaintiff must allege (1) a valid enforceable contract, (2) substantial performance by the plaintiff, "
                "(3) breach by the defendant, and (4) resultant damages. Heartland has formally addressed each element across paragraphs 2, 3, 4, and 6/10. "
                "Therefore, on the face of the complaint alone, Heartland satisfies basic pleading requirements."
            ),
            "q5_facts": (
                f"Excellent distinction under Federal Rule 8(a)(2) and {q_def['supporting_source']}. "
                "The ambient temperature reading (>49°F), the three spoiled pallets, and the delivery dates are concrete factual allegations "
                "that the court must accept as true at this stage. By contrast, Heartland's assertion that Lakeview acted in 'bad faith and reckless disregard' "
                "is a bare legal conclusion that the court disregards under Twombly and Iqbal."
            ),
            "q6_four_corners": (
                f"Crucial procedural insight under {q_def['supporting_source']}. "
                "A Rule 12(b)(6) motion is strictly confined to the Four Corners of the complaint (and incorporated contracts). "
                "We cannot introduce our internal refrigeration logs or technician ticket #409 without converting the motion to a Rule 56 summary judgment under Rule 12(d). "
                "Doing so would trigger formal discovery and completely blow past our 75-day refinancing deadline."
            ),
            "q7_amend": (
                f"Spot-on recognition of Seventh Circuit practice under {q_def['supporting_source']}. "
                "Under Rule 15(a)(2) and Runnion v. Girl Scouts (786 F.3d at 519), district courts routinely grant leave to amend upon granting a 12(b)(6) motion. "
                "Even if we won a dismissal of certain allegations, Heartland would simply replead with more specific facts. "
                "A motion to dismiss does not end this dispute—it merely delays resolution past our 75-day commercial loan deadline."
            ),
            "q8_damages": (
                f"Outstanding commercial and legal evaluation under {q_def['supporting_source']}. "
                "Under Illinois law (Tri-G), lost profits require proof to a reasonable certainty and proximate causation. "
                "More importantly, Master Agreement Section 11.2 contains an express waiver of consequential damages and caps warehouse liability at $36,000. "
                "Because the agreement is central to the claim, we have a decisive legal weapon to eliminate the $340,000 lost profits exposure early."
            ),
        }

        mentor_reply = fallback_replies.get(target_key, "Good legal analysis.")

        if self.llm:
            try:
                llm_msgs = build_stage2_colloquy_messages(
                    case_bundle=case_bundle,
                    question_key=target_key,
                    question_title=q_def["title"],
                    question_text=q_def["question"],
                    why_ask=q_def["why_ask"],
                    supporting_source=q_def["supporting_source"],
                    legal_rule=q_def["legal_rule"],
                    student_answer=clean_msg,
                    prior_messages=colloquy.get("messages", [])[-6:],
                )
                gen_out = self.llm.generate(messages=llm_msgs, max_tokens=450, temperature=0.3, enable_thinking=False)
                parsed = parse_llm_json(gen_out["text"])
                if parsed and parsed.get("mentor_reply"):
                    mentor_reply = parsed["mentor_reply"]
                if parsed and parsed.get("rating"):
                    rating = parsed["rating"]
                if parsed and parsed.get("score"):
                    score = _clamp_int(parsed["score"], 1, 5, default=score)
            except Exception:
                pass

        # 3. Update question state
        colloquy.setdefault("questions", {})
        if target_key not in colloquy["questions"]:
            colloquy["questions"][target_key] = {
                "id": target_key,
                "number": q_def["number"],
                "title": q_def["title"],
                "question": q_def["question"],
                "why_ask": q_def["why_ask"],
                "supporting_source": q_def["supporting_source"],
            }
        colloquy["questions"][target_key].update({
            "status": "completed",
            "student_answer": clean_msg,
            "rating": rating,
            "score": score,
            "feedback": mentor_reply,
            "model_rule": q_def["legal_rule"],
            "answered_at": _now_iso(),
        })

        # 4. Advance to next question or conclude
        next_key = q_def.get("next_key")
        partner_full_message = mentor_reply

        if next_key and next_key in STAGE2_COLLOQUY_QUESTIONS:
            next_q = STAGE2_COLLOQUY_QUESTIONS[next_key]
            colloquy["current_question_key"] = next_key
            if next_key in colloquy["questions"]:
                colloquy["questions"][next_key]["status"] = "in_progress"
            partner_full_message += (
                f"\n\n---\n**Next Question ({next_q['number']} · {next_q['title']}):**\n"
                f"\"{next_q['question']}\""
            )
        else:
            colloquy["current_question_key"] = target_key
            all_done = all(
                colloquy["questions"].get(k, {}).get("status") == "completed"
                for k in STAGE2_COLLOQUY_QUESTIONS
            )
            if all_done:
                partner_full_message += (
                    "\n\n---\n**Supervisory Synthesis:**\n"
                    "Superb work completing our legal analysis colloquy! You have established that while Heartland technically pleaded "
                    "contract breach, Section 11.2 legally caps damages at $36,000, and a Rule 12(b)(6) dismissal carries a 91% risk of "
                    "leave-to-amend delay under Runnion. Now let's review the quantitative decision tree and sensitivity matrix below to test "
                    "these legal realities against Elena Rostova's 75-day refinancing deadline."
                )

        colloquy["messages"].append({
            "role": "assistant",
            "speaker": "Supervising Partner",
            "content": partner_full_message,
            "timestamp": _now_iso(),
            "question_key": target_key,
        })

        self._record_skill_observation(
            session=session,
            skill_id="legal_reasoning",
            score=score,
            is_revision=False,
            comment=f"{q_def['number']}: {rating} - {mentor_reply[:80]}...",
        )

        self.save_session(session)
        return self.serialize_session(session)

    def set_stage2_colloquy_question(
        self,
        session_id: str,
        question_key: str,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session = self.load_session(session_id, snapshot=snapshot)
        colloquy = session.setdefault("stage2_colloquy", _create_default_stage2_colloquy())
        if question_key in STAGE2_COLLOQUY_QUESTIONS:
            colloquy["current_question_key"] = question_key
            q_state = colloquy.setdefault("questions", {}).setdefault(question_key, {})
            if q_state.get("status") in (None, "pending"):
                q_state["status"] = "in_progress"
            q_def = STAGE2_COLLOQUY_QUESTIONS[question_key]
            last_msg = colloquy.get("messages", [])[-1] if colloquy.get("messages") else {}
            if last_msg.get("question_key") != question_key:
                colloquy["messages"].append({
                    "role": "assistant",
                    "speaker": "Supervising Partner",
                    "content": f"Let's focus on **{q_def['number']} ({q_def['title']})**:\n\"{q_def['question']}\"",
                    "timestamp": _now_iso(),
                    "question_key": question_key,
                })
            self.save_session(session)
        return self.serialize_session(session)

    def set_ranked_priorities(
        self,
        session_id: str,
        priorities: List[str],
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session = self.load_session(session_id, snapshot=snapshot)
        cleaned = [p.strip() for p in priorities if p.strip()][:3]
        session["ranked_priorities"] = cleaned

        # Ingest Stage 1 priorities into Stage 2 quantitative weights and recompute decision tree
        weights = map_priorities_to_tradeoff_weights(cleaned)
        cur_inputs = session.get("tradeoff_inputs") or get_default_tradeoff_inputs()
        cur_inputs.update(weights)
        session["tradeoff_inputs"] = cur_inputs
        session["tradeoff_results"] = compute_tradeoffs(cur_inputs)

        self.save_session(session)
        return self.serialize_session(session)

    def update_tradeoffs(
        self,
        session_id: str,
        tradeoff_inputs: Dict[str, Any],
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session = self.load_session(session_id, snapshot=snapshot)
        current_inputs = session.get("tradeoff_inputs") or get_default_tradeoff_inputs()
        current_inputs.update(tradeoff_inputs)
        session["tradeoff_inputs"] = current_inputs
        session["tradeoff_results"] = compute_tradeoffs(current_inputs)
        self.save_session(session)
        return self.serialize_session(session)

    def submit_opponent_anticipation(
        self,
        session_id: str,
        anticipation_text: str,
        probability_estimate: Optional[float] = None,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session = self.load_session(session_id, snapshot=snapshot)
        case_bundle = get_case_bundle(
            session.get("case_id"),
            session.get("custom_case_text", ""),
            session.get("custom_client_notes", ""),
        )
        strat = session.get("initial_strategy", {}).get("branch", "Negotiate / Litigate")
        msgs = build_opponent_anticipation_messages(
            case_bundle=case_bundle,
            proposed_strategy=strat,
            student_anticipation_text=anticipation_text,
            student_probability_estimate=probability_estimate,
        )
        try:
            out = self.llm.generate(messages=msgs, max_tokens=650, temperature=0.2, enable_thinking=False)
            feedback = parse_llm_json(out["text"])
            if not isinstance(feedback, dict) or not feedback.get("assessment"):
                raise ValueError("Incomplete LLM opponent feedback")
        except Exception:
            feedback = self._heuristic_opponent_feedback(anticipation_text, probability_estimate, session)

        session["opponent_anticipation"] = {
            "text": anticipation_text.strip(),
            "probability": probability_estimate,
            "feedback": feedback,
            "updated_at": _now_iso(),
        }
        self.save_session(session)
        return self.serialize_session(session)

    def _heuristic_opponent_feedback(
        self,
        anticipation_text: str,
        probability_estimate: Optional[float],
        session: Dict[str, Any],
    ) -> Dict[str, Any]:
        txt = (anticipation_text or "").strip()
        low = txt.lower()
        words = txt.split()

        has_amend = any(w in low for w in ["amend", "runnion", "15(a)", "replead", "curable", "ticket", "409", "willful"])
        has_commercial = any(w in low for w in ["cash", "supplier", "debt", "credit", "storage", "relationship", "190", "inventory", "settle", "mediat"])
        has_procedural = any(w in low for w in ["discovery", "deposition", "rule 34", "confidential", "fee", "cost", "75", "delay", "leverage", "11.2"])
        concept_count = sum([has_amend, has_commercial, has_procedural])

        prob_pct = int(round((probability_estimate if probability_estimate is not None else 0.7) * 100))

        # Deliberately weak / minimal / superficial response
        if len(words) < 12 or (concept_count == 0 and len(words) < 25):
            return {
                "tactical_rating": "Needs Improvement",
                "assessment": (
                    f"Your analysis ({len(words)} words) is too brief and does not address Heartland's concrete litigation incentives or commercial pressures. "
                    "Effective opponent anticipation must evaluate how opposing counsel reacts to a Rule 12(b)(6) motion versus a structured settlement offer."
                ),
                "opponent_counsel_perspective": (
                    f"With your {prob_pct}% settlement estimate, you have not yet explained what motivates Heartland's counsel (Miller & Vance, LLP): "
                    "if Lakeview files a 12(b)(6) motion, they will immediately seek leave to amend under Runnion and use Rule 26 discovery to obtain Bay C sensor logs."
                ),
                "blind_spots": (
                    "Missing core adversary dynamics: (1) Heartland's likelihood of amending the complaint to plead willful misconduct (Ticket #409); "
                    "(2) Heartland's supplier cash-flow need for fast recovery vs. lengthy federal discovery; and (3) how storage fee credits leverage their $190k/yr relationship."
                ),
            }

        if concept_count == 1 or len(words) < 28:
            addressed = []
            missed = []
            if has_amend:
                addressed.append("Rule 15 leave-to-amend / pleading cure risk")
            else:
                missed.append("Heartland's ability to amend under Runnion v. Girl Scouts")
            if has_commercial:
                addressed.append("Heartland's commercial/settlement incentives")
            else:
                missed.append("Heartland's dairy-supplier cash pressure and storage-credit leverage")
            if has_procedural:
                addressed.append("discovery/cost/confidentiality dynamics")
            else:
                missed.append("discovery escalation risks and the 75-day bank deadline")

            prob_note = (
                f"Your {prob_pct}% settlement estimate is plausible but needs stronger factual grounding."
                if 35 <= prob_pct <= 85
                else f"Your {prob_pct}% settlement estimate appears {'overly pessimistic' if prob_pct < 35 else 'overly optimistic'} without weighing Heartland's cash constraints."
            )
            return {
                "tactical_rating": "Developing",
                "assessment": (
                    f"Partially developed analysis: you identified {', '.join(addressed)}, "
                    f"but left key strategic gaps regarding {', and '.join(missed)}. {prob_note}"
                ),
                "opponent_counsel_perspective": (
                    "Heartland's counsel will exploit any procedural opening—if forced into motion briefing, they will demand Ticket #409 and warehouse logs in discovery "
                    "rather than stipulating to dismissal."
                ),
                "blind_spots": (
                    f"To reach a Strong assessment, explicitly analyze {' and '.join(missed)} and tie your {prob_pct}% settlement estimate to concrete trade terms."
                ),
            }

        if concept_count == 2:
            return {
                "tactical_rating": "Competent",
                "assessment": (
                    f"Solid opponent modeling addressing {'amendment risk and ' if has_amend else ''}"
                    f"{'commercial leverage' if has_commercial else 'procedural/discovery costs'}. "
                    f"Your {prob_pct}% settlement probability estimate aligns reasonably with a structured business resolution."
                ),
                "opponent_counsel_perspective": (
                    "Heartland's counsel will immediately seek leave to amend under Rule 15(a) if a 12(b)(6) motion is filed, "
                    "but will recommend accepting a confidential cash-and-credit package if it delivers near-term liquidity."
                ),
                "blind_spots": (
                    "Strengthen your analysis further by explicitly connecting "
                    f"{'Rule 15 amendment (Runnion)' if not has_amend else ('storage fee credits & $190k/yr relationship' if not has_commercial else 'discovery cost asymmetry & confidentiality')} "
                    "to Lakeview's 75-day refinancing window."
                ),
            }

        return {
            "tactical_rating": "Strong",
            "assessment": (
                f"Comprehensive strategic empathy: you accurately modeled Heartland's Rule 15 amendment playbook, commercial cash-flow pressures, "
                f"and discovery/confidentiality leverage, calibrating a well-supported {prob_pct}% settlement likelihood."
            ),
            "opponent_counsel_perspective": (
                "Faced with Section 11.2's $36,000 cap on one hand and an immediate cash + storage credit offer on the other, "
                "Heartland's counsel will advise leadership to settle confidentially rather than fund uncertain federal discovery."
            ),
            "blind_spots": (
                "Verify that your settlement terms include a mutual general release and strict non-disparagement so Midwest Business Bank "
                "sees a clean dismissal with prejudice prior to Day 75."
            ),
        }

    def submit_initial_strategy(
        self,
        session_id: str,
        branch: str,
        terms: str,
        rationale: str,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session = self.load_session(session_id, snapshot=snapshot)
        session["initial_strategy"] = {
            "branch": branch.strip(),
            "terms": terms.strip(),
            "rationale": rationale.strip(),
            "created_at": _now_iso(),
        }
        trade_in = session.get("tradeoff_inputs", {})
        opp_prob = session.get("opponent_anticipation", {}).get("probability")
        event_details = {
            "settlement_cash": trade_in.get("settlement_offer_cash", 35000.0),
            "storage_credits": trade_in.get("settlement_offer_credits", 20000.0),
            "opp_settlement_prob": opp_prob,
            "terms": terms,
            "rationale": rationale,
        }
        session["simulated_event"] = trigger_simulated_event(branch, event_details)
        session["sim_stage"] = 5
        self.save_session(session)
        return self.serialize_session(session)

    def trigger_sim_event(
        self,
        session_id: str,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session = self.load_session(session_id, snapshot=snapshot)
        strat = session.get("initial_strategy", {})
        trade_in = session.get("tradeoff_inputs", {})
        opp_prob = session.get("opponent_anticipation", {}).get("probability")
        event_details = {
            "settlement_cash": trade_in.get("settlement_offer_cash", 35000.0),
            "storage_credits": trade_in.get("settlement_offer_credits", 20000.0),
            "opp_settlement_prob": opp_prob,
            "terms": strat.get("terms", ""),
            "rationale": strat.get("rationale", ""),
        }
        session["simulated_event"] = trigger_simulated_event(strat.get("branch", "negotiate"), event_details)
        session["sim_stage"] = 5
        self.save_session(session)
        return self.serialize_session(session)

    def submit_revision_and_evaluate(
        self,
        session_id: str,
        revised_action: str,
        pivoted: bool,
        revised_rationale: str,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session = self.load_session(session_id, snapshot=snapshot)
        session["revision"] = {
            "action": revised_action.strip(),
            "pivoted": bool(pivoted),
            "rationale": revised_rationale.strip(),
            "updated_at": _now_iso(),
        }

        case_bundle = get_case_bundle(
            session.get("case_id"),
            session.get("custom_case_text", ""),
            session.get("custom_client_notes", ""),
        )
        trade_res = session.get("tradeoff_results", {})
        comp_text = ""
        if trade_res and "path_comparisons" in trade_res:
            paths = trade_res["path_comparisons"]
            comp_text = (
                f"- Negotiate EV: ${paths.get('negotiate', {}).get('total_ev', 0):,.0f} (Utility: {paths.get('negotiate', {}).get('client_utility_score', 0)}%)\n"
                f"- Litigate EV: ${paths.get('litigate', {}).get('total_ev', 0):,.0f} (Utility: {paths.get('litigate', {}).get('client_utility_score', 0)}%)\n"
                f"- Investigate EV: ${paths.get('investigate', {}).get('total_ev', 0):,.0f} (Utility: {paths.get('investigate', {}).get('client_utility_score', 0)}%)\n"
                f"- P(Permanent Dismissal without leave to amend): {trade_res.get('probabilities', {}).get('p_dismissal_permanent', 0.09) * 100:.1f}%\n"
            )

        dossier = {
            "interview_messages": session.get("messages", []),
            "ranked_priorities": session.get("ranked_priorities", []),
            "tradeoffs_summary": comp_text,
            "opponent_anticipation_text": session.get("opponent_anticipation", {}).get("text", ""),
            "initial_strategy": session.get("initial_strategy", {}),
            "simulated_event": session.get("simulated_event", {}),
            "revised_strategy": session.get("revision", {}),
        }

        eval_msgs = build_strategic_evaluation_messages(case_bundle, dossier)
        try:
            gen_out = self.llm.generate(messages=eval_msgs, max_tokens=1400, temperature=0.2, enable_thinking=False)
            rubric_eval = parse_llm_json(gen_out["text"])
            if not isinstance(rubric_eval, dict) or "total_score" not in rubric_eval:
                raise ValueError("Incomplete LLM rubric JSON")
        except Exception:
            rubric_eval = self._heuristic_strategic_evaluation(session)

        session["rubric_evaluation"] = rubric_eval
        session["sim_stage"] = 6
        self.save_session(session)
        return self.serialize_session(session)

    def _heuristic_strategic_evaluation(self, session: Dict[str, Any]) -> Dict[str, Any]:
        ranked = session.get("ranked_priorities", [])
        init_strat = session.get("initial_strategy", {})
        rev = session.get("revision", {})
        opp = session.get("opponent_anticipation", {})
        sim_ev = session.get("simulated_event", {})
        interview_rubric = session.get("interview_rubric_10pt") or evaluate_interview_10pt_rubric(session, "", [])
        colloquy_qs = session.get("stage2_colloquy", {}).get("questions", {})

        branch = (init_strat.get("branch") or "").lower()
        init_rat = (init_strat.get("rationale") or "").strip()
        rev_rat = (rev.get("rationale") or "").strip()
        opp_text = (opp.get("text") or "").strip()
        all_written = f"{init_rat} {rev_rat} {opp_text}".lower()

        # 1. Client Interviewing (0-25 pts)
        # Up to 15 pts from Stage 1 10-pt rubric, up to 5 pts from priority ranking, up to 5 pts from citing client constraints in writing
        interview_10 = int(interview_rubric.get("total_score", 0))
        pts_interview_q = round((interview_10 / 10.0) * 15)
        pts_priorities = 0
        if len(ranked) >= 3:
            pts_priorities += 3
            if "refinancing_timing" in ranked:
                pts_priorities += 1
            if "financial_exposure" in ranked or "control_expenses" in ranked:
                pts_priorities += 1
        elif len(ranked) >= 1:
            pts_priorities += 1
        pts_auth_refs = 0
        if any(w in all_written for w in ["elena", "david park", "cfo", "authority", "1.13", "marcus"]):
            pts_auth_refs += 3
        if any(w in all_written for w in ["75", "refinanc", "budget", "25,000", "25k", "190"]):
            pts_auth_refs += 2
        score_interview = min(25, pts_interview_q + pts_priorities + pts_auth_refs)

        if score_interview >= 21:
            fb_interview = (
                f"Strong client interviewing ({interview_10}/10 in Stage 1) and clear integration of Elena Rostova / CFO David Park's "
                "approval authority, the $15k–$25k budget cap, and the 75-day bank refinancing deadline."
            )
        elif score_interview >= 14:
            fb_interview = (
                f"Moderate client interviewing ({interview_10}/10 in Stage 1). You captured some constraints, "
                "but your written strategy should more explicitly anchor recommendations in CFO David Park's >$25k sign-off and the 75-day loan review."
            )
        else:
            fb_interview = (
                f"Limited client discovery ({interview_10}/10 in Stage 1) and minimal reference to client authority or commercial constraints. "
                "Before recommending litigation action, elicit decision authority (Rule 1.13), budget limits, and the 75-day refinancing window."
            )

        # 2. Legal Reasoning (0-25 pts)
        completed_colloquy = sum(1 for q in colloquy_qs.values() if q.get("status") == "completed")
        pts_colloquy = min(10, completed_colloquy * 2)
        pts_doctrine = 0
        if any(w in all_written for w in ["11.2", "limitation of liability", "consequential", "36,000", "36k"]):
            pts_doctrine += 5
        if any(w in all_written for w in ["runnion", "amend", "rule 15", "15(a)"]):
            pts_doctrine += 5
        if any(w in all_written for w in ["four corners", "12(b)(6)", "12(d)", "rule 56", "ticket #409", "409", "rule 1."]):
            pts_doctrine += 5
        # Partial credit for basic legal reasoning even without exact citations if substantive
        if pts_doctrine == 0 and len(all_written.split()) >= 25:
            pts_doctrine = 6
        elif pts_doctrine == 0 and len(all_written.split()) >= 10:
            pts_doctrine = 3
        score_legal = min(25, pts_colloquy + pts_doctrine)

        if score_legal >= 20:
            fb_legal = (
                "Sound application of Master Agreement Section 11.2, Illinois contract law, Four Corners limits under Rule 12(b)(6)/12(d), "
                "and Seventh Circuit leave-to-amend doctrine under Runnion v. Girl Scouts."
            )
        elif score_legal >= 12:
            fb_legal = (
                "Developing legal analysis: you touched on basic pleading or contract issues, but omitted key doctrines such as "
                "Section 11.2's $36,000 cap, Rule 12(d) conversion for extrinsic logs, or Runnion's liberal amendment standard."
            )
        else:
            fb_legal = (
                "Insufficient legal reasoning: your written analysis lacks doctrinal grounding in Illinois breach-of-contract elements, "
                "Section 11.2's consequential-damages waiver, Four Corners restrictions, and Rule 15(a) leave to amend."
            )

        # 3. Risk & Uncertainty (0-20 pts)
        trade_res = session.get("tradeoff_results", {})
        opp_prob = opp.get("probability")
        pts_risk = 0
        if trade_res:
            pts_risk += 4
        if len(opp_text.split()) >= 25:
            pts_risk += 5
        elif len(opp_text.split()) >= 10:
            pts_risk += 2
        if opp_prob is not None:
            pts_risk += 3
        if any(w in all_written for w in ["probabilit", "expected value", "ev", "risk", "uncertain", "9%", "amend", "exposure", "discovery"]):
            pts_risk += 5
        if any(w in all_written for w in ["75", "deadline", "delay", "timeline", "credit line"]):
            pts_risk += 3
        score_risk = min(20, pts_risk)

        if score_risk >= 16:
            fb_risk = (
                "Rigorous handling of conditional probabilities (P(dismissal) = P(grant) × P(no amendment | grant)), "
                "sensitivity to Rule 15 amendment, and opponent settlement likelihood."
            )
        elif score_risk >= 10:
            fb_risk = (
                "Basic recognition of litigation risk, but your written reasoning should more explicitly weigh conditional amendment odds, "
                "expected financial value, and the timeline risk to Lakeview's 75-day refinancing window."
            )
        else:
            fb_risk = (
                "Weak risk and uncertainty analysis: your responses do not adequately address conditional dismissal probability, "
                "opponent counter-moves, or the expected cost/timeline gap between settlement and discovery."
            )

        # 4. Strategic Judgment (0-20 pts)
        init_words = len(init_rat.split())
        pts_strat = 0
        if init_words >= 40:
            pts_strat += 10
        elif init_words >= 20:
            pts_strat += 6
        elif init_words >= 8:
            pts_strat += 3
        else:
            pts_strat += 1

        if "negotiat" in branch or "investigat" in branch:
            pts_strat += 5
        elif "litigat" in branch:
            # Litigate is defensible only if student explicitly confronts the 75-day & Runnion tradeoff
            pts_strat += 3 if ("runnion" in init_rat.lower() or "75" in init_rat.lower()) else 1

        if any(w in init_rat.lower() for w in ["priority", "refinanc", "75", "190", "budget", "credit", "insur", "confidential"]):
            pts_strat += 5
        elif init_words >= 20:
            pts_strat += 2
        score_strat = min(20, pts_strat)

        if score_strat >= 16:
            fb_strat = (
                f"Strong client-centered strategic judgment on the '{branch or 'selected'}' path, tying legal tactics directly to "
                "budget constraints, credit facility preservation, and commercial relationship value."
            )
        elif score_strat >= 10:
            fb_strat = (
                f"Developing strategic rationale ({init_words} words). Expand how your chosen '{branch or 'selected'}' strategy "
                "protects Lakeview's 75-day refinancing deadline, $25k budget cap, and $190k/yr Heartland account."
            )
        else:
            fb_strat = (
                f"Insufficient strategic justification ({init_words} words). A defensible recommendation must explain why the chosen option "
                "outperforms alternatives given Lakeview's financing deadline, budget limit, and reputational risk."
            )

        # 5. Reflection & Revision (0-10 pts)
        rev_words = len(rev_rat.split())
        pts_rev = 0
        if rev_words >= 40:
            pts_rev += 5
        elif rev_words >= 20:
            pts_rev += 3
        elif rev_words >= 8:
            pts_rev += 2
        else:
            pts_rev += 1

        if any(w in rev_rat.lower() for w in ["event", "409", "ticket", "amend", "runnion", "bank", "refinanc", "insur", "37", "38", "32", "62", "standstill", "mediat", "counter"]):
            pts_rev += 3
        if any(w in rev_rat.lower() for w in ["pivot", "persist", "assum", "learn", "revis", "adjust", "confirm"]):
            pts_rev += 2
        score_rev = min(10, pts_rev)

        if score_rev >= 8:
            fb_rev = (
                "Thoughtful post-event reflection directly engaging with the simulated Stage 5 outcome and explaining whether "
                "to pivot or persist in light of empirical reality."
            )
        elif score_rev >= 5:
            fb_rev = (
                f"Brief reflection ({rev_words} words). Connect your post-event decision more explicitly to the specific Stage 5 facts "
                "(e.g., bank status, Ticket #409, or settlement/mediation terms)."
            )
        else:
            fb_rev = (
                f"Minimal reflection ({rev_words} words). Effective reflection requires comparing your Stage 4 assumptions against the Stage 5 event "
                "and justifying your updated course of action."
            )

        total = score_interview + score_legal + score_risk + score_strat + score_rev
        anchor = "Strong" if total >= 90 else ("Competent" if total >= 75 else ("Developing" if total >= 60 else "Needs Improvement"))

        if total >= 90:
            overall = (
                "Outstanding strategic counseling: you integrated client authority, commercial timing, doctrinal pleading limits, "
                "quantitative tradeoffs, and post-event reflection into a cohesive, client-centered recommendation."
            )
            pre_post = "Your reasoning matured across the simulation, keeping legal tactics subordinated to Lakeview's commercial survival."
        elif total >= 75:
            overall = (
                "Competent performance showing solid grasp of the core dispute, with room to deepen doctrinal specificity "
                "(Section 11.2, Rule 12(d), Runnion) or connect written rationales more tightly to client constraints."
            )
            pre_post = "You adapted reasonably to the Stage 5 event, though key tradeoffs could be articulated with greater precision."
        elif total >= 60:
            overall = (
                "Developing work: while some elements of the case were addressed, major gaps remain in written legal reasoning, "
                "risk calibration, or client-centered strategic justification."
            )
            pre_post = "Your post-event reflection only partially reconciled your initial assumptions with the simulated outcome."
        else:
            overall = (
                "Needs Improvement: your written rationales across Stages 3, 4, and 6 were too brief or omitted essential legal and commercial factors "
                "(CFO David Park's authority, 75-day refinancing, Section 11.2, and Runnion amendment risk)."
            )
            pre_post = "The simulation revealed major gaps between brief initial assumptions and the procedural/commercial realities of Stage 5."

        coaching = []
        if score_interview < 20:
            coaching.append("Elicit and cite organizational authority (Elena Rostova & CFO David Park >$25k) and the 75-day refinancing window.")
        if score_legal < 20:
            coaching.append("Ground your written rationale in Master Agreement Sec. 11.2 ($36k cap), Four Corners limits (Rule 12(d)), and Runnion leave-to-amend.")
        if score_risk < 16:
            coaching.append("Explicitly connect conditional dismissal probabilities and expected value to Lakeview's $25k budget and 75-day bank deadline.")
        if score_strat < 16 or score_rev < 8:
            coaching.append("Provide detailed, evidence-backed written rationales in Stages 4 and 6 that directly address Stage 5 event outcomes.")
        if not coaching:
            coaching = [
                "Continue verifying whether an opponent's complaint can be cured by Rule 15 amendment before recommending a $20k Rule 12(b)(6) motion.",
                "Leverage non-monetary commercial assets (such as warehouse fee credits) to bridge settlement gaps while preserving key accounts.",
                "Audit internal records (like Ticket #409) privately before taking public litigation positions.",
            ]

        return {
            "client_interviewing_score": score_interview,
            "client_interviewing_feedback": fb_interview,
            "legal_reasoning_score": score_legal,
            "legal_reasoning_feedback": fb_legal,
            "risk_uncertainty_score": score_risk,
            "risk_uncertainty_feedback": fb_risk,
            "strategic_judgment_score": score_strat,
            "strategic_judgment_feedback": fb_strat,
            "reflection_revision_score": score_rev,
            "reflection_revision_feedback": fb_rev,
            "total_score": total,
            "performance_anchor": anchor,
            "overall_critique": overall,
            "pre_post_comparison_note": pre_post,
            "actionable_coaching": coaching,
        }

    def export_simulation_rubric_csv(
        self,
        session_id: str,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> str:
        session = self.load_session(session_id, snapshot=snapshot)
        r_eval = session.get("rubric_evaluation", {})
        buf = io.StringIO()
        writer = csv.writer(buf)

        writer.writerow(["Innovation Lab | Strategic Judgment Simulation — Evaluation Report"])
        writer.writerow(["Session ID", session.get("session_id")])
        writer.writerow(["Case", "Heartland Specialty Foods v. Lakeview Cold Chain Logistics (N.D. Ill.)"])
        writer.writerow(["Total Score", f"{r_eval.get('total_score', 'N/A')}/100"])
        writer.writerow(["Performance Anchor", r_eval.get("performance_anchor", "Pending")])
        writer.writerow([])
        writer.writerow(["Dimension", "Max Points", "Earned Score", "Evaluator Feedback"])
        writer.writerow([
            "Client Interviewing",
            25,
            r_eval.get("client_interviewing_score", "N/A"),
            r_eval.get("client_interviewing_feedback", "N/A"),
        ])
        writer.writerow([
            "Legal Reasoning",
            25,
            r_eval.get("legal_reasoning_score", "N/A"),
            r_eval.get("legal_reasoning_feedback", "N/A"),
        ])
        writer.writerow([
            "Risk and Uncertainty",
            20,
            r_eval.get("risk_uncertainty_score", "N/A"),
            r_eval.get("risk_uncertainty_feedback", "N/A"),
        ])
        writer.writerow([
            "Strategic Judgment",
            20,
            r_eval.get("strategic_judgment_score", "N/A"),
            r_eval.get("strategic_judgment_feedback", "N/A"),
        ])
        writer.writerow([
            "Reflection and Revision",
            10,
            r_eval.get("reflection_revision_score", "N/A"),
            r_eval.get("reflection_revision_feedback", "N/A"),
        ])
        writer.writerow([])
        writer.writerow(["Executive Summary", r_eval.get("overall_critique", "N/A")])
        writer.writerow(["Pre/Post Evolution", r_eval.get("pre_post_comparison_note", "N/A")])

        # Stage 1 10-Point Interview Rubric & Case Impact Summary
        rubric_10pt = session.get("interview_rubric_10pt") or evaluate_interview_10pt_rubric(session, "", [])
        case_impact = session.get("case_impact") or compute_interview_case_impact(session)
        writer.writerow([])
        writer.writerow(["Stage 1 Client Interview Rubric (10-Point Categorical Model)"])
        writer.writerow(["Interview Score", f"{rubric_10pt.get('total_score', 0)}/10"])
        cat_scores = rubric_10pt.get("category_scores", {})
        writer.writerow(["• Identifies Key Info (0-3)", f"{cat_scores.get('identifies_key_info', 0)}/3"])
        writer.writerow(["• Connects to Goal (0-3)", f"{cat_scores.get('connects_to_goal', 0)}/3"])
        writer.writerow(["• Prioritizes & Follows Up (0-2)", f"{cat_scores.get('prioritizes_followup', 0)}/2"])
        writer.writerow(["• Recognizes Uncertainty (0-2)", f"{cat_scores.get('recognizes_uncertainty', 0)}/2"])
        writer.writerow(["Interview Strengths", rubric_10pt.get("strong", "")])
        writer.writerow(["Interview Missing Items", rubric_10pt.get("missing", "")])
        writer.writerow(["Interview Recommended Next Step", rubric_10pt.get("next_step", "")])
        writer.writerow([])
        writer.writerow(["Case Impact & Resource Consequences (75-Day Loan Timeline)"])
        writer.writerow(["Elapsed Days vs 75-Day Bank Deadline", f"{case_impact.get('elapsed_days', 0)} elapsed / {case_impact.get('days_remaining_refinancing', 0)} remaining"])
        writer.writerow(["Estimated Additional Fees", f"${case_impact.get('estimated_additional_fees', 0):,} (Illustrative Pedagogical Estimate)"])
        writer.writerow(["Refinancing Status", case_impact.get("refinancing_status", "N/A")])
        for unres in case_impact.get("unresolved_issues", []):
            writer.writerow(["Unresolved Consequence", f"{unres.get('issue')}: +{unres.get('time_days')} days, +${unres.get('cost_dollars')} -> {unres.get('reason')}"])
        return buf.getvalue()

    def create_prepared_demo_session(self) -> Dict[str, Any]:
        """Create a pre-populated 6-stage demonstration session with strong outputs across all stages."""
        created = self.create_session(case_id="ndil_lakeview_cold_chain")
        sid = created["session_id"]
        session = self.load_session(sid)

        # Stage 1: Prep Answers + Guided Interview Questions + Ranked Priorities
        session["prep_answers"] = {
            "q1_authority": {
                "answer": "Under Illinois Rule 1.13, Lakeview Cold Chain Logistics LLC is the client, not Marcus Vance. CEO Elena Rostova holds litigation authority, and CFO David Park must co-sign commitments over $25,000.",
                "rating": "Strong",
                "feedback": "Accurate application of Rule 1.13 and Lakeview's Operating Agreement.",
            },
            "q2_assumptions": {
                "answer": "We know the complaint alleges $68,400 direct and $340,000 consequential damages. We must not assume Lakeview wants an immediate motion to dismiss without checking budget and business timelines.",
                "rating": "Strong",
                "feedback": "Clearly distinguishes pleaded allegations from unverified assumptions.",
            },
            "q3_priorities": {
                "answer": "Prioritize: (1) decision authority and CFO approval thresholds; (2) commercial deadlines or financing covenants; and (3) Master Agreement defenses and internal records.",
                "rating": "Strong",
                "feedback": "Well-sequenced, client-centered interview plan.",
            },
        }

        demo_questions = [
            (
                "Who within Lakeview has authority to approve litigation filings or a settlement, and what internal approvals are required?",
                "As CEO, I hold ultimate executive authority for Lakeview Cold Chain Logistics. Marcus Vance cannot authorize filings or spend over $15,000. Any settlement or budget exceeding $25,000 requires joint approval from me and CFO David Park.",
            ),
            (
                "Are there business deadlines, financing renewals, or external pressures affecting the timing of this dispute?",
                "Our commercial credit facility with Midwest Business Bank is up for formal underwriting renewal in 75 days. Any unresolved lawsuit exceeding $250,000 threatens to freeze our credit line.",
            ),
            (
                "Does the Master Agreement contain any terms limiting damages or liability for warehouse storage?",
                "Section 11.2 explicitly bars consequential and lost-profit damages ($340,000) and caps cumulative warehouse liability at 2x monthly storage fees ($36,000).",
            ),
            (
                "What temperature logs and maintenance records exist for Bay C during the shipment period?",
                "(Marcus Vance): Dock logs show Heartland's truck delivered the cheese at 45°F hot-loaded, but internal maintenance ticket #409 also logged an auxiliary sensor alert on August 15.",
            ),
        ]
        for q_txt, c_txt in demo_questions:
            self._append_msg(session, role="user", speaker="Lawyer (You)", content=q_txt, phase_id="during_meeting")
            self._append_msg(session, role="client", speaker="Elena Rostova, CEO (with Marcus Vance)", content=c_txt, phase_id="during_meeting")

        session["discovered_facts"] = [
            {
                "id": "known_marcus_preference",
                "category": "Known Authority",
                "source": "Supervising Partner Intake Note",
                "text": "Marcus Vance (Warehouse Ops) wants to file an immediate motion to dismiss, but lacks authority for dispositive litigation filings or budgets over $15,000.",
            },
            {
                "id": "known_elena_authority",
                "category": "Known Authority",
                "source": "Supervising Partner Intake Note",
                "text": "CEO Elena Rostova holds executive strategic authority; joint CFO David Park sign-off required for legal commitments exceeding $25,000.",
            },
            {
                "id": "fact_authority_thresholds",
                "category": "Governance & Authority",
                "source": "Discovered from CEO Elena Rostova",
                "text": "Decision Authority & CFO David Park: CFO David Park must sign off on any expenditure or settlement over $25,000.",
            },
            {
                "id": "fact_refinancing_deadline",
                "category": "Commercial Urgency",
                "source": "Discovered from CEO Elena Rostova",
                "text": "75-Day Bank Refinancing Window: Commercial credit facility with Midwest Business Bank is up for renewal; open litigation >$250k threatens to freeze Lakeview's credit line.",
            },
            {
                "id": "fact_section_11_2",
                "category": "Contractual Defense",
                "source": "Discovered from Master Agreement & Elena",
                "text": "Master Agreement Sec. 11.2: Expressly bars consequential and lost-profit damages ($340,000) and caps cumulative warehouse liability at $36,000 (2x monthly storage).",
            },
            {
                "id": "fact_dock_records",
                "category": "Evidentiary Facts",
                "source": "Discovered from Marcus Vance",
                "text": "Warehouse Dock Logs & Ticket #409: Receiving dock logs show cheese was delivered at 45°F hot-loaded; internal ticket #409 logged auxiliary sensor alert on Aug 15.",
            },
        ]

        session["interview_rubric_10pt"] = evaluate_interview_10pt_rubric(
            session, demo_questions[-1][0], [q for q, _ in demo_questions[:-1]]
        )
        session["case_impact"] = compute_interview_case_impact(session)
        session["ranked_priorities"] = ["refinancing_timing", "financial_exposure", "relationship_heartland"]

        # Stage 2: Tradeoffs & Colloquy completion
        trade_inputs = get_default_tradeoff_inputs()
        trade_inputs.update(map_priorities_to_tradeoff_weights(session["ranked_priorities"]))
        session["tradeoff_inputs"] = trade_inputs
        session["tradeoff_results"] = compute_tradeoffs(trade_inputs)
        colloquy = session.get("stage2_colloquy", _create_default_stage2_colloquy())
        for k, qdata in colloquy.get("questions", {}).items():
            qdata["status"] = "completed"
            qdata["rating"] = "Strong"
            qdata["score"] = 3
            qdata["model_rule"] = STAGE2_COLLOQUY_QUESTIONS[k]["legal_rule"]
        session["stage2_colloquy"] = colloquy

        # Stage 3: Opponent Anticipation
        opp_text = (
            "If Lakeview files a Rule 12(b)(6) motion, Heartland's counsel will immediately request leave to amend under "
            "Runnion v. Girl Scouts (Rule 15(a)) and use discovery to obtain internal Ticket #409, pushing litigation past our "
            "75-day bank refinancing deadline. However, Heartland faces dairy supplier cash-flow pressures and values its $190k/yr "
            "cold-storage relationship, making a confidential structured settlement ($35k cash + $20k storage fee credits) highly attractive."
        )
        session["opponent_anticipation"] = {
            "text": opp_text,
            "probability": 0.72,
            "feedback": self._heuristic_opponent_feedback(opp_text, 0.72, session),
            "updated_at": _now_iso(),
        }

        # Stage 4: Initial Strategy
        terms = "$35,000 cash + $20,000 storage fee credits, mutual general release, confidentiality, and no admission of fault."
        rationale = (
            "Recommend Option A (Structured Settlement) with joint approval from CEO Elena Rostova and CFO David Park under Rule 1.13/1.2. "
            "Under Section 11.2, direct liability is capped at $36,000 and consequential damages ($340,000) are barred, but filing a Rule 12(b)(6) "
            "motion carries only a 9% chance of permanent dismissal under Runnion v. Girl Scouts and cannot rely on extrinsic dock logs or Ticket #409 "
            "without Rule 12(d) conversion. Settlement resolves the lawsuit in ~38 days for ~$49,000 EV, clearing the 75-day bank refinancing deadline "
            "and preserving Heartland's $190,000/year recurring revenue."
        )
        session["initial_strategy"] = {
            "branch": "negotiate",
            "terms": terms,
            "rationale": rationale,
            "created_at": _now_iso(),
        }

        # Stage 5: Simulated Event
        session["simulated_event"] = trigger_simulated_event(
            "negotiate",
            {
                "settlement_cash": 35000.0,
                "storage_credits": 20000.0,
                "opp_settlement_prob": 0.72,
                "terms": terms,
                "rationale": rationale,
            },
        )

        # Stage 6: Reflection & 100-Point Evaluation
        rev_rationale = (
            "Persist in the structured settlement strategy. Heartland's counter-terms ($42,500 cash + $25,000 storage credits, mutual release, "
            "confidentiality, and dismissal with prejudice in 38 days) confirm our Stage 2 EV model and Stage 3 opponent analysis. "
            "This keeps Lakeview well ahead of the 75-day Midwest Business Bank refinancing deadline, avoids exposing Ticket #409 in discovery, "
            "and preserves the $190k/yr Heartland relationship."
        )
        session["revision"] = {
            "action": "persist",
            "pivoted": False,
            "rationale": rev_rationale,
            "updated_at": _now_iso(),
        }
        session["rubric_evaluation"] = self._heuristic_strategic_evaluation(session)
        session["sim_stage"] = 6
        self.save_session(session)
        return self.serialize_session(session)

