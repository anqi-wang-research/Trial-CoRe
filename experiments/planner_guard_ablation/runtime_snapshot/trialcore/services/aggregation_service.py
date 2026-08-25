import json
import os
try:
    from nltk.tokenize import sent_tokenize
except ImportError:
    def sent_tokenize(text):
        return [s.strip() for s in text.replace("?", ".").replace("!", ".").split(".") if s.strip()]

from trialcore.utils.logging_utils import log_step
from trialcore.planner.llm_client import call_llm
from trialcore.services.aggregation_strategies import (
    aggregate_trial,
    decisions_from_matching,
)

def format_patient_text_for_aggregation(patient_text: str):
    sents = sent_tokenize(patient_text)
    sents.append(
        "The patient will provide informed consent, and will comply with the trial protocol without any practical issues."
    )
    sents = [f"{idx}. {sent}" for idx, sent in enumerate(sents)]
    return "\n".join(sents)

def convert_criteria_pred_to_string(prediction: dict, trial_info: dict) -> str:
    """Preserve the reference aggregation prompt and response parsing."""
    output = ""
    for inc_exc in ["inclusion", "exclusion"]:
        criteria_text = trial_info.get(inc_exc + "_criteria", "") or ""
        criteria_list = [c.strip() for c in criteria_text.split("\n\n") if c.strip()]
        
        idx2criterion = {}
        curr_idx = 0
        for criterion in criteria_list:
            if "inclusion criteria" in criterion.lower() or "exclusion criteria" in criterion.lower():
                continue
            if len(criterion) < 5:
                continue
            idx2criterion[str(curr_idx)] = criterion
            curr_idx += 1

        pred_items = prediction.get(inc_exc, {})
        if not isinstance(pred_items, dict):
            continue

        for idx, (criterion_idx, preds) in enumerate(pred_items.items()):
            if criterion_idx not in idx2criterion:
                continue
            criterion = idx2criterion[criterion_idx]
            if len(preds) != 3:
                continue
            output += f"{inc_exc} criterion {idx}: {criterion}\n"
            output += f"\tPatient relevance: {preds[0]}\n"
            if preds[1]:
                output += f"\tEvident sentences: {preds[1]}\n"
            output += f"\tPatient eligibility: {preds[2]}\n"
    return output

def build_aggregation_prompts(patient: str, prediction: dict, trial_info: dict):
    """Preserve the reference prompt strings."""
    trial_str = f"Title: {trial_info.get('brief_title', trial_info.get('title', 'N/A'))}\n"
    trial_str += f"Target conditions: {', '.join(trial_info.get('diseases_list', []))}\n"
    trial_str += f"Summary: {trial_info.get('brief_summary', trial_info.get('summary', 'N/A'))}"

    pred_str = convert_criteria_pred_to_string(prediction, trial_info)

    system_prompt = (
        "You are a helpful assistant for clinical trial recruitment. You will be given a patient note, "
        "a clinical trial, and the patient eligibility predictions for each criterion.\n"
        "Your task is to output two scores, a relevance score (R) and an eligibility score (E), "
        "between the patient and the clinical trial.\n"
        "First explain the consideration for determining patient-trial relevance. Predict the relevance score R (0~100), "
        "which represents the overall relevance between the patient and the clinical trial. R=0 denotes the patient is "
        "totally irrelevant to the clinical trial, and R=100 denotes the patient is exactly relevant to the clinical trial.\n"
        "Then explain the consideration for determining patient-trial eligibility. Predict the eligibility score E (-R~R), "
        "which represents the patient's eligibility to the clinical trial. Note that -R <= E <= R (the absolute value of "
        "eligibility cannot be higher than the relevance), where E=-R denotes that the patient is ineligible "
        "(not included by any inclusion criteria, or excluded by all exclusion criteria), E=R denotes that the patient is "
        "eligible (included by all inclusion criteria, and not excluded by any exclusion criteria), E=0 denotes the "
        "patient is neutral (i.e., no relevant information for all inclusion and exclusion criteria).\n"
        'Please output a JSON dict formatted as Dict{"relevance_explanation": Str, "relevance_score_R": Float, "eligibility_explanation": Str, "eligibility_score_E": Float}.'
    )

    user_prompt = (
        f"Here is the patient note:\n{patient}\n\n"
        f"Here is the clinical trial description:\n{trial_str}\n\n"
        f"Here are the criterion-level eligibility prediction:\n{pred_str}\n\n"
        "Plain JSON output:"
    )
    return system_prompt, user_prompt

def aggregate_for_patient(
    patient_text: str,
    matching_results: dict,
    retrieved_trials: list,
    model_name: str,
    verbose: bool = False,
):
    log_step("aggregation", "start", verbose)
    strategy = os.getenv("TRIALCORE_AGGREGATION_STRATEGY", "llm_direct_trial_score").strip().lower()
    if strategy != "llm_direct_trial_score":
        aggregation_results = {}
        for trial_id, trial_matching_result in matching_results.items():
            decisions = decisions_from_matching(trial_matching_result)
            aggregation_results[trial_id] = aggregate_trial(
                trial_id=trial_id,
                decisions=decisions,
                strategy=strategy,
            ).to_dict()
        return aggregation_results

    formatted_patient = format_patient_text_for_aggregation(patient_text)
    trial_map = {t.get("NCTID"): t for t in retrieved_trials if t.get("NCTID")}

    aggregation_results = {}
    for trial_id, trial_matching_result in matching_results.items():
        if trial_id not in trial_map:
            continue
        
        trial_info = trial_map[trial_id]
        try:
            sys_p, user_p = build_aggregation_prompts(formatted_patient, trial_matching_result, trial_info)
            raw_res = call_llm(sys_p, user_p, model_name=model_name, temperature=0)
            
            # Clean and parse JSON
            res_str = raw_res.strip().strip("`").strip("json").strip()
            result = json.loads(res_str)
            aggregation_results[trial_id] = result
        except Exception as e:
            aggregation_results[trial_id] = {"aggregation_error": True, "message": str(e), "trial_id": trial_id}
            
    return aggregation_results



def summarize_aggregation_result(result: dict) -> dict:
    result = result if isinstance(result, dict) else {}
    human_review_required = any(bool(v.get("aggregation_error")) for v in result.values() if isinstance(v, dict))
    return {
        "aggregation_results": result,
        "final_recommendation_ready": bool(result) and not human_review_required,
        "trace_complete": bool(result),
        "output_schema_valid": isinstance(result, dict),
        "human_review_required": human_review_required,
    }
