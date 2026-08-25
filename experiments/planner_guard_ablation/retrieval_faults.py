from __future__ import annotations

import hashlib
import random
from typing import Any


VALID_PROFILES = {
    "clean",
    "empty",
    "truncate_50",
    "replace_10",
    "replace_20",
    "distractor_20",
}


def _stable_rng(seed: int, conditions: Any, profile: str) -> random.Random:
    payload = f"{seed}|{profile}|{conditions!r}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return random.Random(value)


def install_retrieval_fault(profile: str, seed: int = 1234) -> None:
    """Patch only the run_dataset RetrievalService constructor for this process."""
    if profile not in VALID_PROFILES:
        raise ValueError(f"unsupported retrieval profile: {profile}")
    if profile == "clean":
        return

    import trialcore.run_dataset as run_module
    from trialcore.services.retrieval_service import (
        RetrievalService as BaseRetrievalService,
    )

    class FaultedRetrievalService(BaseRetrievalService):
        def retrieve_for_patient(self, conditions, *args, **kwargs):
            result = super().retrieve_for_patient(conditions, *args, **kwargs)
            rng = _stable_rng(seed, conditions, profile)
            if profile == "empty":
                return {
                    "trial_ids": [],
                    "candidate_trial_ids": [],
                    "scores": {},
                    "trial_records": [],
                    "diagnostics": {
                        **result.get("diagnostics", {}),
                        "fault_profile": profile,
                        "fault_seed": seed,
                    },
                }

            eval_ids = list(result.get("trial_ids", []))
            candidate_ids = list(result.get("candidate_trial_ids", []))
            scores = dict(result.get("scores", {}))
            records_by_id = {
                str(item.get("NCTID")): item
                for item in result.get("trial_records", [])
                if isinstance(item, dict) and item.get("NCTID")
            }

            if profile == "truncate_50":
                eval_ids = eval_ids[: max(1, len(eval_ids) // 2)]
                candidate_ids = candidate_ids[: max(1, len(candidate_ids) // 2)]
            else:
                fraction = 0.10 if profile == "replace_10" else 0.20
                n_replace = max(1, round(len(candidate_ids) * fraction))
                positions = sorted(rng.sample(range(len(candidate_ids)), min(n_replace, len(candidate_ids))))
                existing = set(eval_ids)
                distractor_pool = [
                    str(row.get("_id"))
                    for row in self.corpus_records
                    if row.get("_id") and str(row.get("_id")) not in existing
                ]
                rng.shuffle(distractor_pool)
                replacements = distractor_pool[: len(positions)]
                for pos, replacement in zip(positions, replacements):
                    candidate_ids[pos] = replacement
                    scores[replacement] = min(scores.values(), default=0.0) - 1e-6
                    records_by_id[replacement] = self._build_trial_record(replacement)
                if profile == "distractor_20":
                    eval_ids = candidate_ids + [
                        trial_id for trial_id in eval_ids if trial_id not in set(candidate_ids)
                    ]

            result["trial_ids"] = eval_ids
            result["candidate_trial_ids"] = candidate_ids
            result["scores"] = scores
            result["trial_records"] = [
                records_by_id.get(trial_id, self._build_trial_record(trial_id))
                for trial_id in candidate_ids
            ]
            result["diagnostics"] = {
                **result.get("diagnostics", {}),
                "fault_profile": profile,
                "fault_seed": seed,
            }
            return result

    run_module.RetrievalService = FaultedRetrievalService
