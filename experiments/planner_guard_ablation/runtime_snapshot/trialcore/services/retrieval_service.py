from __future__ import annotations

import json
import os
from collections import OrderedDict

import faiss
import numpy as np
import torch
import tqdm
from nltk import word_tokenize
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoTokenizer

from trialcore.utils.logging_utils import log_step
from trialcore.utils.result_utils import infer_retrieval_confidence


def _pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _normalize_conditions(conditions) -> list[str]:
    if not isinstance(conditions, list):
        return []
    out = []
    seen = set()
    for c in conditions:
        text = str(c).strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def _dedup_keep_order(items: list[str]) -> list[str]:
    return list(OrderedDict.fromkeys(items))


class RetrievalService:
    def __init__(
        self,
        corpus: str,
        article_model_path: str | None = None,
        query_model_path: str | None = None,
        verbose: bool = True,
    ):
        self.corpus = corpus
        self.article_model_path = article_model_path or os.getenv(
            "TRIALCORE_MEDCPT_ARTICLE_MODEL", "ncbi/MedCPT-Article-Encoder"
        )
        self.query_model_path = query_model_path or os.getenv(
            "TRIALCORE_MEDCPT_QUERY_MODEL", "ncbi/MedCPT-Query-Encoder"
        )
        self.verbose = verbose
        self.device = _pick_device()

        log_step("retrieval-init", f"start init for corpus={corpus}", self.verbose)
        self.corpus_records = self._load_corpus_records()
        self.corpus_record_map = {entry["_id"]: entry for entry in self.corpus_records if "_id" in entry}
        self.trial_info_map = self._load_trial_info_map()
        self.bm25, self.bm25_nctids = self._get_bm25_corpus_index()
        self.medcpt_index, self.medcpt_nctids = self._get_medcpt_corpus_index()
        self.query_model = AutoModel.from_pretrained(self.query_model_path).to(self.device)
        self.query_tokenizer = AutoTokenizer.from_pretrained(self.query_model_path)

    def _load_corpus_records(self):
        records = []
        import os
        file_to_open = f"dataset/{self.corpus}/corpus.jsonl"
        # Using os.path.abspath to resolve the relative path from the current working directory
        absolute_path_attempt = os.path.abspath(file_to_open)
        print(f"Debug: Current Working Directory (from os.getcwd()): {os.getcwd()}")
        print(f"Debug: File to open (relative path in code): {file_to_open}")
        print(f"Debug: Absolute path attempt (using os.path.abspath): {absolute_path_attempt}")
        with open(absolute_path_attempt, "r", encoding="utf-8") as f:
            for line in f:
                records.append(json.loads(line))
        return records

    def _load_trial_info_map(self):
        path = "dataset/trial_info.json"
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _get_bm25_corpus_index(self):
        corpus_path = f"retrieval_index/bm25_corpus_{self.corpus}.json"
        if os.path.exists(corpus_path):
            with open(corpus_path, "r", encoding="utf-8") as f:
                corpus_data = json.load(f)
            tokenized_corpus = corpus_data["tokenized_corpus"]
            corpus_nctids = corpus_data["corpus_nctids"]
        else:
            tokenized_corpus = []
            corpus_nctids = []
            for i, entry in enumerate(self.corpus_records):
                corpus_nctids.append(entry["_id"])
                title = entry.get("title", "")
                text = entry.get("text", "")
                diseases_list = entry.get("metadata", {}).get("diseases_list", [])
                tokens = word_tokenize(title.lower()) * 3
                for disease in diseases_list:
                    tokens += word_tokenize(disease.lower()) * 2
                tokens += word_tokenize(text.lower())
                tokenized_corpus.append(tokens)
                if i % 1000 == 0:
                    log_step("retrieval-init", f"bm25 tokenized docs {i}/{len(self.corpus_records)}", self.verbose)
            os.makedirs(os.path.dirname(corpus_path), exist_ok=True)
            with open(corpus_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"tokenized_corpus": tokenized_corpus, "corpus_nctids": corpus_nctids},
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
        return BM25Okapi(tokenized_corpus), corpus_nctids

    def _get_medcpt_corpus_index(self):
        corpus_path = f"retrieval_index/{self.corpus}_embeds.npy"
        nctids_path = f"retrieval_index/{self.corpus}_nctids.json"
        if os.path.exists(corpus_path) and os.path.exists(nctids_path):
            embeds = np.load(corpus_path)
            with open(nctids_path, "r", encoding="utf-8") as f:
                corpus_nctids = json.load(f)
        else:
            embeds = []
            corpus_nctids = []
            model = AutoModel.from_pretrained(self.article_model_path).to(self.device)
            tokenizer = AutoTokenizer.from_pretrained(self.article_model_path)
            for i, entry in enumerate(tqdm.tqdm(self.corpus_records)):
                corpus_nctids.append(entry["_id"])
                title = entry.get("title", "")
                text = entry.get("text", "")
                with torch.no_grad():
                    encoded = tokenizer(
                        [[title, text]],
                        truncation=True,
                        padding=True,
                        return_tensors="pt",
                        max_length=512,
                    ).to(self.device)
                    embed = model(**encoded).last_hidden_state[:, 0, :]
                    embeds.append(embed[0].cpu().numpy())
                if i % 500 == 0:
                    log_step("retrieval-init", f"encoded corpus docs {i}/{len(self.corpus_records)}", self.verbose)
            embeds = np.array(embeds, dtype=np.float32)
            os.makedirs(os.path.dirname(corpus_path), exist_ok=True)
            np.save(corpus_path, embeds)
            with open(nctids_path, "w", encoding="utf-8") as f:
                json.dump(corpus_nctids, f, indent=2, ensure_ascii=False)

        dim = int(embeds.shape[1]) if len(embeds.shape) == 2 else 768
        index = faiss.IndexFlatIP(dim)
        index.add(embeds.astype(np.float32))
        return index, corpus_nctids

    def _build_trial_record(self, tid: str) -> dict:
        record = {}
        if tid in self.trial_info_map and isinstance(self.trial_info_map[tid], dict):
            record.update(self.trial_info_map[tid])

        corpus_entry = self.corpus_record_map.get(tid, {})
        metadata = corpus_entry.get("metadata", {}) if isinstance(corpus_entry, dict) else {}

        if "title" not in record and corpus_entry.get("title"):
            record["title"] = corpus_entry["title"]
        if "brief_title" not in record and corpus_entry.get("title"):
            record["brief_title"] = corpus_entry["title"]
        if "summary" not in record and corpus_entry.get("text"):
            record["summary"] = corpus_entry["text"]
        if "brief_summary" not in record and corpus_entry.get("text"):
            record["brief_summary"] = corpus_entry["text"]
        if "diseases_list" not in record and metadata.get("diseases_list"):
            record["diseases_list"] = metadata.get("diseases_list")
        if "drugs_list" not in record and metadata.get("drugs_list"):
            record["drugs_list"] = metadata.get("drugs_list")

        record["NCTID"] = tid
        record["__has_full_criteria"] = bool(record.get("inclusion_criteria") or record.get("exclusion_criteria"))
        return record

    def retrieve_for_patient(
        self,
        conditions,
        top_n: int = 10,         # downstream shortlist
        eval_top_n: int = 500,   # retrieval evaluation depth
        k: int = 20,
        bm25_wt: int = 1,
        medcpt_wt: int = 1,
        search_depth: int | None = None,
    ):
        log_step("retrieval", "start", self.verbose)

        conditions = _normalize_conditions(conditions)
        if not conditions:
            log_step("retrieval", "empty conditions -> no retrieval", self.verbose)
            return {
                "trial_ids": [],
                "candidate_trial_ids": [],
                "scores": {},
                "trial_records": [],
                "diagnostics": {
                    "query_count": 0,
                    "search_depth": 0,
                    "missing_trial_info_count": 0,
                    "empty_conditions": True,
                },
            }

        top_n = max(1, int(top_n))
        eval_top_n = max(top_n, int(eval_top_n))
        k = max(1, int(k))

        if search_depth is None:
            search_depth = min(max(eval_top_n, 1000), len(self.corpus_records))
        else:
            search_depth = min(max(1, int(search_depth)), len(self.corpus_records))

        bm25_condition_top_nctids = []
        for condition in conditions:
            tokens = word_tokenize(condition.lower())
            bm25_condition_top_nctids.append(self.bm25.get_top_n(tokens, self.bm25_nctids, n=search_depth))

        with torch.no_grad():
            encoded = self.query_tokenizer(
                conditions,
                truncation=True,
                padding=True,
                return_tensors="pt",
                max_length=256,
            ).to(self.device)
            embeds = self.query_model(**encoded).last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)

        _, inds = self.medcpt_index.search(embeds, k=search_depth)
        medcpt_condition_top_nctids = []
        for ind_list in inds:
            medcpt_condition_top_nctids.append([self.medcpt_nctids[ind] for ind in ind_list])

        nctid2score = {}
        for condition_idx, (bm25_top_nctids, medcpt_top_nctids) in enumerate(
            zip(bm25_condition_top_nctids, medcpt_condition_top_nctids)
        ):
            if bm25_wt > 0:
                for rank, nctid in enumerate(bm25_top_nctids):
                    nctid2score[nctid] = nctid2score.get(nctid, 0.0) + bm25_wt * (1.0 / (rank + k)) * (
                        1.0 / (condition_idx + 1)
                    )
            if medcpt_wt > 0:
                for rank, nctid in enumerate(medcpt_top_nctids):
                    nctid2score[nctid] = nctid2score.get(nctid, 0.0) + medcpt_wt * (1.0 / (rank + k)) * (
                        1.0 / (condition_idx + 1)
                    )

        sorted_nctid2score = sorted(nctid2score.items(), key=lambda x: -x[1])[:eval_top_n]
        eval_trial_ids = [nctid for nctid, _ in sorted_nctid2score]
        eval_trial_ids = _dedup_keep_order(eval_trial_ids)

        candidate_trial_ids = eval_trial_ids[:top_n]
        scores = {nctid: float(score) for nctid, score in sorted_nctid2score}

        trial_records = []
        missing_trial_info_count = 0
        for tid in candidate_trial_ids:
            record = self._build_trial_record(tid)
            if not record.get("__has_full_criteria", False):
                missing_trial_info_count += 1
            trial_records.append(record)

        log_step(
            "retrieval",
            (
                f"done query_count={len(conditions)} "
                f"search_depth={search_depth} "
                f"eval_returned={len(eval_trial_ids)} "
                f"candidate_returned={len(candidate_trial_ids)} "
                f"missing_trial_info_count={missing_trial_info_count}"
            ),
            self.verbose,
        )

        return {
            "trial_ids": eval_trial_ids,                   # for evaluator / retrieval metrics
            "candidate_trial_ids": candidate_trial_ids,   # for downstream modules
            "scores": scores,
            "trial_records": trial_records,               # only shortlist records to keep compute down
            "diagnostics": {
                "query_count": len(conditions),
                "search_depth": search_depth,
                "missing_trial_info_count": missing_trial_info_count,
                "empty_conditions": False,
            },
        }


def summarize_retrieval_result(result: dict, top_n: int, eval_top_n: int | None = None) -> dict:
    eval_ids = list(result.get("trial_ids", []))
    candidate_ids = list(result.get("candidate_trial_ids", [])) or eval_ids[:top_n]
    diagnostics = dict(result.get("diagnostics", {}))

    return {
        "retrieved_trial_ids": eval_ids,               # retrieval evaluation uses this
        "candidate_trial_ids": candidate_ids,         # downstream uses this
        "retrieved_trials": list(result.get("trial_records", [])),
        "retrieval_scores": dict(result.get("scores", {})),
        "retrieved_trial_count": len(candidate_ids),      # downstream count
        "retrieved_trial_count_eval": len(eval_ids),      # eval depth count
        "retrieval_confidence": infer_retrieval_confidence(len(candidate_ids), top_n),
        "coverage_score": 1.0 if candidate_ids else 0.0,
        "needs_query_rewrite": len(candidate_ids) == 0,
        "retrieval_diagnostics": {
            **diagnostics,
            "top_n": top_n,
            "eval_top_n": eval_top_n if eval_top_n is not None else len(eval_ids),
        },
    }
