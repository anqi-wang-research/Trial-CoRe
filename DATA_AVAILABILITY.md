# Data Availability Statement

> **Submission note:** Replace the remaining archive placeholder below with a permanent public identifier before manuscript submission. The final manuscript should also cite each public dataset and the archived software/data record in its reference list.

The data underlying this article are derived exclusively from previously published, publicly available benchmark collections. The SIGIR 2016 patient-to-clinical-trial matching collection is available from the CSIRO Data Access Portal at <https://data.csiro.au/collection/csiro:17152>. The TREC Clinical Trials 2021 and 2022 topics and relevance judgments are available from the National Institute of Standards and Technology at <https://trec.nist.gov/data/trials2021.html> and <https://trec.nist.gov/data/trials2022.html>, respectively; the corresponding trial collections are available from the official TREC Clinical Trials track pages at <https://www.trec-cds.org/2021.html> and <https://www.trec-cds.org/2022.html>. The clinical-trial records used to construct the retrieval corpus originate from ClinicalTrials.gov (<https://clinicaltrials.gov/>). Preprocessed versions of the benchmark resources and trial metadata can also be obtained from the distribution described by the NCBI research repository at <https://github.com/ncbi-nlp/TrialGPT>. These third-party data are not redistributed with Trial CoRe; users should obtain them from the original providers and comply with the applicable terms of use.

No new patient-level clinical data were collected for this study. The study used only the patient descriptions supplied in the benchmark collections. No privately held or directly identifying health records are included in the software repository or in the planned research-artifact archive.

The Trial CoRe source code, strict evaluation implementation, experiment scripts, configuration templates, and instructions needed to reproduce the analyses are available under the MIT License at <https://github.com/Wanganqi77777/Trial-CoRe>. The non-identifying derived artifacts underlying the reported tables and figures—including ranked trial lists, evaluation summaries, run configurations, random seeds where applicable, and software-version metadata—will be deposited in a DOI-issuing public repository at **[ZENODO OR OTHER ARCHIVE DOI/URL]** no later than publication. Large third-party model weights are not redistributed; the exact model identifiers or revisions and inference settings used in each experiment will be reported in the manuscript and archived run metadata.

## Items to complete before submission

- Archive the final non-identifying result artifacts and tagged source release in Zenodo or another DOI-issuing repository.
- Replace `[ZENODO OR OTHER ARCHIVE DOI/URL]` with the reserved or final DOI.
- Add formal dataset and software citations to the manuscript reference list using Bioinformatics/OUP data-citation formatting.
- Verify that the archived metrics were generated with the same qrels, fixed candidate pool, evaluation code, and model revisions reported in the manuscript.
