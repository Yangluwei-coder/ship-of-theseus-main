# Style vs. Content Decay in Iterative AI Paraphrasing

CS 6120 (Natural Language Processing) final project, Northeastern University.

This project studies what happens to a text when it is paraphrased by AI again and again. Using the Ship of Theseus corpus, it measures whether a text's **style** disappears faster than its **content**, when its **original source identity** is lost, and whether each **paraphraser leaves its own fingerprint**.

## Research questions

| | Question |
|---|---|
| **RQ1** | Does stylistic similarity to the original (T0) decline faster than semantic similarity across successive rewrites T1, T2 and T3? |
| **RQ2** | When does a text lose its original source identity: immediately after the first rewrite, or gradually? |
| **RQ3** | Do ChatGPT, PaLM, Pegasus and DIPPER leave linguistic traces that identify the paraphraser? |

## Key results

- **RQ1: Style changes faster than content.** After normalizing each distance by the distance between unrelated texts, part-of-speech style moves 2–5× further from the original than SBERT content (ChatGPT at T3: 0.63 vs. 0.13). All 21 style–content gaps remain significant after Holm correction.
- **RQ2: Identity is lost mostly at the first rewrite.** A style-only source classifier falls from macro-F1 0.42 on originals to 0.16–0.40 after one rewrite; for ChatGPT, 94% of the total loss happens at T1. A weak signal remains at T3 for every paraphraser.
- **RQ3: Paraphraser fingerprints grow.** Paraphraser-family accuracy rises from 0.47 (T1) to 0.54 (T3), against a chance level of 0.25.
- **Error analysis:** rewrites are absorbed into the paraphraser's own model family. A classifier trained only on originals labels non-OpenAI texts as *OpenAI* 0.10 → 0.26 of the time after ChatGPT rewriting, and PaLM rewrites drift toward *PaLM* (0.12 → 0.24).
- **Cross-domain robustness:** training without a domain lowers source attribution by only 0.039 macro-F1 and paraphraser identification by 0.016 on average.
- **Semantic audit:** all 105 sampled DIPPER-high comparisons showed a major content change, although BERTScore stayed near 0.81.

## Dataset

The project uses the public [Ship of Theseus Paraphrased Corpus](https://github.com/tripto03/Ship_of_theseus_paraphrased_copus) (Tripto et al., ACL 2024):

- 7 domains: CMV, ELI5, SciGen, TLDR, WritingPrompts, XSum, Yelp
- 7 source categories: Human, OpenAI, PaLM, LLaMA, Tsinghua, BigScience, EleutherAI
- 7 paraphraser configurations: ChatGPT, PaLM, Pegasus (full, slight), DIPPER (default, low, high), each applied three times in succession

After the data audit, the analysis uses **16,659 clean originals** with all 22 versions (**366,498 texts**). Raw corpus files and large intermediate tables are **not** stored in this repository (see [Reproducing the results](#reproducing-the-results)).

## Repository structure

```
notebooks/
  01_data_audit.ipynb         Data audit, cleaning, and similarity baselines (BLEU, ROUGE, BERTScore, SBERT, POS)
  02_update2.ipynb            Style features, RQ1 normalization, RQ2 source attribution, RQ3 fingerprints,
                              identity trajectories, semantic audit
  03_final_analysis.ipynb     Final experiments: error analysis (confusion matrices, own-family absorption)
                              and leave-one-domain-out cross-domain tests
src/
  final_experiments.py        Command-line version of the final experiments, plus Holm multiple-comparison correction
data/metadata/                Sample manifests, coverage and cleaning summaries
experiments/                  Result tables (CSV) for every stage
  lexical_baseline_v1/        BLEU / ROUGE summaries
  bertscore_roberta_large_L17_v1/
  sbert_mpnet_384_v1/
  style_features_spacy_v1/
  update2/                    RQ1–RQ3, identity trajectories, semantic audit, grouped splits
  final/                      Error analysis, cross-domain and Holm-corrected results
figures/                      All figures (Update 1 at top level, update2/, final/)
```

## Environment

The analyses were run with **Python 3.13** and the pinned versions in `requirements-update2.txt` (spaCy 3.8.16 with `en_core_web_sm` 3.8.0). spaCy 3.8.16 does not support Python 3.15, so use Python 3.13. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv .venv313 --python 3.13
source .venv313/bin/activate
uv pip install -r requirements-update2.txt
uv pip install jupyter
```

Notebook 01 additionally needs the similarity packages:

```bash
uv pip install sacrebleu rouge-score bert-score torch sentence-transformers
```

## Reproducing the results

1. **Download the corpus** next to this repository (Git LFS is required for the CSV files):

   ```bash
   cd ..
   git lfs install
   git clone https://github.com/tripto03/Ship_of_theseus_paraphrased_copus.git
   ```

   The expected layout is:

   ```
   parent-folder/
     ship-of-theseus-main/                      (this repository)
     Ship_of_theseus_paraphrased_copus/
       paraphrased_datasets/*_paraphrased.csv
   ```

2. **Data audit and baselines:** run `notebooks/01_data_audit.ipynb`.

3. **Style features:** in `notebooks/02_update2.ipynb`, run the first two code cells to create
   `experiments/update2/style_features_full_clean_v1/full_style_features.csv` (about 40 minutes on a laptop CPU). The remaining cells reproduce the Update 2 analyses.

4. **Final experiments:** run `notebooks/03_final_analysis.ipynb` (about 1–2 minutes). Section 3 first reproduces the Update 2 results (T0 macro-F1 0.423; family accuracy 0.474 / 0.520 / 0.544) as a sanity check.

5. **Multiple-comparison correction** (uses only saved result tables, no raw data needed):

   ```bash
   python src/final_experiments.py --step holm
   ```

All random choices use seed 6120, and all splits are grouped by (domain, key) so that no version of a test document is seen during training.

## Method summary

- **Inputs to the classifiers:** 16 style features per text (13 part-of-speech proportions, mean sentence length, sentence-length coefficient of variation, mean dependency depth). Words, topic and raw length are not used.
- **Models:** multinomial logistic regression with standardized features; regularization chosen on the validation split.
- **Evaluation:** accuracy, macro-F1, row-normalized confusion matrices, group-bootstrap 95% intervals (2,000 resamples), Holm correction within each family of tests (approximate p-values derived from the intervals).

## Author

**Luwei Yang**, Northeastern University

## Acknowledgments

The project proposal, data audit and Update 1 baseline experiments were completed as a team project with Wenxuan Yang, Min Liu and Hang Liu. The project was continued individually from Update 2 onward. The dataset is by Tripto et al. (2024); please cite their paper when using it.
