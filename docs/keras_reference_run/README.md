# Measured Keras reference run

These files were generated using the actual pinned BugHub CSVs (32,551 reports), with full-size sampled experiments (8,000 training pairs, 1,600 validation pairs, 2,400 test pairs). Training and evaluation used Linux CPU, Python 3.12, TensorFlow CPU 2.20.0 and Keras 3.11.3. Every method was evaluated on the same held-out pairs; the selected application default is set by validation F1.

| Method | Test F1 | Test ROC-AUC |
|---|---:|---:|
| BoW | 0.6838 | 0.5918 |
| TF-IDF | 0.7290 | 0.5409 |
| CBOW | 0.6669 | 0.6360 |
| Skip-gram | 0.6659 | 0.6669 |
| RNN | 0.6661 | 0.5077 |
| LSTM | 0.6646 | 0.5279 |
| GRU | 0.6663 | 0.5020 |

TF-IDF was selected on validation; its test precision is 0.6095, recall 0.9067, and F1 0.7290. Skip-gram has a higher test ROC-AUC, but its validation F1 threshold predicts many positives. The same happens with the simple sequence models: high recall and approximately 50% precision on the balanced pair sample are **not good discrimination**. An all-positive predictor on a balanced sample has F1 around 0.667; therefore those F1 values alone do not justify a claim of good matching quality. This is a meaningful comparison: a simple lexical baseline is the better default for this experiment, and the user can try all three sequence models.

Retrieval is constrained by a 30-candidate TF-IDF shortlist. Its macro Recall ceiling is approximately 0.3723; TF-IDF Recall@5 on the 300 eligible queries is approximately 0.2027. The system is a research/academic QA suggestion tool, not reliable enough for automated merging.

## Error analysis (illustrative cases from the measured test run)
- Assumed false positive #752085 vs #752083: the descriptions concern missing mail folders, but one is more specific about path-length constraints. Strong overlapping symptoms can indicate related issues without proving identical root cause. Because the negative label is assumed, it might also be an unrecorded duplicate; a QA reviewer must check.
- Assumed false positive #606815 vs #574161: two reports concern crashes around mail navigation. Shared terminology can hide different triggers.
- False negative #736819 vs #735705: the known relation uses different wording for a resizing/edit-area symptom; lexical overlap is weak.
- False negative #740257 vs #688941: vague report titles provide little useful evidence. Request concrete reproduction steps and error details.

These are recorded-reference examples, not manually relabeled bugs. See `error_examples.csv` for issue IDs, scores and thresholds. Results may vary slightly across CPUs/dependency versions. Generated artifacts are not included; run the local training command.
