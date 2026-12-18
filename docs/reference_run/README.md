# Verified full reference experiment

These are real aggregate outputs from a complete run of the included pipeline with the pinned original dataset, on a Linux CPU (Python 3.12.16, PyTorch 2.16.0+cpu, pandas 2.2.3, scikit-learn 1.8.0, Gensim 4.4.0, Streamlit 1.68.0). Full training/evaluation took about 195 seconds in that environment; Windows CPU performance can differ. Local results may vary by library version and numerical execution. Generated results on your machine appear in `results/`. This folder contains reference results only, not weights, raw data or report text.

Train/validation/test samples: 8,000 / 1,600 / 2,400 pairs (balanced sampled labels). Training used 4 epochs per RNN/LSTM/GRU. Thresholds and default model are selected only by validation F1. TF-IDF selected by validation (F1 0.746); held-out F1 0.734, precision 0.612, recall 0.918, false-merge rate 0.583 on sampled assumed-negative pairs. This is not suitable for automatic duplicate closure.

| Model | Held-out F1 | ROC-AUC |
|---|---:|---:|
| BoW | 0.702 | 0.594 |
| TF-IDF | 0.734 | 0.550 |
| CBOW | 0.668 | 0.630 |
| Skip-gram | 0.663 | 0.653 |
| RNN | 0.661 | 0.490 |
| LSTM | 0.666 | 0.555 |
| GRU | 0.675 | 0.594 |

## Interpretation
The lexical default beat the three sequence classifiers on F1 for this experiment; Skip-gram had a higher ROC-AUC than the default. GRU had the strongest F1 of the three sequence models but still lost to TF-IDF. This is not a claim that one architecture is universally better. The high false-merge rates mean results are only review suggestions. F1 can be deceptively high when a balanced pair classifier predicts most pairs positive; inspect ROC-AUC, precision and confusion matrices as well.

The 30-candidate TF-IDF shortlist averaged 0.354 known-target recall over 300 eligible held-out queries. TF-IDF Recall@5 was 0.194; models cannot recover targets absent from the shortlist. Benchmark ranking has a fixed top-k, including zero-score ties if needed; live search excludes zero-overlap candidates and abstains if none remain.

## Qualitative error analysis
- **Assumed false positive**: issues #606815 and #574161, TF-IDF score approximately 0.980; both describe crashing when clicking mail-related navigation. Shared technical words can mask different triggers. They are not in the benchmark's known duplicate group; they could also be an unrecorded duplicate, so human inspection is required.
- **Assumed false positive**: #752085 and #752083, score approximately 0.971; both concern missing local folders/messages. One mentions a path-limit condition; very similar symptoms are insufficient to prove identical root causes.
- **False negative**: #740257 and #688941, score 0.000; titles are very short and generic. Missing technical context limits meaningful lexical retrieval. Ask the reporter for steps, observed behavior and error details.
- **False negative**: #702573 and #701005, score 0.000; one describes toolbar customization while the other is framed as a test-failure message. Different technical wording may defeat lexical retrieval.

These examples are illustrative, not a manual relabeling of the benchmark. Future work would use a separately held-out dataset or a new untouched test partition, more robust candidate generation, and better verified negative labels. No such optional methods were used in the delivered scope.
