# Coverage — NLP Project Requirements (pages 1–5)

| Requirement | Implemented evidence |
|---|---|
| 01 Problem Definition & Scope | README: QA duplicate search and binary pair review, example inputs, outputs, limits |
| 02 Dataset & Evidence Foundation | Notebook 01: actual BugHub dataset, traceable IDs, verified checksum, missingness and token-length plots; independent chronological partitions and privacy discussion |
| 03 Text Processing & Representation | Notebook 02: NLTK word_tokenize, stopwords, WordNetLemmatizer; Notebook 03: BoW, n-grams, TF-IDF, cosine, one-hot/co-occurrence examples; Notebook 04: CBOW / Skip-gram; Notebook 05: Keras Tokenizer and pad_sequences |
| 04 System Design & Baselines | README and guide: input → processing → representation → score → ranked source evidence → manual review; four cosine baselines, three sequence classifiers, fixed split/seed/config |
| Primary approach | Word2Vec context prediction on training-only text (self-supervised objective), evaluated via mean-vector cosine. Sequence classification is supervised with Keras RNN/LSTM/GRU. TA-approved scope per owner; handout itself lists a set of possible approaches. |
| 05 Evaluation & Comparative Evidence | Notebook 07 and results/keras: validation selection, held-out precision/recall/F1, ROC-AUC, AP, false-merge rate, confusion matrices, Recall@K/MRR, error IDs and latency |
| 06 Reliability, Safety & Limitations | Input length and vocabulary checks, empty/no-match fallback, traceable source report IDs and best-effort redaction, UI and unit tests, human review; limitations of sampled negatives and single-product data |
| 07 Web / Mobile Application | Streamlit search, compare, evaluation, guide; backend runs real saved Keras models and lexical retrieval locally; no mockup-only demo |
| 08 Documentation & Final Submission | README, requirements.txt, setup_nltk.py, 7 notebooks with direct code, reusable Python modules, tests, demo guide, reference aggregate results, reproducible local training |

## Agreed technical scope

Covered: basics, dataset EDA, normalization/tokenization, stop words, lemmatization, BoW, N-grams, TF-IDF, cosine, Word2Vec CBOW/Skip-gram, sequence IDs and padding, RNN, LSTM, GRU, evaluation and Streamlit. One-hot, co-occurrence and stemming are **demonstrations**, not additional production models.

Not included: Transformers, RAG, LLM prompting, agents, external pretrained model fine-tuning (the owner reports that the TA approved stopping at sequence models). No API key or external backend needed. The project-specific historical pair creation and retrieval are additional data/evaluation logic, not techniques claimed to come from the sentiment analysis section.

The README documents local deployment; no public deployment URL is provided. Negatives are sampled assumed negatives, not manually verified. Metrics describe the sampled held-out pairs, not a guarantee for operational data.
