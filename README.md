# BugLens AI — Section-aligned NLP edition (Keras)

Duplicate bug detection for English Mozilla Thunderbird reports. The project follows the course concepts and the APIs in the supplied **Sentiment_Analysis(8).ipynb** section: NLTK word_tokenize, stopwords and WordNetLemmatizer; Scikit-learn TF-IDF and evaluation metrics; TensorFlow/Keras Tokenizer, pad_sequences, Sequential, Embedding, recurrent layers and Dense. Word2Vec uses Gensim as in the embeddings lecture. The application remains Streamlit.

This is an adaptation to duplicate bugs, not a line-for-line copy of sentiment classification. Pair creation, a separator token, source evidence and historical retrieval are required by our task. The recurrent networks are standard single-input Sequential binary classifiers, not Siamese/Transformer models.

## Upgrade the existing Windows repository safely

1. Stop the previous Streamlit app (Ctrl+C).
2. Backup or commit the working PyTorch code. If desired, rename the existing `notebooks` folder to `notebooks_pytorch_backup` before extracting to avoid duplicate names.
3. Extract this ZIP **directly into your existing BugLens-AI directory**, replacing files when prompted. Do not replace or delete `.git`, `.venv`, or `data/raw`. The archive contains no raw dataset, model weights, or generated data.
4. In the VS Code terminal at the repository root, run:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python setup_nltk.py
python run_pipeline.py
python -m streamlit run app.py
```

Wait for **Pipeline complete** before the Streamlit command. TensorFlow 2.20.0 and Keras 3.11.3 are pinned; a Windows CPython 3.13 x64 wheel was verified. The actual full run was tested on Linux Python 3.12 using tensorflow-cpu 2.20.0; Windows has not been executed here. Python x64 is required. Internet is needed for dependency installation and NLTK resources. The original 3 CSVs are verified and reused if already downloaded. CPU is sufficient; there is no API key required.

The old PyTorch artifacts are never reused by the new app. New files are under `data/processed/keras`, `models/keras`, `results/keras`; old files in the parent folders remain. A completed Keras run writes its own ready marker. If training stops midway, the app asks you to rebuild. After a successful run, launch only Streamlit next time. Stop with Ctrl+C.

Optional independent checks:
```powershell
python -m unittest discover -s tests -v
python tests/smoke_app.py
```
The smoke-app test requires completed training.

## Open these notebooks in the discussion

| Notebook | Course concept |
|---|---|
| 01_data_exploration | Dataset, profiling, original labels |
| 02_text_preprocessing | NLTK normalization, word_tokenize, stopwords, WordNetLemmatizer; stemming example |
| 03_text_representation | One-hot, count/occurrence, BoW, co-occurrence, n-grams, TF-IDF, cosine |
| 04_word2vec | Gensim CBOW/Skip-gram, window, negative sampling, mean report vector |
| 05_tokenization_padding_pairs | Keras Tokenizer, word IDs, OOV, pad_sequences; project-specific binary pair preparation |
| 06_sequence_models | Keras Sequential, Embedding, SimpleRNN/LSTM/GRU, Dense, sigmoid, Adam, loss, model.fit |
| 07_evaluation | Classification metrics, validation threshold, held-out evaluation, confusion matrix, ranking and limitations |

All core code is shown directly inside these notebooks. `buglens/` contains the equivalent reusable implementation for the CLI and Streamlit; don't change one copy independently. Each notebook includes working examples and outputs captured from a verified full reference run, which may differ from your local results. If you already ran the CLI, Run All loads your corresponding local trained artifacts and prints your real outputs (no redundant model fitting). To retrain from notebooks, use `REBUILD=True` in a stage if needed and run the later notebooks in sequence, or use the simpler full CLI. The CLI also downloads CSVs if necessary, but Notebook 01 generates the EDA figures.

## Data and evaluation

Source [BugHub / Thunderbird](https://github.com/logpai/bughub/tree/a8ebc1ebaa7dda706160e8b62a12ced29948769c/Thunderbird), pinned revision `a8ebc1ebaa7dda706160e8b62a12ced29948769c`. Three original CSVs (32,551 reports, 26,040 original training and 6,511 original test queries) are kept local. Reserve the newest 3,906 original training queries for validation and fit on 22,134. Vocabulary and model training exclude validation/test queries. Earlier historical reports can be candidates for subsequent query partitions; this is chronological **query-held-out**, not cluster-independent or cross-product generalization.

- Positive pair: recorded earlier duplicate. Negative: earlier candidate outside known duplicate group, assumed (not human-confirmed) nonduplicate. Alternate hard lexical and random negatives. One positive/negative per sampled eligible query: up to 4,000 train, 800 validation, 1,200 test queries. All methods share the exact same pairs.
- TF-IDF and BoW are train-only fitted. CBOW and Skip-gram Word2Vec are trained on fit text using context prediction, and mean report embeddings provide two cosine baselines.
- Keras Tokenizer learns only from fit text. Each report contributes at most 59 ordered tokens; sort the two token lists deterministically to make pair order invariant, insert separator, pad to 120. 0 is padding; 1 is unknown. The recurrent models use trainable 64-dimensional Embedding, RNN/LSTM/GRU with 32 hidden units, Dense sigmoid output, binary crossentropy, Adam and 3 epochs. Choose the checkpoint by validation loss. These are ordinary Sequential classifiers, with no external pre-trained network.
- Select thresholds and default method by validation F1 before evaluating test pairs. Compare accuracy, precision, recall, F1, ROC-AUC, AP, false-merge rate, confusion matrices and error cases. Retrieval: compare Recall@1/5/10 and MRR for up to 300 eligible held-out queries on a shared 30-candidate TF-IDF shortlist. The app uses positive-overlap candidates only and can abstain.

The selected primary representation method is self-supervised Word2Vec (context prediction); supervised RNN/LSTM/GRU are the sequence models. The handout's examples include other primary methods, but the project owner reported TA approval to stop at sequence models. No Transformers, RAG, fine-tuning, agents or LLM applications are used.

## Output and demo

`results/keras/` includes data summary, training history, pair/ranking metrics, error IDs, confusion matrices, comparison and learning curves. `models/keras/` includes actual Keras weights, vectorizers, tokenizer and Word2Vec results. `docs/REQUIREMENTS.md` maps the handout; `docs/DEMO_GUIDE.md` is an Egyptian-Arabic discussion guide. `docs/keras_reference_run/` contains aggregate measured results, not substitutes for local model training.

Streamlit: Find duplicates → compare two reports → Evaluation → Project guide. Load a historical example and inspect source IDs and shared normalized words. For a difficult case compare "login succeeds" vs "login fails"; for fallback enter an empty/unrecognized report. A QA reviewer decides; BugLens never auto-merges or closes reports.

## Limitations and responsible use

The corpus is English, old and single-product; source duplicate labels may be incomplete, sampled pair prevalence differs from deployment, sequence inputs are truncated and the lexical shortlist can miss semantic matches. A neural model isn't guaranteed to improve F1. Scores are not calibrated probabilities and shared terms are evidence, not model feature attribution. A wrong match can have a different root cause; manual review is necessary. Best-effort redaction masks emails/URLs/direct bug IDs and some paths. Raw/processed source text and trained artifacts remain local; inspect source permissions and privacy before sharing. Git ignores data, models, results and environments. Only source code, notebooks (no raw report outputs), docs and aggregate results belong in Git.
