# BugLens AI

Intelligent Bug Report Duplicate Detection using Natural Language Processing and Sequence Models.

## Project Overview

BugLens AI helps QA engineers identify potentially duplicate bug reports by comparing new reports with historical issues using NLP techniques.

The system provides similarity scores, ranked candidates, shared terms, and links to original bug reports to support manual QA review.

## NLP Techniques

- Text Cleaning and Normalization
- Tokenization
- Stop Words Removal
- Lemmatization and Stemming
- One-Hot Encoding and Co-occurrence Matrix examples
- Bag of Words
- N-grams
- TF-IDF
- Cosine Similarity
- Word2Vec (CBOW and Skip-gram)
- Average Word Embeddings
- Sequence Tokenization and Padding
- RNN
- LSTM
- GRU

## Dataset

The project uses the Mozilla Thunderbird dataset from BugHub.

- Total bug reports: 32,551
- Training reports: 22,134
- Validation reports: 3,906
- Testing reports: 6,511

Source: https://github.com/logpai/bughub

The original dataset and generated model artifacts are downloaded or rebuilt locally and are not included in this repository.

The source provides the dataset for research purposes. No explicit redistribution license has been verified, so the raw reports are not redistributed by this project.

## System Architecture

Input Bug Report
→ Text Preprocessing
→ Text Representation
→ Similarity Scoring or Sequence Model
→ Duplicate Suggestions
→ Manual QA Review

## Technologies

- Python
- Pandas and NumPy
- NLTK
- Scikit-learn
- Gensim
- TensorFlow and Keras
- Matplotlib and Seaborn
- Jupyter Notebook
- Streamlit

## Project Structure

| Directory / File | Description |
|---|---|
| notebooks/ | NLP implementation and experiments |
| buglens/ | Reusable NLP pipeline |
| app.py | Streamlit application |
| tests/ | Automated tests |
| docs/ | Documentation and evaluation results |
| run_pipeline.py | Data preparation, training and evaluation |
| requirements.txt | Required Python libraries |
| setup_nltk.py | NLTK resource setup |

## Notebooks

1. Data Exploration
2. Text Preprocessing
3. Text Representation
4. Word2Vec
5. Tokenization, Padding and Pairs
6. Sequence Models
7. Model Evaluation

## Installation and Running

Python 3.12 or 3.13, 64-bit, is recommended.

Clone the repository:

```powershell
git clone https://github.com/Aliaa-saad/BugLens-AI.git
cd BugLens-AI
```

Create and activate the virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies and prepare NLTK resources:

```powershell
python -m pip install -r requirements.txt
python setup_nltk.py
```

Prepare the dataset, train the models and evaluate them:

```powershell
python run_pipeline.py
```

Launch the application:

```powershell
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

After successful training, only the Streamlit command
is required for subsequent launches.

## Evaluation Results

Measured results from the Windows full experiment:

| Model | Test F1-score |
|---|---:|
| BoW | 0.6838 |
| TF-IDF | 0.7232 |
| CBOW | 0.6669 |
| Skip-gram | 0.6659 |
| RNN | 0.6661 |
| LSTM | 0.6650 |
| GRU | 0.6663 |

TF-IDF was selected based on validation F1-score.

- Test Accuracy: 66.29%
- Test Precision: 61.35%
- Test Recall: 88.08%
- Test F1-score: 72.32%

All methods were evaluated on the same sampled test pairs.
Model selection and decision thresholds were determined
using validation data.

The sequence models showed limited discrimination.
High recall alone does not indicate reliable duplicate detection.

Detailed metrics and plots are available in `docs/windows_run/`.

## Testing

```powershell
python -m unittest discover -s tests -v
python tests/smoke_app.py
```

Verified on Windows:

- All 11 unit tests passed.
- Engine integration tests passed.
- All Streamlit pages passed.

## Application Features

- Find similar historical bug reports.
- Compare two bug reports.
- Select between seven NLP scoring methods.
- View model evaluation metrics.
- Review original issue references.
- Handle empty and unsupported inputs.

## Limitations

- The dataset contains English Thunderbird reports only.
- Negative labels are sampled and may contain unrecorded duplicates.
- Historical query splits are chronological, not cluster-independent.
- Similar reports may have different underlying root causes.
- Long sequences are truncated.
- TF-IDF candidate retrieval can miss semantic matches.
- Similarity scores are not calibrated probabilities.
- Final duplicate decisions require human review.

## Project Scope

This academic project focuses on NLP fundamentals,
text representation, word embeddings and sequence models.

Transformers, RAG, LLMs and AI agents are outside the
agreed implementation scope.