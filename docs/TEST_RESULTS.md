# Validation performed for this delivery

- Original three CSVs verified against source SHA-256 checksums and expected counts (32,551 reports).
- Full pipeline run using genuine dataset: 8,000 train, 1,600 validation, 2,400 test pairs, 300 retrieval queries. The recurrent models were re-trained and evaluated using the pinned Keras 3.11.3 (TensorFlow CPU 2.20.0); the best checkpoint was saved for each model. Padding masking was explicitly checked for SimpleRNN, LSTM, GRU.
- 11/11 automated unit tests passed using the pinned Keras environment, including text preprocessing, historical eligibility, group avoidance, threshold, padding/OOV, symmetry and Keras training step.
- Engine and Streamlit automated AppTest passed with local trained artifacts: historical search (all seven methods), pair comparison (all seven methods), reverse-order score equality, weak input rejection, all four UI pages.
- Seven notebook cell sequences were executed with real artifacts via an IPython process; saved outputs are genuine reference outputs. The review path uses the completed full experiment's saved artifacts instead of re-training the same model again. The actual training code is visible, and matches the reusable CLI code. A live VS Code kernel on Windows was not tested.
- TensorFlow 2.20.0 Windows x64 CPython 3.13 wheel metadata resolved successfully. Actual training and UI tests were performed on Linux Python 3.12, not Windows.
- NLTK stopwords and WordNet are needed once. `python setup_nltk.py` installs them in a normal Internet-connected local environment. The test environment used the official NLTK data packages; no resources are bundled in the project ZIP.
