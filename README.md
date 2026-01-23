Step of doing this project:

- Raw Text
  - ↓ tokenizer
- Tokens
  - ↓ build_vocabulary
- Word → Index map (vocab)
  - ↓ build_bow_matrix
- Word counts (BoW)
  - ↓ compute_tfidf
- Word importance (TF-IDF)
  - ↓ TruncatedSVD (optional)
- Word-combination features (components)
  - ↓ Classifier
- Model Training 
  - ↓ Evaluation metrics
- Predicted label
  
Testing : https://bowtfidfgit-ckyncefdkhy4nktt7hiuho.streamlit.app/
