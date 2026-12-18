"""BoW, TF-IDF, Gensim Word2Vec and the Keras Tokenizer from the sections."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import numpy as np
import joblib
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from tensorflow.keras.preprocessing.text import Tokenizer, tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences
from .config import Config, ROOT, paths
from .text import sequence_words, text_fields, lexical_words

SEP = "buglensseparator"

def mean_vector(words, model):
    known = [model.wv[w] for w in words if w in model.wv]
    return np.mean(known, axis=0).astype(np.float32) if known else np.zeros(model.vector_size,np.float32)

def fit_lexical(corpus,cfg):
    train_rows=corpus["splits"]["train"]
    docs=[corpus["lexical"][i] for i in train_rows]
    # Same APIs and unigram/bigram settings as Sentiment Analysis section.
    count=CountVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,
                          min_df=2,max_features=cfg.max_features,dtype=np.float32)
    tfidf=TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,
                          ngram_range=(1,2),min_df=2,max_features=cfg.max_features,
                          sublinear_tf=True,dtype=np.float32)
    count.fit(docs)
    tfidf.fit(docs)
    bow_matrix=normalize(count.transform(corpus["lexical"])).tocsr()
    tf_matrix=tfidf.transform(corpus["lexical"]).tocsr()
    return {"count":count,"tfidf":tfidf,"bow_matrix":bow_matrix,"tf_matrix":tf_matrix}

def fit_embeddings(corpus,root,cfg):
    p=paths(root)
    train_rows=corpus["splits"]["train"]
    sentences=[corpus["title_words"][i]+corpus["desc_words"][i] for i in train_rows]
    # Same Gensim Word2Vec API from the embedding lecture. No duplicate labels.
    settings=dict(vector_size=cfg.embedding_size,window=5,min_count=2,workers=1,
                  epochs=cfg.embedding_epochs,seed=cfg.seed,negative=5,max_final_vocab=cfg.max_vocab)
    print("Training CBOW (sg=0)...",flush=True)
    cbow=Word2Vec(sentences=sentences,sg=0,**settings)
    print("Training Skip-gram (sg=1)...",flush=True)
    skip=Word2Vec(sentences=sentences,sg=1,**settings)
    cbow.save(str(p["models"]/"cbow.model"))
    skip.save(str(p["models"]/"skipgram.model"))
    dense={}
    for name,model in [("CBOW",cbow),("Skip-gram",skip)]:
        vectors=np.stack([mean_vector(a+b,model) for a,b in zip(corpus["title_words"],corpus["desc_words"])])
        dense[name]=normalize(vectors)
    return {"dense":dense}

def fit_sequences(corpus,cfg):
    train_rows=corpus["splits"]["train"]
    # Tokenizer learns vocabulary on training only; the separator is a fixed synthetic token.
    texts=[corpus["title_words"][i]+corpus["desc_words"][i]+[SEP] for i in train_rows]
    tokenizer=Tokenizer(num_words=cfg.max_vocab,oov_token="OOV",filters="",lower=False)
    tokenizer.fit_on_texts(texts)
    inputs=[sequence_words(a,b,cfg.report_limit,cfg.title_limit)
            for a,b in zip(corpus["title_words"],corpus["desc_words"])]
    sequences=tokenizer.texts_to_sequences(inputs)
    sep_id=tokenizer.word_index[SEP]
    vocab_size=min(cfg.max_vocab,len(tokenizer.word_index)+1)
    assert 1<sep_id<vocab_size
    return {"sequences":sequences,"tokenizer_json":tokenizer.to_json(),
            "sep_id":sep_id,"vocab_size":vocab_size}

def pair_tokens(a,b,sep_id):
    # Fixed ordering makes compare(A,B) == compare(B,A).
    a,b=list(a),list(b)
    if b<a: a,b=b,a
    return a+[sep_id]+b

def pair_inputs(reps,pairs,cfg):
    # Each input is two ordered token lists separated by a fixed token.
    seqs=reps["sequences"]
    texts=[pair_tokens(seqs[int(a)],seqs[int(b)],reps["sep_id"]) for a,b in pairs[:,:2]]
    return pad_sequences(texts,maxlen=cfg.max_length,padding="post",truncating="post",value=0,dtype="int32")

def live_pair_input(a,b,sep_id,cfg):
    return pad_sequences([pair_tokens(a,b,sep_id)],maxlen=cfg.max_length,
                         padding="post",truncating="post",value=0,dtype="int32")

def fit_representations(corpus,root=ROOT,cfg=Config()):
    p=paths(root)
    p["models"].mkdir(parents=True,exist_ok=True)
    reps=fit_lexical(corpus,cfg)
    reps.update(fit_embeddings(corpus,root,cfg))
    reps.update(fit_sequences(corpus,cfg))
    joblib.dump(reps,p["models"]/"representations.joblib",compress=3)
    print(f"Vocabulary: {reps['vocab_size']} | TF-IDF: {reps['tf_matrix'].shape}",flush=True)
    return reps

def load_reps(root=ROOT):
    return joblib.load(paths(root)["models"]/"representations.joblib")

def query_features(title,description,reps,cbow,skip,cfg,tokenizer):
    a,b=text_fields(title,description)
    lex=" ".join(lexical_words(a+b))
    words=a+b
    ids=tokenizer.texts_to_sequences([sequence_words(a,b,cfg.report_limit,cfg.title_limit)])[0]
    # The first ID is reserved for unknown tokens.
    oov=tokenizer.word_index[tokenizer.oov_token]
    return {"words":words,"lex":lex,"tf":reps["tfidf"].transform([lex]),
            "bow":normalize(reps["count"].transform([lex])),
            "CBOW":normalize(mean_vector(words,cbow).reshape(1,-1))[0],
            "Skip-gram":normalize(mean_vector(words,skip).reshape(1,-1))[0],
            "seq":ids,"known_fraction":sum(i!=oov for i in ids)/max(1,len(ids))}
