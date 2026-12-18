"""Load trained artifacts and serve local, read-only QA review suggestions."""
import json
import numpy as np
from gensim.models import Word2Vec
from .config import ROOT, paths
from .data import load_corpus
from .pipeline import read_config
from .representations import load_reps, query_features, live_pair_input
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from .sequence import load_models, predict_pairs, MODEL_NAMES
from .evaluation import NAMES
from .pairs import prior_limits
from .text import sanitize, lexical_words

class Engine:
    def __init__(self,root=ROOT):
        self.p=paths(root)
        marker=self.p["models"]/"ready.json"
        if not marker.exists():
            raise FileNotFoundError("Train the pipeline first: python run_pipeline.py")
        self.mode=json.loads(marker.read_text(encoding="utf-8"))["mode"]
        self.cfg=read_config(root)
        self.corpus=load_corpus(root); self.reps=load_reps(root)
        self.meta=self.corpus["meta"]
        self.cbow=Word2Vec.load(str(self.p["models"]/"cbow.model"))
        self.skip=Word2Vec.load(str(self.p["models"]/"skipgram.model"))
        self.models=load_models(self.reps,root,self.cfg)
        self.tokenizer=tokenizer_from_json(self.reps["tokenizer_json"])
        self.info=json.loads((self.p["models"]/"decision.json").read_text(encoding="utf-8"))
        self.limits=prior_limits(self.corpus)
        self.by_id={int(v):i for i,v in enumerate(self.meta.issue_id)}
        self.methods=NAMES

    def features(self,title,description):
        if len(title)+len(description)>20000:
            raise ValueError("Input is too long (maximum 20,000 characters).")
        feat=query_features(title,description,self.reps,self.cbow,self.skip,self.cfg,self.tokenizer)
        if len(lexical_words(feat["words"]))<2:
            raise ValueError("Enter at least two meaningful English technical words.")
        return feat

    def _check(self,feat,name):
        if name not in self.methods: raise ValueError("Unknown model.")
        if name in ("BoW","TF-IDF"):
            if feat["bow" if name=="BoW" else "tf"].nnz==0:
                raise ValueError("No recognized vocabulary. Try a more specific English report.")
        elif feat["known_fraction"]<0.20:
            raise ValueError("Too few known words for this model. Add English technical details.")

    def search(self,title,description,name,k=5,historical_issue=None):
        feat=self.features(title,description)
        self._check(feat,name)
        limit=len(self.meta)
        if historical_issue is not None:
            limit=int(self.limits[self.by_id[int(historical_issue)]])
        if limit==0: return []
        lexical=(feat["tf"] @ self.reps["tf_matrix"][:limit].T).toarray().ravel()
        available=np.flatnonzero(lexical>0)
        if not len(available): return []
        candidates=available[np.argsort(-lexical[available],kind="stable")[:self.cfg.shortlist]]
        if name=="TF-IDF": scores=lexical[candidates]
        elif name=="BoW": scores=(feat["bow"] @ self.reps["bow_matrix"][candidates].T).toarray().ravel()
        elif name in ("CBOW","Skip-gram"): scores=self.reps["dense"][name][candidates]@feat[name]
        else:
            x=np.concatenate([live_pair_input(feat["seq"],self.reps["sequences"][int(c)],self.reps["sep_id"],self.cfg) for c in candidates])
            scores=predict_pairs(self.models[name],x)
        order=np.argsort(-scores,kind="stable")[:k]
        result=[]
        threshold=self.info["thresholds"][name]
        query_words=set(lexical_words(feat["words"]))
        for i in order:
            c=int(candidates[i]);r=self.meta.iloc[c];score=float(scores[i])
            overlap=sorted(query_words.intersection(self.corpus["lexical"][c].split()))[:12]
            result.append(dict(issue_id=int(r.issue_id),title=r.title,component=r.component,
                               description=r.description[:700],created=str(r.created),score=score,
                               lexical_score=float(lexical[c]),suggested=score>=threshold,
                               shared_terms=overlap))
        return result

    def compare(self,a_title,a_desc,b_title,b_desc,name):
        a,b=self.features(a_title,a_desc),self.features(b_title,b_desc)
        self._check(a,name);self._check(b,name)
        if name=="TF-IDF": score=float((a["tf"]@b["tf"].T).toarray()[0,0])
        elif name=="BoW": score=float((a["bow"]@b["bow"].T).toarray()[0,0])
        elif name in ("CBOW","Skip-gram"): score=float(a[name]@b[name])
        else:
            x=live_pair_input(a["seq"],b["seq"],self.reps["sep_id"],self.cfg)
            score=float(predict_pairs(self.models[name],x)[0])
        terms=sorted(set(lexical_words(a["words"])).intersection(lexical_words(b["words"])))[:20]
        return {"score":score,"threshold":self.info["thresholds"][name],
                "suggested":score>=self.info["thresholds"][name],"shared_terms":terms}

    def example(self):
        # Use the first held-out query with a known earlier duplicate.
        for q in self.corpus["splits"]["test"]:
            if any(c<self.limits[q] for c in self.corpus["relations"].get(int(q),set())):
                r=self.meta.iloc[q]
                return int(r.issue_id),r.title,r.description[:4000]
        raise RuntimeError("No historical example.")
