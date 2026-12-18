"""Sample duplicate and assumed non-duplicate pairs from earlier reports."""
import numpy as np
import joblib
from .config import Config, ROOT, paths

def prior_limits(corpus):
    # Strictly earlier creation times, excluding equal timestamps.
    times=corpus["meta"]["created"].astype("int64").to_numpy()
    return np.searchsorted(times,times,side="left")

def positives(corpus,q,limit):
    return sorted(i for i in corpus["relations"].get(int(q),set()) if 0<=i<limit[q])

def groups(corpus,allowed):
    """Union recorded relations only inside the partition's available rows."""
    allowed=set(map(int,allowed))
    parent={i:i for i in allowed}
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for q in allowed:
        for c in corpus["relations"].get(q,set()):
            if c in allowed: parent[find(q)]=find(c)
    return {i:find(i) for i in allowed}

def shortlist(matrix,q,limit,k):
    if limit<=0: return np.empty(0,dtype=np.int64),np.empty(0,dtype=np.float32)
    scores=(matrix[q] @ matrix[:limit].T).toarray().ravel()
    k=min(k,limit)
    # Stable tie order by earlier row position. The benchmark evaluates the fixed top-k even for zero-score ties; the live UI abstains from zero-overlap candidates.
    order=np.lexsort((np.arange(limit),-scores))[:k]
    return order,scores[order]

def eligible_queries(corpus,split,limit):
    return [int(q) for q in corpus["splits"][split] if positives(corpus,int(q),limit)]

def build_pairs(corpus,reps,root=ROOT,cfg=Config()):
    rng=np.random.default_rng(cfg.seed)
    limits=prior_limits(corpus)
    output={}
    counts={"train":cfg.train_queries,"val":cfg.val_queries,"test":cfg.test_queries}
    for split,max_count in counts.items():
        eligible=eligible_queries(corpus,split,limits)
        query_ids=rng.choice(eligible,size=min(max_count,len(eligible)),replace=False)
        # Fit labels alone for train; evaluation labels used only to construct
        # evaluation cases. No future partition enters training pair generation.
        rows=np.concatenate([corpus["splits"][s] for s in list(counts)[:list(counts).index(split)+1]])
        group=groups(corpus,rows)
        pairs=[]
        for n,q in enumerate(query_ids):
            q=int(q)
            positive=int(rng.choice(positives(corpus,q,limits)))
            # Known group avoidance reduces (but cannot eliminate) false negatives.
            def valid(c):
                return c<limits[q] and group.get(c)!=group.get(q) and c not in corpus["relations"].get(q,set())
            neg=None
            if n%2==0:
                candidates,_=shortlist(reps["tf_matrix"],q,limits[q],80)
                neg=next((int(c) for c in candidates if valid(int(c))),None)
            if neg is None:
                for _ in range(100):
                    c=int(rng.integers(limits[q]))
                    if valid(c):
                        neg=c
                        break
            if neg is None: continue
            pairs.extend([(q,positive,1),(q,neg,0)])
        array=np.asarray(pairs,dtype=np.int64)
        if not len(array): raise RuntimeError(f"No valid pairs for {split}")
        rng.shuffle(array)
        assert (array[:,1]<limits[array[:,0]]).all()
        assert len(set(array[:,0]) - set(corpus["splits"][split]))==0
        output[split]=array
        print(f"{split}: {len(array)} pairs ({len(eligible)} eligible queries)",flush=True)
    joblib.dump(output,paths(root)["processed"]/"pairs.joblib")
    return output
