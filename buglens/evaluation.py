"""Thresholds and model choice on validation; held-out test evaluation."""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
                             roc_auc_score,average_precision_score,confusion_matrix,
                             precision_recall_curve)
from .config import Config, ROOT, paths
from .pairs import prior_limits, positives, eligible_queries, shortlist
from .sequence import predict_pairs, MODEL_NAMES
from .representations import pair_inputs

BASELINES=("BoW","TF-IDF","CBOW","Skip-gram")
NAMES=BASELINES+MODEL_NAMES

def pair_scores(name,pairs,reps,models,cfg):
    a,b=pairs[:,0],pairs[:,1]
    if name in ("BoW","TF-IDF"):
        mat=reps["bow_matrix" if name=="BoW" else "tf_matrix"]
        return np.asarray(mat[a].multiply(mat[b]).sum(axis=1)).ravel().clip(0,1)
    if name in ("CBOW","Skip-gram"):
        mat=reps["dense"][name]
        return np.sum(mat[a]*mat[b],axis=1).clip(-1,1)
    return predict_pairs(models[name],pair_inputs(reps,pairs,cfg))

def choose_threshold(y,scores):
    precision,recall,thresholds=precision_recall_curve(y,scores)
    f=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    # If tied, select the higher threshold (more conservative).
    best=np.flatnonzero(np.isclose(f,f.max()))[-1]
    return float(thresholds[best])

def metrics(y,scores,threshold):
    pred=(scores>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),
                roc_auc=roc_auc_score(y,scores),average_precision=average_precision_score(y,scores),
                false_merge_rate=fp/max(1,fp+tn),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def plot_results(df,root):
    p=paths(root)["results"]
    test=df[df.split=="test"]
    fig,ax=plt.subplots(figsize=(9,4.8))
    x=np.arange(len(test))
    ax.bar(x-.18,test.f1,.36,label="F1",color="#257D86")
    ax.bar(x+.18,test.roc_auc,.36,label="ROC-AUC",color="#7B93B8")
    ax.set_xticks(x,test.model,rotation=20,ha="right");ax.set_ylim(0,1.04)
    ax.set_ylabel("Score"); ax.set_title("Held-out pair classification"); ax.legend()
    fig.tight_layout();fig.savefig(p/"model_comparison.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(12,6.4))
    for ax,(_,r) in zip(axes.ravel(),test.iterrows()):
        m=np.array([[r.tn,r.fp],[r.fn,r.tp]],dtype=int)
        ax.imshow(m,cmap="Blues")
        for (i,j),v in np.ndenumerate(m): ax.text(j,i,str(v),ha="center",va="center",color="white" if v>m.max()/2 else "#1e293b")
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Nondup","Dup"],yticklabels=["Nondup","Dup"],title=r.model)
        ax.set_xlabel("Predicted");ax.set_ylabel("Actual")
    axes.ravel()[-1].axis("off")
    fig.tight_layout();fig.savefig(p/"confusion_matrices.png",dpi=160);plt.close(fig)
    hist=pd.read_csv(p/"training_history.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name,h in hist.groupby("model"):
        axes[0].plot(h.epoch,h.train_loss,marker="o",label=name)
        axes[1].plot(h.epoch,h.validation_loss,marker="o",label=name)
    axes[0].set(title="Training loss",xlabel="Epoch",ylabel="BCE loss")
    axes[1].set(title="Validation loss",xlabel="Epoch",ylabel="BCE loss")
    axes[0].legend();axes[1].legend();fig.tight_layout();fig.savefig(p/"learning_curves.png",dpi=160);plt.close(fig)

def ranking(corpus,reps,models,cfg):
    # Score the same TF-IDF shortlist for every method (batch neural predictions).
    rng=np.random.default_rng(cfg.seed+1)
    limits=prior_limits(corpus)
    eligible=eligible_queries(corpus,"test",limits)
    queries=rng.choice(eligible,size=min(cfg.ranking_queries,len(eligible)),replace=False)
    cases=[]
    ceiling=[]
    for q in queries:
        q=int(q)
        truth=set(positives(corpus,q,limits))
        candidates,_=shortlist(reps["tf_matrix"],q,limits[q],cfg.shortlist)
        ceiling.append(len(truth.intersection(candidates))/len(truth))
        cases.append((q,truth,candidates))
    all_pairs=np.concatenate([np.column_stack((np.full(len(c),q),c)) for q,_,c in cases])
    rows=[]
    for name in NAMES:
        all_scores=pair_scores(name,all_pairs,reps,models,cfg)
        values=[]
        offset=0
        for _,truth,candidates in cases:
            scores=all_scores[offset:offset+len(candidates)]
            offset+=len(candidates)
            ranked=candidates[np.argsort(-scores,kind="stable")]
            matched=np.array([int(c in truth) for c in ranked])
            hits=np.flatnonzero(matched)
            values.append({"recall_at_1":matched[:1].sum()/len(truth),
                           "recall_at_5":matched[:5].sum()/len(truth),
                           "recall_at_10":matched[:10].sum()/len(truth),
                           "hit_at_5":float(matched[:5].any()),
                           "mrr_at_shortlist":1/(hits[0]+1) if len(hits) else 0.0})
        rows.append({"model":name,"queries":len(queries),"shortlist_size":cfg.shortlist,
                     "shortlist_recall_ceiling":float(np.mean(ceiling)),**pd.DataFrame(values).mean().to_dict()})
    return pd.DataFrame(rows)

def evaluate(corpus,reps,pairs,models,root=ROOT,cfg=Config()):
    p=paths(root)
    print("Evaluating validation pairs, then held-out test pairs...",flush=True)
    rows=[];thresholds={}; errors=[]; val_scores_by_name={}
    for name in NAMES:
        y=pairs["val"][:,2]
        scores=pair_scores(name,pairs["val"],reps,models,cfg)
        threshold=choose_threshold(y,scores);thresholds[name]=threshold
        result=metrics(y,scores,threshold)
        rows.append({"model":name,"split":"validation","threshold":threshold,"pairs":len(y),**result})
        val_scores_by_name[name]=result["f1"]
    # Model and thresholds chosen without test labels/metrics.
    selected=max(NAMES,key=lambda n:val_scores_by_name[n])
    for name in NAMES:
        pp=pairs["test"]; y=pp[:,2]
        start=time.perf_counter()
        scores=pair_scores(name,pp,reps,models,cfg)
        elapsed=time.perf_counter()-start
        result=metrics(y,scores,thresholds[name])
        rows.append({"model":name,"split":"test","threshold":thresholds[name],"pairs":len(y),
                     "scoring_ms_per_pair":elapsed*1000/len(y),**result})
        pred=scores>=thresholds[name]
        for kind,mask in [("false_positive",(pred==1)&(y==0)),("false_negative",(pred==0)&(y==1))]:
            idx=np.flatnonzero(mask)
            idx=idx[np.argsort(-scores[idx] if kind=="false_positive" else scores[idx])][:8]
            for i in idx:
                a,b,_=pp[i]
                errors.append({"model":name,"error":kind,"query_id":int(corpus["meta"].iloc[a].issue_id),
                               "candidate_id":int(corpus["meta"].iloc[b].issue_id),"score":float(scores[i]),
                               "threshold":thresholds[name]})
    df=pd.DataFrame(rows)
    df.to_csv(p["results"]/"pair_metrics.csv",index=False)
    pd.DataFrame(errors,columns=["model","error","query_id","candidate_id","score","threshold"]).to_csv(p["results"]/"error_examples.csv",index=False)
    rank=ranking(corpus,reps,models,cfg)
    rank.to_csv(p["results"]/"ranking_metrics.csv",index=False)
    info={"selected_model":selected,"selection_rule":"highest validation pair F1",
          "thresholds":thresholds,"shortlist":cfg.shortlist,
          "note":"Scores are not calibrated probabilities. Nonduplicates are sampled assumed negatives."}
    (p["models"]/"decision.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    plot_results(df,root)
    print(df[df.split=="test"][["model","f1","roc_auc","precision","recall"]].to_string(index=False),flush=True)
    print("Selected by validation:",selected,flush=True)
    return df,rank,info
