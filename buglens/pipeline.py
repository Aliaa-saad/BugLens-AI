"""Rebuild pipeline from source CSVs; local model artifacts are not shipped."""
from dataclasses import asdict
from pathlib import Path
import json
import time
import joblib
from .config import Config, ROOT, paths
from .data import prepare, load_corpus
from .representations import fit_representations, load_reps
from .pairs import build_pairs
from .sequence import train_models, load_models
from .evaluation import evaluate

def read_config(root=ROOT):
    data=json.loads((paths(root)["models"]/"config.json").read_text(encoding="utf-8"))
    return Config(**data["settings"])

def run(root=ROOT,cfg=None,stage="all",quick=False):
    root=Path(root)
    p=paths(root)
    for name in ("processed","models","results"): p[name].mkdir(parents=True,exist_ok=True)
    # An interrupted or partially retrained run cannot be used by the UI.
    ready=p["models"]/"ready.json"
    ready.unlink(missing_ok=True)
    start=time.perf_counter()
    if stage in ("all","prepare"):
        # Intermediate files are only notebook conveniences; discard stale copies.
        for filename in ("lexical.joblib","embedding.joblib"):
            (p["models"]/filename).unlink(missing_ok=True)
        cfg=cfg or (Config.quick() if quick else Config())
        (p["models"]/"config.json").write_text(json.dumps({"mode":"quick" if quick else "full","settings":asdict(cfg)},indent=2),encoding="utf-8")
        corpus=prepare(root,cfg)
        if stage=="prepare": return corpus
    else:
        cfg=read_config(root)
        corpus=load_corpus(root)
    if stage in ("all","representations"):
        reps=fit_representations(corpus,root,cfg)
        if stage=="representations": return reps
    else:
        reps=load_reps(root)
    if stage in ("all","pairs"):
        pairs=build_pairs(corpus,reps,root,cfg)
        if stage=="pairs": return pairs
    else:
        pairs=joblib.load(p["processed"]/"pairs.joblib")
    if stage in ("all","train"):
        models=train_models(reps,pairs,root,cfg)
        if stage=="train": return models
    else:
        models=load_models(reps,root,cfg)
    result=evaluate(corpus,reps,pairs,models,root,cfg)
    config=json.loads((p["models"]/"config.json").read_text(encoding="utf-8"))
    ready.write_text(json.dumps({"mode":config["mode"],"complete":True,"last_stage_seconds":time.perf_counter()-start},indent=2),encoding="utf-8")
    print(f"Pipeline complete; artifacts: {p['models']}",flush=True)
    return result
