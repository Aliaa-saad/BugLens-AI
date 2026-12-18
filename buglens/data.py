"""Dataset ingestion and chronological, query-disjoint split."""
import hashlib
import json
from urllib.request import urlopen, Request
import shutil
import numpy as np
import pandas as pd
import joblib
from .config import Config, ROOT, paths
from .text import sanitize, text_fields, lexical_words

REVISION = "a8ebc1ebaa7dda706160e8b62a12ced29948769c"
SOURCE = f"https://raw.githubusercontent.com/logpai/bughub/{REVISION}/Thunderbird/"
HASHES = {
    "mozilla_thunderbird.csv": "5d71f2a9238136f0da6b09513c0c0e00d77ddd20c3ce91c4a08e5261fe63901f",
    "train.csv": "8d95dedce735ea26c004e180b4846fe1fd23db1b383d538253af46a1b689d267",
    "test.csv": "34f8616272d1284387729315e9ca7c65f704d0c7d9cd90fb7cc141a993e13f88",
}

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def download(root=ROOT):
    raw = paths(root)["raw"]
    raw.mkdir(parents=True, exist_ok=True)
    for name, digest in HASHES.items():
        target = raw / name
        if not target.exists():
            part = target.with_suffix(".part")
            print(f"Downloading {name}", flush=True)
            try:
                with urlopen(Request(SOURCE+name, headers={"User-Agent":"BugLens-AI/1.0"}), timeout=120) as response, part.open("wb") as f:
                    shutil.copyfileobj(response, f)
                if sha(part) != digest:
                    raise ValueError("Source checksum mismatch.")
                part.replace(target)
            finally:
                part.unlink(missing_ok=True)
        if sha(target) != digest:
            raise ValueError(f"Invalid local copy: {target}. Replace with original file.")
    return raw

def parse_ids(value):
    return [] if pd.isna(value) else list(dict.fromkeys(int(v.strip()) for v in str(value).split(";") if v.strip()))

def prepare(root=ROOT, cfg=Config()):
    p = paths(root)
    raw = download(root)
    p["processed"].mkdir(parents=True, exist_ok=True)
    p["results"].mkdir(parents=True, exist_ok=True)
    reports = pd.read_csv(raw/"mozilla_thunderbird.csv", low_memory=False)
    train = pd.read_csv(raw/"train.csv", dtype={"Duplicate":"string"})
    test = pd.read_csv(raw/"test.csv", dtype={"Duplicate":"string"})
    train_ids, test_ids = set(train.Issue_id), set(test.Issue_id)
    assert reports.Issue_id.is_unique and train.Issue_id.is_unique and test.Issue_id.is_unique
    assert not train_ids & test_ids and set(reports.Issue_id) == train_ids | test_ids
    assert (len(reports),len(train),len(test)) == (32551,26040,6511)
    reports["created"] = pd.to_datetime(reports.Created_time, format="%Y-%m-%d %H:%M:%S %z", utc=True, errors="raise")
    reports = reports.sort_values(["created","Issue_id"]).reset_index(drop=True)
    is_train = reports.Issue_id.isin(train_ids).to_numpy()
    # Original train/test chronology is preserved, validation is the newest
    # portion of original training. Older reports may be retrieved as evidence.
    assert reports.loc[is_train,"created"].max() < reports.loc[~is_train,"created"].min()
    train_rows = np.flatnonzero(is_train)
    cut = int(len(train_rows)*(1-cfg.validation_fraction))
    fit, val, test_rows = train_rows[:cut], train_rows[cut:], np.flatnonzero(~is_train)
    assert not (set(fit)&set(val) or set(fit)&set(test_rows) or set(val)&set(test_rows))
    id_to_row = {int(i): n for n,i in enumerate(reports.Issue_id)}
    labeled = pd.concat([train,test], ignore_index=True)
    relations = {id_to_row[int(i)]: {id_to_row[j] for j in parse_ids(v) if j in id_to_row and j != i}
                 for i,v in zip(labeled.Issue_id,labeled.Duplicate)}
    # Only sanitized source text is shown in the app. Do not publish raw reports.
    meta = pd.DataFrame({
        "issue_id": reports.Issue_id.astype(int),
        "created": reports.created,
        "component": reports.Component.fillna("Unknown").astype(str),
        "title": reports.Title.map(sanitize),
        "description": reports.Description.map(sanitize)
    })
    title_words, desc_words, lexical = [], [], []
    for title, description in zip(reports.Title, reports.Description):
        a,b = text_fields(title,description)
        title_words.append(a)
        desc_words.append(b)
        lexical.append(" ".join(lexical_words(a+b)))
    corpus={"meta":meta,"title_words":title_words,"desc_words":desc_words,
            "lexical":lexical,"relations":relations,"splits":{"train":fit,"val":val,"test":test_rows}}
    joblib.dump(corpus,p["processed"]/"corpus.joblib",compress=3)
    summary = {"source":SOURCE,"source_revision":REVISION,"total":len(meta),
               "train":len(fit),"validation":len(val),"test":len(test_rows),
               "train_query_ids_disjoint":True,
               "training_empty_texts":sum(not (title_words[i] or desc_words[i]) for i in fit),
               "training_token_count":sum(len(title_words[i])+len(desc_words[i]) for i in fit)}
    (p["results"]/"data_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(summary,flush=True)
    return corpus

def load_corpus(root=ROOT):
    return joblib.load(paths(root)["processed"]/"corpus.joblib")
