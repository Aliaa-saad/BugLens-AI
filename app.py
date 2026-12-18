"""Run: python -m streamlit run app.py"""
import time
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="BugLens AI",page_icon="🔎",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background: #f5f7fa;}
[data-testid="stSidebar"] {background: #e8eef3;}
.block-container {max-width: 1180px; padding-top: 2.6rem;}
[data-testid="stMetric"] {background: white; border: 1px solid #dbe4ec; border-radius: 12px; padding: 14px;}
div[data-testid="stVerticalBlockBorderWrapper"] {background: white; border-radius: 12px;}
</style>
""",unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading trained NLP models and issue index...")
def load_engine():
    from buglens.inference import Engine
    return Engine(ROOT)

st.sidebar.title("BugLens AI")
st.sidebar.caption("Duplicate bug intelligence")
page=st.sidebar.radio("Workspace",["Find duplicates","Compare reports","Evaluation","Project guide"])
st.sidebar.divider()
st.sidebar.caption("Keras edition · English reports")
if not (ROOT/"models/keras/ready.json").exists():
    st.title("BugLens AI")
    st.warning("The trained artifacts are missing. Complete Keras training before opening the demo. The old PyTorch weights are intentionally kept separate.")
    st.code("python setup_nltk.py\npython run_pipeline.py\npython -m streamlit run app.py",language="powershell")
    st.stop()
try:
    engine=load_engine()
except Exception as error:
    st.error(f"Could not load trained artifacts: {error}")
    st.info("Stop Streamlit and rebuild with python run_pipeline.py.")
    st.stop()

if engine.mode=="quick": st.warning("Quick smoke-test models — rerun the full pipeline before submission.")
selected=engine.info["selected_model"]
st.sidebar.markdown(f"**Validation-selected model:** {selected}")
st.sidebar.caption("Suggestions only. A QA reviewer makes the final decision.")
if page=="Find duplicates":
    st.title("Find duplicate bugs")
    st.caption("Search the historical Thunderbird issue catalog and review possible matches.")
    c1,c2,c3=st.columns(3)
    c1.metric("Historical reports",f"{len(engine.meta):,}")
    c2.metric("NLP methods",len(engine.methods))
    c3.metric("Candidate shortlist",engine.cfg.shortlist)
    if st.button("Load historical example"):
        issue,title,desc=engine.example()
        st.session_state["search_title"]=title
        st.session_state["search_desc"]=desc
        st.session_state["example"]=(issue,title,desc)
        st.session_state.pop("search_output",None)
    with st.form("search"):
        title=st.text_input("Bug title",key="search_title",placeholder="e.g. Thunderbird crashes when opening an email attachment",max_chars=500)
        desc=st.text_area("Description / steps to reproduce",key="search_desc",height=150,max_chars=19000,placeholder="Describe the observed behavior, expected behavior, and error message.")
        col1,col2=st.columns([2,1])
        name=col1.selectbox("Scoring method",engine.methods,index=engine.methods.index(selected))
        top=col2.selectbox("Results",[3,5,10],index=1)
        submit=st.form_submit_button("Find similar bugs",type="primary",use_container_width=True)
    if submit:
        st.session_state.pop("search_output",None)
        try:
            historical=None
            ex=st.session_state.get("example")
            if ex and (title,desc)==ex[1:]: historical=ex[0]
            start=time.perf_counter()
            with st.spinner("Finding and scoring historical candidates..."):
                matches=engine.search(title,desc,name,top,historical)
            st.session_state["search_output"]=(matches,name,time.perf_counter()-start,historical)
        except ValueError as e: st.warning(str(e))
        except Exception as e: st.error(f"Unable to search: {e}")
    if "search_output" in st.session_state:
        matches,name,elapsed,historical=st.session_state["search_output"]
        st.divider()
        if historical is not None: st.info(f"Historical demo for issue #{historical}: only older reports are eligible.")
        if not matches:
            st.warning("No supported matches found. Add details or ask a reviewer to search manually.")
        else:
            suggested=sum(m["suggested"] for m in matches)
            if suggested: st.success(f"{suggested} candidate(s) meet the validation threshold. Review before merging.")
            else: st.warning("No candidate meets the validation threshold. Review the nearest results manually.")
            st.caption(f"{name} · threshold {engine.info['thresholds'][name]:.3f} · search time {elapsed:.2f} seconds. Scores are not calibrated probabilities.")
            for m in matches:
                with st.container(border=True):
                    left,right=st.columns([4,1])
                    left.markdown("**Issue #"+str(m["issue_id"])+"**")
                    left.text(m["title"] or "(No title)")
                    right.metric("Similarity score",f"{m['score']:.3f}")
                    st.caption(f"{m['component']} · {m['created'][:10]} · "+("Review suggested" if m["suggested"] else "Below threshold"))
                    st.write("Shared normalized terms: "+(", ".join(m["shared_terms"]) or "None"))
                    with st.expander("Report excerpt"):
                        st.text(m["description"] or "(No description)")
                    st.link_button("Open source issue",f"https://bugzilla.mozilla.org/show_bug.cgi?id={m['issue_id']}")
elif page=="Compare reports":
    st.title("Compare two reports")
    st.caption("Score a pair directly with a lexical, embedding or sequence model.")
    with st.form("compare"):
        left,right=st.columns(2)
        with left:
            st.subheader("Report A")
            a_title=st.text_input("Title A",max_chars=500)
            a_desc=st.text_area("Description A",height=140,max_chars=19000)
        with right:
            st.subheader("Report B")
            b_title=st.text_input("Title B",max_chars=500)
            b_desc=st.text_area("Description B",height=140,max_chars=19000)
        name=st.selectbox("Scoring method",engine.methods,index=engine.methods.index(selected))
        submit=st.form_submit_button("Compare reports",type="primary",use_container_width=True)
    if submit:
        try:
            r=engine.compare(a_title,a_desc,b_title,b_desc,name)
            a,b=st.columns(2)
            a.metric("Similarity score",f"{r['score']:.3f}")
            b.metric("Validation threshold",f"{r['threshold']:.3f}")
            if r["suggested"]: st.success("Possible duplicate — reviewer confirmation required.")
            else: st.warning("Below threshold — not enough model evidence to suggest a duplicate.")
            st.write("Shared normalized terms: "+(", ".join(r["shared_terms"]) or "None"))
            st.caption("A score is not a calibrated probability. Different underlying bugs can share words.")
        except ValueError as e: st.warning(str(e))
        except Exception as e: st.error(f"Comparison failed: {e}")
elif page=="Evaluation":
    st.title("Model evaluation")
    st.caption("Same sampled pairs for all seven methods; thresholds and model choice use validation only.")
    results=ROOT/"results/keras"
    pairs=pd.read_csv(results/"pair_metrics.csv")
    ranking=pd.read_csv(results/"ranking_metrics.csv")
    val,test=st.tabs(["Validation","Held-out test"])
    columns=["model","pairs","precision","recall","f1","roc_auc","average_precision","false_merge_rate"]
    with val: st.dataframe(pairs[pairs.split=="validation"][columns].round(4),hide_index=True)
    with test: st.dataframe(pairs[pairs.split=="test"][columns].round(4),hide_index=True)
    st.image(str(results/"model_comparison.png"))
    st.subheader("Historical retrieval")
    st.dataframe(ranking.round(4),hide_index=True)
    st.caption("Recall@K is the fraction of known earlier duplicate targets retrieved; rerankers share the TF-IDF shortlist. Unrecorded duplicates may be missed by labels.")
    st.subheader("Sequence training")
    st.image(str(results/"learning_curves.png"))
    with st.expander("Confusion matrices"): st.image(str(results/"confusion_matrices.png"))
    with st.expander("Highest-scoring assumed false positives and lowest-scoring false negatives"):
        st.dataframe(pd.read_csv(results/"error_examples.csv").round(4),hide_index=True)
elif page=="Project guide":
    st.title("How BugLens works")
    st.markdown("""
**Input** → domain-aware normalization → TF-IDF candidate search → selected similarity model → ranked evidence → human review.

**Data:** historical Mozilla Thunderbird reports from BugHub; public report text can contain personal information, so keep the dataset local.

**Representations:** Bag of Words and TF-IDF with unigram/bigram features, CBOW and Skip-gram averaged embeddings, and Keras Sequential RNN/LSTM/GRU classifiers. Each recurrent model uses a 120-token padded pair, trainable Embedding layer, recurrent layer, and sigmoid output.

**Evaluation:** original chronological test queries; validation is taken from the end of the original training split. Only earlier issues may be candidates. Test queries never train the models.

**Boundaries:** English technical text, a single historical product; approximate negative labels, candidate-recall bottleneck, masked text and truncation, no calibrated probabilities. No external service, automatic closing or merging. Shared words are review evidence, not an attribution method.
""")
    st.info("If the system finds insufficient evidence, add specifics or review the report manually.")
