"""After full training: python tests/smoke_app.py (optional integration check)."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from buglens.inference import Engine
from streamlit.testing.v1 import AppTest

def main():
    engine=Engine(root)
    issue,title,desc=engine.example()
    for name in engine.methods:
        matches=engine.search(title,desc,name,5,issue)
        assert matches
        assert all(engine.by_id[m["issue_id"]] < engine.limits[engine.by_id[issue]] for m in matches)
        a="Thunderbird crashes opening mail attachment"
        b="Mail attachment causes Thunderbird to crash"
        forward=engine.compare(a,"",b,"",name)
        reverse=engine.compare(b,"",a,"",name)
        assert abs(forward["score"]-reverse["score"])<1e-5
    for value in ["","xyzqv zzzvqq"]:
        try: engine.search(value,"","TF-IDF")
        except ValueError: pass
        else: raise AssertionError("Weak input was not rejected")
    at=AppTest.from_file(str(root/"app.py"),default_timeout=120).run()
    assert not at.exception,at.exception
    at.button[0].click().run()
    next(b for b in at.button if b.label=="Find similar bugs").click().run()
    assert not at.exception,at.exception
    at.radio[0].set_value("Compare reports").run()
    assert not at.exception,at.exception
    at.text_input[0].set_value("Thunderbird crashes opening mail attachment")
    at.text_input[1].set_value("Mail attachment causes Thunderbird to crash")
    next(b for b in at.button if b.label=="Compare reports").click().run()
    assert not at.exception,at.exception
    for page in ["Evaluation","Project guide"]:
        at.radio[0].set_value(page).run()
        assert not at.exception,at.exception
    print("Engine and all Streamlit pages passed.")

if __name__=="__main__": main()
