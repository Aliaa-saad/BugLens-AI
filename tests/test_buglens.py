import unittest
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from buglens.text import sanitize,tokens,lexical_words,sequence_words
from buglens.data import parse_ids
from buglens.pairs import prior_limits,positives,groups,shortlist
from buglens.representations import pair_tokens,pair_inputs,live_pair_input
from buglens.config import Config
from buglens.sequence import build_model,predict_pairs
from buglens.evaluation import choose_threshold,metrics

class TextTests(unittest.TestCase):
    def test_privacy_negation_and_codes(self):
        raw="Email me at person@example.org; https://example.org/q; bug 123456; ERROR 0x800; Can't send files."
        clean=sanitize(raw)
        self.assertNotIn("person@example.org",clean)
        self.assertNotIn("123456",clean)
        self.assertIn("not",tokens(raw))
        self.assertIn("0x800",tokens(raw))
        self.assertIn("not",lexical_words(tokens(raw)))
        self.assertIn("file",lexical_words(tokens(raw)))
    def test_empty(self):
        self.assertEqual(tokens(None),[])
    def test_padding(self):
        cfg=Config(max_length=7)
        self.assertEqual(live_pair_input([2,3],[4],5,cfg).tolist(),[[2,3,5,4,0,0,0]])
        self.assertEqual(live_pair_input([4],[2,3],5,cfg).tolist(),[[2,3,5,4,0,0,0]])
    def test_unknown_tokens(self):
        t=Tokenizer(oov_token="OOV")
        t.fit_on_texts(["mail crash"])
        self.assertEqual(t.texts_to_sequences(["xyzzy"])[0],[1])
    def test_duplicate_ids(self):
        self.assertEqual(parse_ids("1; 2;1"),[1,2])
        self.assertEqual(parse_ids(pd.NA),[])

class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.corpus={"meta":pd.DataFrame({"created":pd.to_datetime(["2020-01-01","2020-01-02","2020-01-02","2020-01-03"],utc=True)}),
                     "relations":{0:{1},1:{0,2},2:{1},3:{2}}}
    def test_earlier_only(self):
        lim=prior_limits(self.corpus)
        self.assertEqual(lim.tolist(),[0,1,1,3])
        self.assertEqual(positives(self.corpus,2,lim),[])
        self.assertEqual(positives(self.corpus,3,lim),[2])
    def test_groups(self):
        g=groups(self.corpus,[0,1,2])
        self.assertEqual(g[0],g[2])
        self.assertNotIn(3,g)
    def test_shortlist(self):
        mat=csr_matrix([[1.,0.],[0.,1.],[1.,0.]])
        rows,scores=shortlist(mat,2,2,2)
        self.assertEqual(rows.tolist(),[0,1])
        self.assertEqual(scores[0],1.)
    def test_threshold(self):
        t=choose_threshold(np.array([0,1,0,1]),np.array([.1,.8,.2,.9]))
        self.assertGreater(t,.2)
        self.assertEqual(metrics(np.array([0,1]),np.array([.1,.9]),t)["f1"],1)

class ModelTests(unittest.TestCase):
    def test_all_recurrent_layers(self):
        cfg=Config(max_length=7,embedding_size=4,hidden_size=3)
        x=live_pair_input([2,3],[4],5,cfg)
        for name,expected in [("RNN","SimpleRNN"),("LSTM","LSTM"),("GRU","GRU")]:
            with self.subTest(model=name):
                model=build_model(name,8,cfg)
                self.assertEqual(model.layers[1].__class__.__name__,expected)
                score=predict_pairs(model,x)[0]
                self.assertTrue(0<=score<=1)
                self.assertAlmostEqual(score,predict_pairs(model,live_pair_input([4],[2,3],5,cfg))[0],places=6)
    def test_training_step(self):
        cfg=Config(max_length=7,embedding_size=4,hidden_size=3)
        model=build_model("GRU",8,cfg)
        rep={"sequences":[[2,3],[3],[4,5]],"sep_id":6}
        x=pair_inputs(rep,np.array([[0,1,1],[0,2,0]]),cfg)
        loss=model.train_on_batch(x,np.array([1,0],np.float32))[0]
        self.assertTrue(np.isfinite(loss))

if __name__=="__main__": unittest.main()
