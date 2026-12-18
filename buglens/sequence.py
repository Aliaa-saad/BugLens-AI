"""Keras Sequential models: Embedding -> RNN/LSTM/GRU -> Dense sigmoid."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, Embedding, SimpleRNN, LSTM, GRU, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from .config import Config, ROOT, paths
from .representations import pair_inputs

MODEL_NAMES=("RNN","LSTM","GRU")

def build_model(name,vocab_size,cfg):
    # Same Sequential API and layers as the section, one binary output.
    layer={"RNN":SimpleRNN,"LSTM":LSTM,"GRU":GRU}[name]
    model=Sequential([
        Input(shape=(cfg.max_length,),dtype="int32"),
        Embedding(input_dim=vocab_size,output_dim=cfg.embedding_size,mask_zero=True),
        layer(cfg.hidden_size),
        Dense(1,activation="sigmoid")
    ],name=name)
    model.compile(optimizer=Adam(learning_rate=cfg.learning_rate),
                  loss="binary_crossentropy",metrics=["accuracy"])
    return model

def dataset(x,y,cfg,shuffle=False):
    # Same fit/validation batches as model.fit(x, y); explicitly bound CPU
    # threads so a laptop or notebook kernel does not exhaust thread resources.
    ds=tf.data.Dataset.from_tensor_slices((x,y.astype("float32")))
    if shuffle:
        ds=ds.shuffle(len(y),seed=cfg.seed,reshuffle_each_iteration=True)
    options=tf.data.Options()
    options.threading.private_threadpool_size=2
    return ds.batch(cfg.batch_size).with_options(options)

def predict_pairs(model,x,batch_size=256):
    # Direct forward pass without making a new tf.data pipeline for every UI request.
    outputs=[]
    for start in range(0,len(x),batch_size):
        outputs.append(model(x[start:start+batch_size],training=False).numpy().ravel())
    return np.concatenate(outputs) if outputs else np.empty(0,np.float32)

def train_models(reps,pairs,root=ROOT,cfg=Config()):
    p=paths(root)
    x_train=pair_inputs(reps,pairs["train"],cfg)
    y_train=pairs["train"][:,2]
    x_val=pair_inputs(reps,pairs["val"],cfg)
    y_val=pairs["val"][:,2]
    print("Train & validation padded tensors:",x_train.shape,x_val.shape,flush=True)
    history=[]
    models={}
    for name in MODEL_NAMES:
        tf.keras.utils.set_random_seed(cfg.seed)
        model=build_model(name,reps["vocab_size"],cfg)
        checkpoint=p["models"]/f"{name.lower()}.keras"
        print(f"Training {name}",flush=True)
        fit=model.fit(dataset(x_train,y_train,cfg,True),
                      validation_data=dataset(x_val,y_val,cfg),
                      epochs=cfg.epochs,verbose=2,shuffle=False,
                      callbacks=[ModelCheckpoint(str(checkpoint),monitor="val_loss",
                                                  save_best_only=True)])
        for epoch,(loss,accuracy,val_loss,val_accuracy) in enumerate(zip(
                fit.history["loss"],fit.history["accuracy"],fit.history["val_loss"],fit.history["val_accuracy"]),1):
            history.append({"model":name,"epoch":epoch,"train_loss":loss,"train_accuracy":accuracy,
                            "validation_loss":val_loss,"validation_accuracy":val_accuracy})
        models[name]=load_model(checkpoint,compile=False)
    pd.DataFrame(history).to_csv(p["results"]/"training_history.csv",index=False)
    return models

def load_models(reps,root=ROOT,cfg=Config()):
    return {name:load_model(paths(root)["models"]/f"{name.lower()}.keras",compile=False)
            for name in MODEL_NAMES}
