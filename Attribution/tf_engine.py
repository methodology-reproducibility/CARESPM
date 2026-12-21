"""Checkpointed training and batched input gradients for the supplied backbone.

Requires TensorFlow. Losses and backbone match the single-pass CARESPM source.
The experiment uses a custom training loop to checkpoint optimizer and epoch
state; it does NOT execute the plotting/download script uploaded as a reference.
"""
from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from carespm_backbone import CARESPM_Backbone
from study_core import atomic_json, atomic_npz, stable_seed, windows, load_npz

LOG = logging.getLogger("carespm_study")


def configure_tensorflow(c):
    threads = int(c["runtime"].get("tf_threads",4))
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(max(1,min(threads,2)))
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu,True)
    if c["runtime"].get("deterministic_ops",False):
        tf.config.experimental.enable_op_determinism()
    LOG.info("TensorFlow %s; available GPUs: %s",tf.__version__,tf.config.list_physical_devices("GPU"))


def build_network(c, seed, preliminary=False):
    tf.keras.utils.set_random_seed(seed)
    a = c["network"]
    net = CARESPM_Backbone(
        past_len=c["past_len"],horizon=c["horizon"],n_features=c["p"],
        d_model=a["d_model"],num_heads=a["num_heads"],ff_dim=a["ff_dim"],
        lstm_units=a["lstm_units"],dropout=a["dropout"],
        loss_w_y1=0. if preliminary else a["forecast_weight"],loss_w_y2=0.,
        loss_w_recon=1. if preliminary else a["reconstruction_weight"],latent_l2=a["latent_l2"])
    net(tf.zeros((1,c["past_len"],c["p"]),tf.float32),training=False)
    return net


def _raw_variable(v):
    # Keras 3 variables wrap tf.Variable; TF/Keras 2 variables expose value().
    value = getattr(v,"value",None)
    return value if value is not None and not callable(value) else v


def train_checkpointed(c,X,F,unit,stage,path,progress):
    preliminary = stage == "preliminary"
    seed = stable_seed(unit["unit_seed"],stage)
    net = build_network(c,seed,preliminary)
    opt = tf.keras.optimizers.Adam(learning_rate=c["network"]["learning_rate"])
    # Build slots before restore so unmatched state is caught, rather than ignored.
    if hasattr(opt,"build"):
        opt.build(net.trainable_variables)
    elif hasattr(opt,"_create_all_weights"):
        opt._create_all_weights(net.trainable_variables)
    epoch = tf.Variable(0,dtype=tf.int64,trainable=False,name="completed_epochs")
    # Explicit variable list includes nontrainable/seed state exposed by Keras.
    ckpt = tf.train.Checkpoint(model=net,optimizer=opt,completed_epochs=epoch,
                               model_variables=[_raw_variable(v) for v in net.variables])
    directory = path/stage
    directory.mkdir(parents=True,exist_ok=True)
    manager = tf.train.CheckpointManager(ckpt,str(directory),max_to_keep=c["runtime"]["keep_checkpoint_generations"])
    if manager.latest_checkpoint:
        status = ckpt.restore(manager.latest_checkpoint)
        status.assert_existing_objects_matched()
        LOG.info("%s: restored %s epoch %d",unit["unit_id"],stage,int(epoch.numpy()))
    else:
        manager.save(checkpoint_number=0)
    n_epochs = c["fit"]["purify_epochs"] if preliminary else c["fit"]["epochs"]
    batch_size = c["fit"]["batch_size"]

    @tf.function(reduce_retracing=True)
    def step(x,y):
        with tf.GradientTape() as tape:
            forecast,reconstruction,_ = net(x,training=True)
            loss = (net.loss_w_forecast*tf.reduce_mean(tf.square(y-forecast))
                    +net.loss_w_recon*tf.reduce_mean(tf.square(x-reconstruction)))
            if net.losses:
                loss += tf.add_n(net.losses)
            tf.debugging.assert_all_finite(loss,"Nonfinite training loss")
        gradients = tape.gradient(loss,net.trainable_variables)
        pairs = [(g,v) for g,v in zip(gradients,net.trainable_variables) if g is not None]
        for g,_ in pairs:
            tf.debugging.assert_all_finite(g,"Nonfinite training gradient")
        opt.apply_gradients(pairs)
        return loss

    for e in range(int(epoch.numpy()),n_epochs):
        started = time.monotonic()
        permutation = np.random.default_rng(stable_seed(seed,"shuffle",e)).permutation(len(X))
        total = 0.
        for start in range(0,len(X),batch_size):
            index = permutation[start:start+batch_size]
            loss = float(step(tf.convert_to_tensor(X[index]),tf.convert_to_tensor(F[index])).numpy())
            total += loss*len(index)
        epoch.assign(e+1)
        if (e+1)%c["fit"]["checkpoint_every_epochs"] == 0 or e+1 == n_epochs:
            manager.save(checkpoint_number=e+1)
        state = {"unit_id":unit["unit_id"],"phase":stage,"epoch":e+1,"epochs_total":n_epochs,
                 "loss":total/len(X),"seconds":time.monotonic()-started,
                 "checkpoint":manager.latest_checkpoint}
        atomic_json(directory/"training_status.json",state)
        progress(state)
        LOG.info("%s %s epoch %d/%d loss=%.6g (%.1fs)",unit["unit_id"],stage,e+1,n_epochs,total/len(X),state["seconds"])
    return net


def predict_batched(net,X,batch_size):
    values = [[],[],[]]
    for start in range(0,len(X),batch_size):
        parts = net(tf.convert_to_tensor(X[start:start+batch_size]),training=False)
        for bucket,value in zip(values,parts):
            bucket.append(value.numpy())
    result = tuple(np.concatenate(v,axis=0) for v in values)
    if not all(np.isfinite(v).all() for v in result):
        raise FloatingPointError("Nonfinite network output.")
    return result


def fit_reference(c,unit,baseline,path,progress):
    path.mkdir(parents=True,exist_ok=True)
    X,F,_ = windows(baseline["train"],c["past_len"],c["horizon"])
    retained_path = path/"retained_indices.npz"
    if retained_path.exists():
        retained = load_npz(retained_path)["retained"]
    else:
        retained = np.arange(len(X),dtype=np.int64)
        errors = np.full(len(X),np.nan)
        if c["fit"]["purify"]:
            net0 = train_checkpointed(c,X,F,unit,"preliminary",path,progress)
            _,reconstruction,_ = predict_batched(net0,X,c["fit"]["inference_batch_size"])
            errors = np.mean((X-reconstruction)**2,axis=(1,2))
            candidates = np.flatnonzero(errors >= np.quantile(errors,c["fit"]["purify_q"]))
            cap = int(np.floor(c["fit"]["purify_max_remove"]*len(X)))
            # Stable tie handling, explicitly recorded; trim at most cap windows.
            excluded = candidates[np.argsort(-errors[candidates],kind="stable")[:cap]]
            retained = np.setdiff1d(retained,excluded)
            del net0,reconstruction
            tf.keras.backend.clear_session()
            gc.collect()
        atomic_npz(retained_path,retained=retained,preliminary_reconstruction_error=errors)
    if len(retained) < 2:
        raise ValueError("Purification left too few fitting windows.")
    net = train_checkpointed(c,X[retained],F[retained],unit,"joint",path,progress)
    eps = c["scoring"]["attribution_epsilon"]
    mean = X[retained].mean(axis=(0,1))
    std = X[retained].std(axis=(0,1),ddof=0)+eps
    atomic_npz(path/"attribution_reference.npz",mean=mean,std=std,retained=retained)
    return net,mean,std,len(retained)


class AttributionEngine:
    def __init__(self,c,net,mean,std,unit):
        self.c,self.net = c,net
        self.mean = np.asarray(mean,dtype=np.float32)
        self.std = np.maximum(std,c["scoring"]["attribution_epsilon"]).astype(np.float32)
        self.gradient_function = self._make_gradients(net)
        self.random_net = None
        if c["randomized_sanity"]:
            # New random initialization, never trained; uses the SAME observed departures.
            self.random_net = build_network(c,stable_seed(unit["unit_seed"],"randomized_sanity"))
            self.random_gradients = self._make_gradients(self.random_net)

    @staticmethod
    def _make_gradients(net):
        @tf.function(reduce_retracing=True)
        def fn(x):
            with tf.GradientTape() as tape:
                tape.watch(x)
                _,rec,_ = net(x,training=False)
                per_window = tf.reduce_mean(tf.square(x-rec),axis=(1,2))
                # Sum, NOT batch mean: each gradient has the original per-window scale.
                total = tf.reduce_sum(per_window)
            gradient = tape.gradient(total,x)
            if gradient is None:
                raise RuntimeError("Disconnected reconstruction gradients; no silent fallback is used.")
            sensitivity = tf.reduce_mean(tf.abs(gradient),axis=1)
            error = tf.reduce_mean(tf.square(x-rec),axis=1)
            tf.debugging.assert_all_finite(sensitivity,"Nonfinite attribution gradient")
            return sensitivity,error
        return fn

    def compute(self,X):
        names = ["CARESPM","Departure_only","Sensitivity_only","Reconstruction_error"]
        if self.random_net is not None:
            names += ["Randomized_CARESPM"]
        outputs = {k:[] for k in names}
        bs = self.c["fit"]["inference_batch_size"]
        for i in range(0,len(X),bs):
            bx = X[i:i+bs]
            tensor = tf.convert_to_tensor(bx,dtype=tf.float32)
            sensitivity,error = self.gradient_function(tensor)
            g = sensitivity.numpy()
            delta = np.abs(bx.mean(axis=1)-self.mean)/self.std
            outputs["CARESPM"].append(delta*g)
            outputs["Departure_only"].append(delta)
            outputs["Sensitivity_only"].append(g)
            # Prespecified scale-comparable error comparator, not a changed CARESPM rule.
            outputs["Reconstruction_error"].append(error.numpy()/self.std**2)
            if self.random_net is not None:
                rg,_ = self.random_gradients(tensor)
                outputs["Randomized_CARESPM"].append(delta*rg.numpy())
        result = {k:np.concatenate(v,axis=0) for k,v in outputs.items()}
        if not all(np.isfinite(v).all() for v in result.values()):
            raise FloatingPointError("Nonfinite attribution output.")
        return result
