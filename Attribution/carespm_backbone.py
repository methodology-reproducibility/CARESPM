"""Single-pass CARESPM backbone copied from the user-supplied CARESPM(3).py.
No future-conditioned residual refinement is used here. Model classes below
are preserved verbatim; training/checkpoint orchestration is in tf_engine.py.
See PROVENANCE.json and README.md for changes to the experimental protocol.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers

class PositionalEncoding(layers.Layer):
    def __init__(self, max_len, d_model):
        super().__init__()
        pos = np.arange(max_len)[:, None]
        i = np.arange(d_model)[None, :]
        angle_rates = 1 / np.power(10000, (2 * (i // 2)) / d_model)
        angle = pos * angle_rates
        pe = np.zeros((max_len, d_model))
        pe[:, 0::2] = np.sin(angle[:, 0::2])
        pe[:, 1::2] = np.cos(angle[:, 1::2])
        self.pe = tf.constant(pe, dtype=tf.float32)

    def call(self, x):
        return x + self.pe[: tf.shape(x)[1]]

class TransformerEncoder(layers.Layer):
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model)
        self.ff = tf.keras.Sequential(
            [layers.Dense(ff_dim, activation="relu"), layers.Dense(d_model)]
        )
        self.ln1 = layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = layers.LayerNormalization(epsilon=1e-6)
        self.do1 = layers.Dropout(dropout)
        self.do2 = layers.Dropout(dropout)

    def call(self, x, training=False):
        att = self.attn(x, x)
        att = self.do1(att, training=training)
        out1 = self.ln1(x + att)
        ff = self.ff(out1)
        ff = self.do2(ff, training=training)
        return self.ln2(out1 + ff)

class CARESPM_Backbone(Model):
    def __init__(
        self,
        past_len,
        horizon,
        n_features,
        d_model=64,
        num_heads=4,
        ff_dim=128,
        lstm_units=16,
        dropout=0.1,
        loss_w_y1=0.2,
        loss_w_y2=0.8,
        loss_w_recon=0.5,
        latent_l2=0.0,
    ):
        super().__init__()
        self.past_len = int(past_len)
        self.horizon = int(horizon)
        self.n_features = int(n_features)

        # ``loss_w_y1`` and ``loss_w_y2`` are legacy public arguments kept
        # so existing experiment scripts continue to run unchanged. With the
        # refinement branch removed, their sum is the single forecast weight.
        self.loss_w_y1 = float(loss_w_y1)
        self.loss_w_y2 = float(loss_w_y2)
        self.loss_w_forecast = self.loss_w_y1 + self.loss_w_y2
        self.loss_w_recon = float(loss_w_recon)
        self.latent_l2 = float(latent_l2)

        self.ln_in = layers.LayerNormalization(epsilon=1e-6)
        self.conv1 = layers.Conv1D(64, 3, padding="same", activation="relu")
        self.conv2 = layers.Conv1D(64, 3, padding="same", activation="relu")
        self.to_d = layers.Dense(d_model)

        self.pe = PositionalEncoding(self.past_len, d_model)
        self.trans = TransformerEncoder(d_model, num_heads, ff_dim, dropout=dropout)
        self.pool_t = layers.GlobalAveragePooling1D()

        self.lstm = layers.Bidirectional(
            layers.LSTM(lstm_units, return_sequences=True, dropout=dropout)
        )
        self.pool_l = layers.GlobalAveragePooling1D()

        self.concat = layers.Concatenate()
        self.dense_z = layers.Dense(ff_dim, activation="relu")
        self.z_drop = layers.Dropout(dropout)

        self.head_y1 = layers.Dense(self.horizon * self.n_features)
        self.head_recon = layers.Dense(self.past_len * self.n_features)

        self.reshape_y = layers.Reshape((self.horizon, self.n_features))
        self.reshape_x = layers.Reshape((self.past_len, self.n_features))

        self.loss_tracker = tf.keras.metrics.Mean(name="loss")

    @property
    def metrics(self):
        return [self.loss_tracker]

    def set_loss_weights(self, w_y1, w_y2, w_recon, latent_l2=None):
        """Set loss weights while preserving the legacy public signature.

        The refinement branch no longer exists. ``w_y1`` and ``w_y2`` are
        therefore combined into one forecast-loss weight so that existing
        configurations such as ``0.2 + 0.8`` retain a total forecast weight of
        ``1.0``.
        """
        self.loss_w_y1 = float(w_y1)
        self.loss_w_y2 = float(w_y2)
        self.loss_w_forecast = self.loss_w_y1 + self.loss_w_y2
        self.loss_w_recon = float(w_recon)
        if latent_l2 is not None:
            self.latent_l2 = float(latent_l2)

    def encode(self, x, training=False):
        x = self.ln_in(x)
        x = self.conv1(x)
        x = self.conv2(x)
        xd = self.to_d(x)

        xt = self.pe(xd)
        xt = self.trans(xt, training=training)
        ht = self.pool_t(xt)

        xl = self.lstm(xd, training=training)
        hl = self.pool_l(xl)

        z = self.concat([ht, hl])
        z = self.dense_z(z)
        z = self.z_drop(z, training=training)

        if self.latent_l2 > 0:
            self.add_loss(self.latent_l2 * tf.reduce_mean(tf.square(z)))

        return z

    def call(self, x, training=False):
        z = self.encode(x, training=training)
        y1 = self.reshape_y(self.head_y1(z))
        rec = self.reshape_x(self.head_recon(z))
        return y1, rec, z

    def train_step(self, data):
        x, targets = data
        y_true = targets["target"]
        x_true = targets["recon"]

        with tf.GradientTape() as tape:
            y1, rec, z = self(x, training=True)

            forecast_loss = tf.reduce_mean(tf.square(y_true - y1))
            recon_loss = tf.reduce_mean(tf.square(x_true - rec))

            loss = (
                self.loss_w_forecast * forecast_loss
                + self.loss_w_recon * recon_loss
            )
            if self.losses:
                loss += tf.add_n(self.losses)

        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}
