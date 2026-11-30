"""Model loading and inference (TensorFlow + scikit-learn)."""
import os, json
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
from text_utils import Encoder

class MaskedPool(layers.Layer):
    """Additive attention over character positions; padding positions get zero weight."""
    def __init__(self, mode="attn", use_mask=True, **kw):
        super().__init__(**kw)
        self.mode, self.use_mask = mode, use_mask
        self.score = layers.Dense(1, activation="tanh")
    def build(self, input_shape):
        self.score.build(input_shape[0]); super().build(input_shape)
    def call(self, inputs):
        x, m = inputs
        s = tf.squeeze(self.score(x), -1)
        s = tf.where(m > 0.5, s, tf.fill(tf.shape(s), -1e9))
        w = tf.nn.softmax(s, axis=-1)
        return tf.reduce_sum(x * tf.expand_dims(w, -1), axis=1)
    def compute_output_shape(self, input_shape):
        return (input_shape[0][0], input_shape[0][2])

def build_phononet(max_len, vocab_size, num_classes, embed_dim=64):
    inp = layers.Input(shape=(max_len,), dtype="int32", name="chars")
    m = layers.Lambda(lambda t: tf.cast(tf.not_equal(t, 0), tf.float32), name="mask")(inp)
    x = layers.Embedding(vocab_size, embed_dim, name="embed")(inp)
    convs = [layers.Conv1D(64, k, padding="same", activation="relu", name=f"conv{k}")(x) for k in (3, 4, 5)]
    x = layers.SpatialDropout1D(0.2, name="sdrop")(layers.Concatenate(name="concat")(convs))
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True), name="bilstm")(x)
    ctx = MaskedPool("attn", True, name="pool")([x, m])
    ctx = layers.Dropout(0.3, name="drop")(layers.Dense(64, activation="relu", name="dense")(ctx))
    return keras.Model(inp, layers.Dense(num_classes, name="logits")(ctx))

def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True); e = np.exp(z); return e / e.sum(axis=-1, keepdims=True)

class PhonoNetBundle:
    def __init__(self, export_dir):
        self.cfg = json.load(open(os.path.join(export_dir, "config.json"), encoding="utf-8"))
        self.enc = Encoder(os.path.join(export_dir, "encoder.json"))
        self.model = build_phononet(self.cfg["max_len"], self.cfg["vocab_size"], self.cfg["num_classes"])
        w = np.load(os.path.join(export_dir, "phononet_weights.npz"))
        self.model.set_weights([w[f"arr_{i}"] for i in range(len(w.files))])
        self.seq_model = keras.Model(self.model.input, self.model.get_layer("bilstm").output)
        self.score_w, self.score_b = self.model.get_layer("pool").score.get_weights()

    def predict_proba(self, texts):
        ids = np.vstack([self.enc.encode(t)[0] for t in texts])
        return _softmax(self.model(ids, training=False).numpy())

    def details(self, text):
        """Everything needed to explain one prediction step by step."""
        ids, n = self.enc.encode(text)
        logits = self.model(ids, training=False).numpy()[0]
        kept = ids[0][:n] if self.enc.pad_side == "post" else ids[0][self.enc.max_len - n:]
        return {"ids": [int(i) for i in kept], "n": n, "logits": logits, "probs": _softmax(logits[None])[0]}

    def layer_table(self):
        rows = []
        for l in self.model.layers:
            try:
                shp = str(tuple(l.output.shape))
            except Exception:
                shp = "-"
            rows.append({"Layer": l.name, "Type": l.__class__.__name__, "Output shape": shp, "Parameters": int(l.count_params())})
        return rows

    def attention(self, text):
        """One attention weight per kept character of the post."""
        ids, n = self.enc.encode(text)
        seq = self.seq_model(ids, training=False).numpy()[0]               # (T, 128)
        s = np.tanh(seq @ self.score_w + self.score_b)[:, 0]
        s = np.where(ids[0] != 0, s, -1e9)
        w = np.exp(s - s.max()); w /= w.sum()
        start = 0 if self.enc.pad_side == "post" else self.enc.max_len - n
        return w[start:start + n]

class TfidfBundle:
    def __init__(self, export_dir):
        self.vec, self.clf = joblib.load(os.path.join(export_dir, "tfidf_char_lr.joblib"))
    def predict_proba(self, texts):
        return self.clf.predict_proba(self.vec.transform(texts))