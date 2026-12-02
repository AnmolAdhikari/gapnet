"""Keras 3 building blocks for GapNet (backend agnostic: TensorFlow, PyTorch, JAX)."""

from __future__ import annotations

import keras
from keras import ops


@keras.saving.register_keras_serializable(package="gapnet")
class SharedFeatureNets(keras.layers.Layer):
    """One small MLP per feature, evaluated in parallel.

    Input ``(batch, p)`` -> output ``(batch, p)`` where column ``j`` is ``f_j(x_j)``.
    """

    def __init__(self, hidden=(32, 32), **kwargs):
        super().__init__(**kwargs)
        self.hidden = tuple(int(h) for h in hidden)

    def build(self, input_shape):
        p = int(input_shape[-1])
        init = keras.initializers.GlorotUniform()
        h0 = self.hidden[0]
        self.w_in = self.add_weight(shape=(p, h0), initializer=keras.initializers.RandomNormal(stddev=1.0),
                                    name="w_in")
        self.b_in = self.add_weight(shape=(p, h0), initializer=keras.initializers.RandomUniform(-1.5, 1.5),
                                    name="b_in")
        self.w_hid, self.b_hid = [], []
        for i, (a, b) in enumerate(zip(self.hidden[:-1], self.hidden[1:], strict=True)):
            self.w_hid.append(self.add_weight(shape=(p, a, b), initializer=init, name=f"w_h{i}"))
            self.b_hid.append(self.add_weight(shape=(p, b), initializer="zeros", name=f"b_h{i}"))
        self.w_out = self.add_weight(shape=(p, self.hidden[-1]), initializer=init, name="w_out")

    def call(self, x):
        h = ops.silu(ops.expand_dims(x, -1) * self.w_in + self.b_in)
        for w, b in zip(self.w_hid, self.b_hid, strict=True):
            h = ops.silu(ops.einsum("bpi,pio->bpo", h, w) + b)
        return ops.einsum("bph,ph->bp", h, self.w_out)

    def get_config(self):
        return {**super().get_config(), "hidden": list(self.hidden)}


@keras.saving.register_keras_serializable(package="gapnet")
class GroupGapNets(keras.layers.Layer):
    """Per-feature group deviations ``delta_j(x_j, e_g)``.

    Each feature has a small network whose input is the feature value and the
    learned embedding of the person's group. Its output is how that group's
    effect curve differs from the shared one. A penalty on the size of the
    deviations shrinks gaps towards zero unless the data supports them.
    """

    def __init__(self, hidden=16, penalty=1.0, **kwargs):
        super().__init__(**kwargs)
        self.hidden = int(hidden)
        self.penalty = float(penalty)

    def build(self, input_shape):
        x_shape, e_shape = input_shape
        p, e = int(x_shape[-1]), int(e_shape[-1])
        h = self.hidden
        init = keras.initializers.GlorotUniform()
        self.v_in = self.add_weight(shape=(p, h), initializer=keras.initializers.RandomNormal(stddev=1.0),
                                    name="v_in")
        self.u_in = self.add_weight(shape=(p, e, h), initializer=init, name="u_in")
        self.c_in = self.add_weight(shape=(p, h), initializer=keras.initializers.RandomUniform(-1.5, 1.5),
                                    name="c_in")
        self.v_out = self.add_weight(shape=(p, h), initializer=init, name="v_out")
        self.u_out = self.add_weight(shape=(p, e), initializer="zeros", name="u_out")

    def call(self, inputs):
        x, e = inputs
        h = ops.silu(ops.expand_dims(x, -1) * self.v_in + ops.einsum("be,peh->bph", e, self.u_in) + self.c_in)
        delta = ops.einsum("bph,ph->bp", h, self.v_out) + ops.einsum("be,pe->bp", e, self.u_out)
        if self.penalty > 0:
            self.add_loss(self.penalty * ops.mean(ops.square(delta)))
        return delta

    def get_config(self):
        return {**super().get_config(), "hidden": self.hidden, "penalty": self.penalty}


@keras.saving.register_keras_serializable(package="gapnet")
class GapNetModel(keras.Model):
    """eta = bias + b_group + sum_j [ f_j(x_j) + delta_j(x_j, group) ]"""

    def __init__(self, n_features, n_groups, hidden=(32, 32), gap_hidden=16, embed_dim=4,
                 gap_penalty=1.0, **kwargs):
        super().__init__(**kwargs)
        self.n_features = int(n_features)
        self.n_groups = int(n_groups)
        self.hidden = tuple(hidden)
        self.gap_hidden = int(gap_hidden)
        self.embed_dim = int(embed_dim)
        self.gap_penalty = float(gap_penalty)
        self.shared = SharedFeatureNets(self.hidden, name="shared")
        self.gaps = GroupGapNets(self.gap_hidden, self.gap_penalty, name="gaps")
        self.embed = keras.layers.Embedding(self.n_groups, self.embed_dim, name="group_embedding",
                                            embeddings_initializer=keras.initializers.RandomNormal(stddev=0.5))
        self.group_bias = keras.layers.Embedding(self.n_groups, 1, name="group_bias",
                                                 embeddings_initializer="zeros")
        self.bias = self.add_weight(shape=(), initializer="zeros", name="bias")

    def contributions(self, x, g):
        """Per-feature contributions ``f_j + delta_j`` (batch, p) and group bias (batch,)."""
        e = self.embed(g)
        contrib = self.shared(x) + self.gaps([x, e])
        gb = ops.squeeze(self.group_bias(g), -1)
        return contrib, gb

    def call(self, inputs):
        x, g = inputs
        contrib, gb = self.contributions(x, g)
        return ops.sum(contrib, axis=-1) + gb + self.bias

    def get_config(self):
        return {**super().get_config(), "n_features": self.n_features, "n_groups": self.n_groups,
                "hidden": list(self.hidden), "gap_hidden": self.gap_hidden, "embed_dim": self.embed_dim,
                "gap_penalty": self.gap_penalty}
