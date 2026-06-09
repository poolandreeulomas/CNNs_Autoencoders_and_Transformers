import jax
import jax.numpy as jnp
from flax import nnx


def dp_attn(q, k, v):

    dk = q.shape[-1]

    scores = jnp.matmul(
        q,
        jnp.swapaxes(k, -2, -1)
    )

    scores = scores / jnp.sqrt(dk)

    weights = jax.nn.softmax(
        scores,
        axis=-1
    )

    context_vecs = jnp.matmul(
        weights,
        v
    )

    return context_vecs


class MultiHeadAttention(nnx.Module):

    def __init__(self, cfg, *, rngs):

        D = 64
        self.H = 4

        assert D % self.H == 0

        self.Wq = nnx.Linear(
            in_features=D,
            out_features=D,
            use_bias=False,
            rngs=rngs
        )

        self.Wk = nnx.Linear(
            in_features=D,
            out_features=D,
            use_bias=False,
            rngs=rngs
        )

        self.Wv = nnx.Linear(
            in_features=D,
            out_features=D,
            use_bias=False,
            rngs=rngs
        )

        self.Wo = nnx.Linear(
            in_features=D,
            out_features=D,
            use_bias=False,
            rngs=rngs
        )

    def __call__(self, x):

        q = self.Wq(x)
        k = self.Wk(x)
        v = self.Wv(x)

        B, T, D = q.shape

        H = self.H
        dk = D // H

        q = q.reshape(
            B,
            T,
            H,
            dk
        ).transpose(0,2,1,3)

        k = k.reshape(
            B,
            T,
            H,
            dk
        ).transpose(0,2,1,3)

        v = v.reshape(
            B,
            T,
            H,
            dk
        ).transpose(0,2,1,3)

        # ====================================================
        # YOUR ATTENTION IMPLEMENTATION
        # ====================================================

        context_vecs = dp_attn(
            q,
            k,
            v
        )

        # ====================================================

        context_vecs = (
            context_vecs
            .transpose(0,2,1,3)
            .reshape(B, T, D)
        )

        return self.Wo(
            context_vecs
        )