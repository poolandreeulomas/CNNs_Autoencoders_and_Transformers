#Imports
import jax
import jax.numpy as jnp
from flax import nnx


class Sampling(nnx.Module):

    """
    Sampling layer using the reparameterization trick.

    Given mean `mu` and log-variance `log_var`, returns

        z = mu + exp(0.5 * log_var) * epsilon

    where epsilon ~ N(0, I).

    Example:
        mu = jnp.array([[0.0, 0.0]])
        log_var = jnp.array([[0.0, 0.0]])

        sampling_layer = Sampling(rngs=nnx.Rngs(sampling=0))
        sampled_output = sampling_layer([mu, log_var])
    """

    def __init__(self, *, rngs: nnx.Rngs):
        self.rngs = rngs

    def __call__(self, mean, logvar):
        key = self.rngs.params() # This is the minimal working version. Best practice is to generate a separate key at the nnx.Rngs init.
        eps = jax.random.normal(key, shape=mean.shape)
        std = jnp.exp(0.5 * logvar)
        z = mean + std * eps
        return z
    
