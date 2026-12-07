"""MAP fits and likelihood curvature for model comparison and identifiability.

NUTS gives the reported posterior; MAP is used where many refits are needed
(variant comparison, simulation-based recovery).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.infer.util import initialize_model
from scipy.optimize import minimize

from .model import model

jax.config.update("jax_enable_x64", True)


def map_fit(counts: dict[str, jnp.ndarray], variant: str = "full", seed: int = 0, maxiter: int = 5000,
            *, block_scale: float = 1.0, base_scale: float = 2.5):
    """Posterior mode in the unconstrained space. Returns (constrained sites dict, info)."""
    info = initialize_model(jax.random.PRNGKey(seed), model, model_args=(counts, variant),
                            model_kwargs={"block_scale": block_scale, "base_scale": base_scale})
    flat0, unravel = jax.flatten_util.ravel_pytree(info.param_info.z)
    potential = jax.jit(lambda x: info.potential_fn(unravel(x)))
    grad = jax.jit(jax.grad(lambda x: info.potential_fn(unravel(x))))
    res = minimize(lambda x: float(potential(jnp.asarray(x))), np.asarray(flat0) * 0.0,
                   jac=lambda x: np.asarray(grad(jnp.asarray(x))), method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxfun": maxiter * 2})
    z = unravel(jnp.asarray(res.x))
    constrained = info.postprocess_fn(z)
    return {k: np.asarray(v) for k, v in constrained.items()}, {"fun": float(res.fun), "success": bool(res.success),
                                                                  "nit": int(res.nit), "unravel": unravel,
                                                                  "x": res.x, "init": info}
