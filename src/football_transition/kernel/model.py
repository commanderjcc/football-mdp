"""Hierarchical Bayesian scrimmage kernel fit by NUTS on weighted counts.

For offense call o, defense call d and field band f, each categorical law has
logits  eta = base + A[o] + B[d] + AB[o,d] + OF[o,f] + C[f]  (a Bayesian ANOVA).
Every effect block has a half-normal scale, so sparse cells (Prevent, screens in
the red zone) shrink toward the main effects. Field-band effects follow a random
walk over the ordered bands. Only the cell-by-band logits enter the likelihood;
the decomposition into blocks is identified by the prior alone, which the
identifiability analysis makes explicit.

Components:
  mechanism  play / incomplete / sack / interception / fumble_lost
  play gain  17 yardage bins on an integer-yard grid. Touchdowns are the upper
             tail P(G >= y) and safeties the lower tail P(G <= y - 100), so
             scoring probabilities come from the same law as ordinary gains.
  sack gain  5 bins (<= 0 yards) by offense call, with the same safety tail.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from .data import BIN_OF_GAIN, BIN_SHAPE, GAIN_MIN, MECHANISMS, N_BANDS, N_BINS, SACK_BINS, Counts, band_of

PLAY_REF_BIN = 4  # 0 yards
SACK_REF_BIN = 2  # -5..-2 yards
YARDLINES = np.arange(1, 100)
BAND_OF_Y = band_of(YARDLINES)
EPS = 1e-12


def anova_logits(name: str, k: int, *, offense: bool = True, defense: bool = True,
                 interaction: bool = True, offense_band: bool = True, block_scale: float = 1.0, base_scale: float = 2.5) -> jnp.ndarray:
    """(4, 4, bands, k) free logits for one categorical law."""
    base = numpyro.sample(f"{name}_base", dist.Normal(0.0, base_scale).expand([k]).to_event(1))
    eta = jnp.broadcast_to(base, (4, 4, N_BANDS, k))

    def block(tag: str, shape: tuple[int, ...]) -> jnp.ndarray:
        scale = numpyro.sample(f"{name}_sd_{tag}", dist.HalfNormal(block_scale).expand([k]).to_event(1))
        z = numpyro.sample(f"{name}_z_{tag}", dist.Normal(0.0, 1.0).expand([*shape, k]).to_event(len(shape) + 1))
        return numpyro.deterministic(f"{name}_{tag}", z * scale)

    if offense:
        eta = eta + block("off", (4,))[:, None, None, :]
    if defense:
        eta = eta + block("def", (4,))[None, :, None, :]
    if interaction:
        eta = eta + block("off_def", (4, 4))[:, :, None, :]
    if offense_band:
        eta = eta + block("off_band", (4, N_BANDS))[:, None, :, :]
    steps = block("band_step", (N_BANDS,))
    walk = jnp.cumsum(steps, axis=0)
    eta = eta + numpyro.deterministic(f"{name}_band", walk - walk.mean(axis=0))[None, None, :, :]
    return eta


def with_reference(free: jnp.ndarray, ref: int) -> jnp.ndarray:
    zeros = jnp.zeros((*free.shape[:-1], 1))
    return jnp.concatenate([free[..., :ref], zeros, free[..., ref:]], axis=-1)


def integer_pmf(log_pi: jnp.ndarray, n_bins: int) -> jnp.ndarray:
    """Spread each bin's mass over its integer yards (``BIN_SHAPE``) on the full grid (..., 130)."""
    pmf = jnp.exp(log_pi[..., np.minimum(BIN_OF_GAIN, n_bins - 1)]) * BIN_SHAPE
    return jnp.where(BIN_OF_GAIN < n_bins, pmf, 0.0)


UP_IDX = YARDLINES - GAIN_MIN  # grid index of gain == y
LO_RAW = YARDLINES - 100 - GAIN_MIN  # grid index of gain == y - 100


def tail_probs(pmf: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """P(G >= y) and P(G <= y - 100) for y = 1..99, axes (..., 99) using each y's field band."""
    upper = jnp.flip(jnp.cumsum(jnp.flip(pmf, -1), -1), -1)
    lower = jnp.cumsum(pmf, -1)
    up = upper[..., BAND_OF_Y, UP_IDX]
    lo = jnp.where(LO_RAW >= 0, lower[..., BAND_OF_Y, np.clip(LO_RAW, 0, None)], 0.0)
    return up, lo


def tail_logprobs(pmf: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    up, lo = tail_probs(pmf)
    return jnp.log(up + EPS), jnp.log(lo + EPS)


SACK_KW = {"defense": False, "interaction": False, "offense_band": False}
VARIANTS = {
    "full": {},
    "offense_only": {"defense": False, "interaction": False},
    "field_only": {"offense": False, "defense": False, "interaction": False, "offense_band": False},
}


def model(c: dict[str, jnp.ndarray], variant: str = "full", *,
          block_scale: float = 1.0, base_scale: float = 2.5) -> None:
    kw = VARIANTS[variant]
    prior_kw = {"block_scale": block_scale, "base_scale": base_scale}
    # Mechanism
    mech = with_reference(anova_logits("mech", len(MECHANISMS) - 1, **kw, **prior_kw), 0)
    numpyro.factor("mech_ll", jnp.sum(c["mechanism"] * jax.nn.log_softmax(mech, -1)))

    # Ball-carrier gain with goal-line censoring
    play = jax.nn.log_softmax(with_reference(anova_logits("gain", N_BINS - 1, **kw, **prior_kw), PLAY_REF_BIN), -1)
    log_td, log_safety = tail_logprobs(integer_pmf(play, N_BINS))
    numpyro.factor("gain_ll", jnp.sum(c["play_bins"] * play)
                   + jnp.sum(c["play_td"][:, :, 1:] * log_td)
                   + jnp.sum(c["play_safety"][:, :, 1:] * log_safety))

    # Sack depth by offense call and field band
    sack = jax.nn.log_softmax(with_reference(
        anova_logits("sack", SACK_BINS - 1, **(SACK_KW | {k: False for k in kw}), **prior_kw),
        SACK_REF_BIN), -1)
    _, log_sack_safety = tail_logprobs(integer_pmf(sack, SACK_BINS))
    numpyro.factor("sack_ll", jnp.sum(c["sack_bins"] * sack) + jnp.sum(c["sack_safety"][:, :, 1:] * log_sack_safety))


def as_jax(counts: Counts) -> dict[str, jnp.ndarray]:
    return {k: jnp.asarray(v) for k, v in counts.__dict__.items() if isinstance(v, np.ndarray)}


def cell_probabilities(samples: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Posterior draws of the cell laws: mech (S,4,4,B,5), gain (S,4,4,B,17), sack (S,4,4,B,5)."""
    keys = [k for k in samples if k.endswith("_base") or "_sd_" in k or "_z_" in k]
    result = jax.vmap(_all_probs)({k: jnp.asarray(samples[k]) for k in keys})
    return {k: np.asarray(v) for k, v in result.items()}


def _rebuild(d: dict[str, jnp.ndarray], name: str, k: int, *, offense: bool = True, defense: bool = True,
             interaction: bool = True, offense_band: bool = True) -> jnp.ndarray:
    eta = jnp.broadcast_to(d[f"{name}_base"], (4, 4, N_BANDS, k))
    offense = offense and f"{name}_z_off" in d
    defense = defense and f"{name}_z_def" in d
    interaction = interaction and f"{name}_z_off_def" in d
    offense_band = offense_band and f"{name}_z_off_band" in d
    if offense:
        eta = eta + (d[f"{name}_z_off"] * d[f"{name}_sd_off"])[:, None, None, :]
    if defense:
        eta = eta + (d[f"{name}_z_def"] * d[f"{name}_sd_def"])[None, :, None, :]
    if interaction:
        eta = eta + (d[f"{name}_z_off_def"] * d[f"{name}_sd_off_def"])[:, :, None, :]
    if offense_band:
        eta = eta + (d[f"{name}_z_off_band"] * d[f"{name}_sd_off_band"])[:, None, :, :]
    walk = jnp.cumsum(d[f"{name}_z_band_step"] * d[f"{name}_sd_band_step"], axis=0)
    return eta + (walk - walk.mean(axis=0))[None, None, :, :]


def _all_probs(d: dict[str, jnp.ndarray]) -> dict[str, jnp.ndarray]:
    return {
        "mech": jax.nn.softmax(with_reference(_rebuild(d, "mech", len(MECHANISMS) - 1), 0), -1),
        "gain": jax.nn.softmax(with_reference(_rebuild(d, "gain", N_BINS - 1), PLAY_REF_BIN), -1),
        "sack": jax.nn.softmax(with_reference(_rebuild(d, "sack", SACK_BINS - 1, **SACK_KW), SACK_REF_BIN), -1),
    }
