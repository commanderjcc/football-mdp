"""Fit the Bayesian scrimmage kernel with NUTS and save posterior draws.

uv run --group bayes python scripts/kernel/fit.py --seasons 2021 2022 2023 --out data/kernel/posterior_train.npz
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax  # noqa: E402
import numpy as np  # noqa: E402
import numpyro  # noqa: E402
from numpyro.diagnostics import summary  # noqa: E402
from numpyro.infer import MCMC, NUTS  # noqa: E402

from football_transition.kernel import data  # noqa: E402
from football_transition.kernel.model import as_jax, model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/dataset/scrimmage.parquet")
    ap.add_argument("--seasons", type=int, nargs="+", default=list(data.SPLITS["train"]))
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/kernel/posterior_train.npz"))
    args = ap.parse_args()

    numpyro.set_host_device_count(args.chains)
    df = data.load(args.dataset, tuple(args.seasons))
    counts = data.counts(df)
    print(f"{len(df)} snaps from {args.seasons}")
    mcmc = MCMC(NUTS(model, target_accept_prob=0.9), num_warmup=args.warmup, num_samples=args.samples,
                num_chains=args.chains, chain_method="parallel", progress_bar=False)
    start = time.time()
    mcmc.run(jax.random.PRNGKey(args.seed), as_jax(counts), extra_fields=("diverging", "num_steps"))
    jax.block_until_ready(mcmc.get_samples())
    elapsed = time.time() - start
    grouped = mcmc.get_samples(group_by_chain=True)
    stats = summary({k: np.asarray(v) for k, v in grouped.items()}, group_by_chain=True)
    rhat = np.concatenate([np.ravel(v["r_hat"]) for v in stats.values()])
    ess = np.concatenate([np.ravel(v["n_eff"]) for v in stats.values()])
    divergences = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    diag = {
        "seasons": args.seasons, "snaps": len(df), "chains": args.chains, "warmup": args.warmup,
        "samples": args.samples, "seconds": round(elapsed, 1), "divergences": divergences, "mean_steps": float(np.asarray(mcmc.get_extra_fields()["num_steps"]).mean()),
        "max_rhat": float(np.nanmax(rhat)), "min_ess": float(np.nanmin(ess)),
        "n_parameters": int(sum(np.prod(v.shape[2:]) for k, v in grouped.items() if "_z_" in k or "_sd_" in k
                                or k.endswith("_base"))),
    }
    print(json.dumps(diag, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    flat = mcmc.get_samples()
    np.savez_compressed(args.out, **{k: np.asarray(v) for k, v in flat.items()})
    args.out.with_suffix(".json").write_text(json.dumps(diag, indent=1))


if __name__ == "__main__":
    main()
