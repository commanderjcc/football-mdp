import numpy as np
import pandas as pd
import pytest

from football_transition.mdp_optimized.offensive_actions.latent_pass_depth import (
    Evidence,
    fit_latent_pass_depth,
    weighted_pass_rows,
)


def test_em_recovers_evidence_direction_with_hidden_anchors():
    anchors = np.array([0.0] * 12 + [1.0] * 12 + [np.nan] * 13)
    design = np.ones((len(anchors), 1))
    channel = Evidence(
        "example",
        np.array([0] * 12 + [1] * 12 + [1] * 10 + [0, 1, -1]),
        np.zeros(len(anchors), dtype=int),
        (1, 2),
    )
    fit = fit_latent_pass_depth(design, (channel,), anchors)
    assert fit.converged
    hidden = np.full(len(anchors), np.nan)
    p = fit.predict(design, (channel,), hidden)
    assert 0 < p[-3] < p[-1] < p[-2] < 1
    # Even with asymmetric unlabelled evidence, the no-evidence prediction
    # stays at the prevalence of the training anchors.
    assert p[-1] == pytest.approx(0.5)
    np.testing.assert_array_equal(fit.predict(design, (channel,), anchors)[:24], anchors[:24])
    stressed = fit.predict(design, (channel,), anchors, odds_multiplier=2)
    assert stressed[-1] == pytest.approx(2 / 3)


def test_soft_kernel_rows_preserve_outcomes_and_play_mass():
    rows = pd.DataFrame({"play_id": [1, 2, 3], "p_deep": [0.0, 0.3, 1.0], "yards": [-4, 12, 0]})
    weighted = weighted_pass_rows(rows)
    weights = weighted.pivot(index="play_id", columns="offense_action", values="weight")
    assert weights.deep_pass.tolist() == rows.p_deep.tolist()
    assert weights.sum(axis=1).tolist() == [1, 1, 1]
    assert weighted.groupby("play_id").yards.first().tolist() == rows.yards.tolist()
    with pytest.raises(ValueError, match="finite probability"):
        weighted_pass_rows(rows.assign(p_deep=np.nan))
