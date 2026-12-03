"""Train play-call imputers on BDB weeks 1–6, score weeks 7–9 once and label 2021–2024 nflverse plays.

Follows ``reports/playcall-imputation/protocol.md``. Inputs are local, Git-ignored copies:

- ``--labels``: ``offense.parquet`` and ``defense.parquet`` (plus JSON sidecars) from
  ``export_bdb_playcall_labels.py``.
- ``--nflverse-root``: ``play_by_play_<season>.parquet`` and ``pbp_participation_<season>.parquet``, 2021–2024.
- ``--ftn-root``: ``ftn_charting_<season>.parquet``, 2022–2024.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from football_transition.mdp_optimized.playcall_imputation import matchups
from football_transition.mdp_optimized.playcall_imputation import nflverse_ftn_boosted_trees as imputer
from football_transition.tracking import digest, write_json

SEASONS = (2021, 2022, 2023, 2024)
FTN_SEASONS = (2022, 2023, 2024)
NEW_PROVIDER_SEASONS = (2023, 2024)
DEVELOPMENT, HOLDOUT = range(1, 7), range(7, 10)
SIDES = {
    "defense": ("defensive_action", imputer.DEFENSIVE_ACTIONS),
    "offense": ("offensive_action", imputer.OFFENSIVE_ACTIONS),
}
REPLICATES, SEED = 2000, 22
SHIFT_POINTS = 0.10


def season_fields(nflverse_root: Path, ftn_root: Path, season: int) -> tuple[pd.DataFrame, list[Path]]:
    if season not in SEASONS:
        raise ValueError(f"Season {season} is outside 2021–2024")
    paths = [
        nflverse_root / f"play_by_play_{season}.parquet", nflverse_root / f"pbp_participation_{season}.parquet",
    ]
    pbp = pd.read_parquet(paths[0], columns=imputer.PBP_FIELDS)
    participation = pd.read_parquet(paths[1], columns=imputer.PARTICIPATION_FIELDS)
    ftn = None
    if season in FTN_SEASONS:
        paths.append(ftn_root / f"ftn_charting_{season}.parquet")
        ftn = pd.read_parquet(paths[-1], columns=imputer.FTN_FIELDS)
    fields = imputer.every_season_fields(pbp, participation, ftn)
    if not fields.season.eq(season).all():
        raise ValueError(f"Rows outside season {season}")
    return fields, paths


def labeled_rows(fields: pd.DataFrame, labels: pd.DataFrame, column: str) -> tuple[pd.DataFrame, dict]:
    joined = labels.merge(fields, on=imputer.PLAY_KEY, how="left", validate="one_to_one", suffixes=("", "_pbp"))
    known = joined[column].notna()
    clean = joined.season.notna()
    counts = {
        "bdb_plays": len(labels), "unknown_label": int((~known).sum()),
        "known_but_not_clean_in_nflverse": int((known & ~clean).sum()),
    }
    rows = joined.loc[known & clean].reset_index(drop=True)
    if not rows.week.eq(rows.week_pbp).all():
        raise ValueError("BDB and nflverse weeks disagree")
    counts["rows"] = len(rows)
    return rows, counts


def family_base_rate(development: pd.DataFrame, rows: pd.DataFrame, column: str, classes: tuple[str, ...]) -> np.ndarray:
    """Development action shares within dropbacks and within other snaps (added after holdout scoring)."""
    shares = development.groupby(development.qb_dropback.eq(1))[column].value_counts(normalize=True)
    table = shares.unstack().reindex(index=[False, True], columns=list(classes)).fillna(0.0).astype(float)
    return table.to_numpy()[rows.qb_dropback.eq(1).astype(int).to_numpy()]


def score(
    rows: pd.DataFrame, probs: np.ndarray, base: np.ndarray, family_base: np.ndarray, column: str,
    classes: tuple[str, ...],
) -> dict:
    truth = rows[column].map({label: i for i, label in enumerate(classes)}).to_numpy()
    base_probs = np.tile(base, (len(rows), 1))
    model_loss, base_loss = imputer.log_losses(probs, truth), imputer.log_losses(base_probs, truth)
    model_correct = probs.argmax(axis=1) == truth
    base_correct = base_probs.argmax(axis=1) == truth
    onehot = np.eye(len(classes))[truth]
    ece, reliability = imputer.top_label_calibration(probs, truth)
    base_ece, _ = imputer.top_label_calibration(base_probs, truth)
    bootstrap = imputer.game_bootstrap(
        rows.game_id, model_loss, base_loss, model_correct, base_correct, replicates=REPLICATES, seed=SEED,
    )
    family_loss = imputer.log_losses(family_base, truth)
    family_correct = family_base.argmax(axis=1) == truth
    strata = {
        str(stratum): {
            "plays": int(members.sum()), "log_loss": float(model_loss[members].mean()),
            "base_log_loss": float(base_loss[members].mean()), "accuracy": float(model_correct[members].mean()),
            "family_base_log_loss": float(family_loss[members].mean()),
            "family_base_accuracy": float(family_correct[members].mean()),
        }
        for stratum in sorted(rows.stratum.dropna().unique())
        if (members := rows.stratum.eq(stratum).to_numpy()).any()
    }
    return {
        "plays": len(rows), "games": int(rows.game_id.nunique()),
        "log_loss": float(model_loss.mean()), "base_log_loss": float(base_loss.mean()),
        "log_loss_improvement": float(base_loss.mean() - model_loss.mean()),
        "accuracy": float(model_correct.mean()), "base_accuracy": float(base_correct.mean()),
        "brier": float(((probs - onehot) ** 2).sum(axis=1).mean()),
        "base_brier": float(((base_probs - onehot) ** 2).sum(axis=1).mean()),
        "top_label_ece": ece, "base_top_label_ece": base_ece, "reliability": reliability,
        "mix": {
            label: {"observed": float(onehot[:, i].mean()), "predicted": float(probs[:, i].mean())}
            for i, label in enumerate(classes)
        },
        "bootstrap": bootstrap, "by_stratum": strata,
        # Descriptive, added after scoring: the base rate within dropbacks and within other snaps.
        "family_base": {
            "log_loss": float(family_loss.mean()), "accuracy": float(family_correct.mean()),
            "bootstrap": imputer.game_bootstrap(
                rows.game_id, model_loss, family_loss, model_correct, family_correct,
                replicates=REPLICATES, seed=SEED,
            ),
        },
        "accepted": imputer.accepted(bootstrap, ece),
    }


def mix(probs: np.ndarray, classes: tuple[str, ...]) -> dict:
    top = probs.argmax(axis=1)
    return {
        label: {"mean_probability": float(probs[:, i].mean()), "most_likely_share": float((top == i).mean())}
        for i, label in enumerate(classes)
    }


def availability(fields: pd.DataFrame) -> dict:
    numeric, categorical = imputer.TIERS["design_ftn"]
    dropback = fields.qb_dropback.eq(1)
    return {
        group: {name: float(fields.loc[rows, name].notna().mean()) for name in numeric + categorical}
        for group, rows in [("dropback", dropback), ("other", ~dropback)]
    }


def ngs_coverage_shares(fields: pd.DataFrame) -> dict:
    """Charted coverage on dropbacks, to show provider shifts between seasons."""
    drop = fields.loc[fields.qb_dropback.eq(1)]
    return {
        "man_share_of_charted": float(drop.man_zone.eq("MAN_COVERAGE").sum() / max(drop.man_zone.notna().sum(), 1)),
        "coverage_types": {str(k): int(v) for k, v in drop.coverage_type.value_counts().items()},
        "ngs_rushers_five_plus_share": float(drop.ngs_rushers.ge(5).sum() / max(drop.ngs_rushers.notna().sum(), 1)),
        "mean_box": float(fields.box.mean()),
    }


def paired_predictions(
    offense: tuple[pd.DataFrame, np.ndarray], defense: tuple[pd.DataFrame, np.ndarray],
) -> tuple[pd.Series, np.ndarray, np.ndarray, np.ndarray]:
    """Use clean BDB plays with a label on both sides and a matched FTN record."""
    off_rows, off_probs = offense
    def_rows, def_probs = defense
    rows = off_rows.loc[off_rows.ftn_charted, [*imputer.PLAY_KEY, "offensive_action"]].assign(
        offense_row=lambda frame: frame.index,
    )
    rows = rows.merge(
        def_rows[[*imputer.PLAY_KEY, "defensive_action"]].assign(defense_row=def_rows.index),
        on=imputer.PLAY_KEY, validate="one_to_one",
    )
    off = rows.offensive_action.map(imputer.OFFENSIVE_ACTIONS.index).to_numpy()
    defense_index = rows.defensive_action.map(imputer.DEFENSIVE_ACTIONS.index).to_numpy()
    truth = off * len(imputer.DEFENSIVE_ACTIONS) + defense_index
    return rows.game_id, truth, off_probs[rows.offense_row], def_probs[rows.defense_row]


def joint_results(development_pairs: dict, holdout_pairs: dict) -> dict:
    games, truth, offense, defense = paired_predictions(holdout_pairs["offense"], holdout_pairs["defense"])
    _, dev_truth, dev_offense, dev_defense = paired_predictions(
        development_pairs["offense"], development_pairs["defense"],
    )
    weights = matchups.matchup_weights(matchups.product(dev_offense, dev_defense), dev_truth)
    independent = matchups.product(offense, defense)
    _, _, _, coverage_blind = paired_predictions(holdout_pairs["offense"], holdout_pairs[imputer.COVERAGE_BLIND_TIER])
    return {
        "development_plays": len(dev_truth), "prior_count": matchups.PRIOR_COUNT,
        "matchup_weights": dict(zip(matchups.CELLS, weights.tolist(), strict=True)),
        **matchups.assess(
            games, truth, {
                "product": independent, "reweighted": matchups.reweight(independent, weights),
                "coverage_blind_defense_product": matchups.product(offense, coverage_blind),
            }, replicates=REPLICATES, seed=SEED,
        ),
    }


def seasonal_matchup_support(season_probs: dict) -> dict:
    support = {}
    for season, probs in season_probs.items():
        if "offense" not in probs or "defense" not in probs:
            continue
        known = np.isfinite(probs["defense"]).all(axis=1)
        expected = matchups.product(probs["offense"][known], probs["defense"][known]).sum(axis=0)
        result = {
            "unknown_defense": int((~known).sum()),
            "expected_product_counts": dict(zip(matchups.CELLS, expected.tolist(), strict=True)),
        }
        if "coverage_sensitive_defense" in probs:
            reference = matchups.product(probs["offense"][known], probs["coverage_sensitive_defense"][known])
            result["coverage_sensitive_expected_product_counts"] = dict(
                zip(matchups.CELLS, reference.sum(axis=0).tolist(), strict=True),
            )
        support[str(season)] = result
    return support


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--nflverse-root", type=Path, required=True)
    parser.add_argument("--ftn-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Aggregate results JSON")
    parser.add_argument("--local-predictions", type=Path, help="Optional per-play probabilities (keep out of Git)")
    parser.add_argument(
        "--development-only", action="store_true", help="Stop after the development fit; score no holdout play",
    )
    args = parser.parse_args()

    seasons, inputs = {}, {}
    for season in SEASONS:
        seasons[season], paths = season_fields(args.nflverse_root, args.ftn_root, season)
        inputs.update({path.name: digest(path) for path in paths})
    results: dict = {"inputs_sha256": inputs, "label_exports": {}, "sides": {}}
    predictions = []
    development_pairs, holdout_pairs = {}, {}
    season_probs: dict[int, dict[str, np.ndarray]] = {season: {} for season in SEASONS}
    for side, (column, classes) in SIDES.items():
        labels = pd.read_parquet(args.labels / f"{side}.parquet")
        results["label_exports"][side] = json.loads((args.labels / f"{side}.json").read_text())
        inputs[f"{side}.parquet"] = digest(args.labels / f"{side}.parquet")
        rows, counts = labeled_rows(seasons[2022], labels, column)
        rows["training_action"] = rows[column]
        training_classes = classes
        if side == "offense":
            # Preserve PR #30's iteration selection when replaying a five-class export.
            if rows[column].isin(imputer.LEGACY_RUN_ACTIONS).any() and not rows[column].eq("run").any():
                training_classes = (*imputer.LEGACY_RUN_ACTIONS, *classes[1:])
            rows[column] = rows[column].replace(imputer.LEGACY_RUN_ACTIONS)
        development = rows.loc[rows.week.isin(DEVELOPMENT)].reset_index(drop=True)
        holdout = rows.loc[rows.week.isin(HOLDOUT)].reset_index(drop=True)
        base = development[column].value_counts(normalize=True).reindex(classes, fill_value=0).to_numpy()
        side_result = {
            "rows": {**counts, "development": len(development), "holdout": len(holdout),
                     "development_games": int(development.game_id.nunique()),
                     "holdout_games": int(holdout.game_id.nunique())},
            "base_rate": dict(zip(classes, base.tolist(), strict=True)),
            "bdb_labeled_mix": rows[column].value_counts(normalize=True).reindex(classes, fill_value=0).to_dict(),
            "tiers": {},
        }
        for tier in imputer.TIERS:
            if tier == imputer.COVERAGE_BLIND_TIER and side != "defense":
                continue
            categories = imputer.vocabulary(development, tier)
            train = imputer.encode(development, tier, categories)
            iterations, cv = imputer.choose_iterations(
                train, development.training_action, development.game_id, training_classes,
            )
            model = imputer.fit_imputer(train, development.training_action, iterations)
            tier_result = {"iterations": iterations, "cv_log_loss": {str(k): v for k, v in cv.items()}}
            if not args.development_only:
                probs = imputer.probabilities(model, imputer.encode(holdout, tier, categories), classes)
                family_base = family_base_rate(development, holdout, column, classes)
                tier_result["holdout"] = score(holdout, probs, base, family_base, column, classes)
                if tier in ("design_ftn", imputer.COVERAGE_BLIND_TIER):
                    key = side if tier == "design_ftn" else tier
                    holdout_pairs[key] = holdout, probs
                    if tier == "design_ftn":
                        development_pairs[side] = (
                            development, imputer.grouped_probabilities(development, tier, iterations, classes),
                        )
            side_result["tiers"][tier] = tier_result
            if args.development_only or tier not in imputer.APPLIED_TIERS:
                continue
            accepted = tier_result["holdout"]["accepted"]
            if tier == imputer.COVERAGE_BLIND_TIER:
                applied = NEW_PROVIDER_SEASONS
            elif tier == "design_ftn":
                applied = (2022,) if side == "defense" else FTN_SEASONS
            else:
                applied = (2021,)
            tier_result["applied_to"] = applied if accepted else []
            bdb_plays = seasons[2022].merge(labels[imputer.PLAY_KEY], on=imputer.PLAY_KEY)
            tier_result["bdb_2022_weeks_1_9_predicted_mix"] = mix(
                imputer.probabilities(model, imputer.encode(bdb_plays, tier, categories), classes), classes,
            )
            if side == "defense" and tier == "design_ftn":
                for season in NEW_PROVIDER_SEASONS:
                    fields = seasons[season]
                    reference = imputer.probabilities(model, imputer.encode(fields, tier, categories), classes)
                    season_probs[season]["coverage_sensitive_defense"] = imputer.apply_situational_prevent(
                        fields, reference,
                    )
            if not accepted:
                continue
            for season in applied:
                fields = seasons[season]
                probs = imputer.probabilities(model, imputer.encode(fields, tier, categories), classes)
                dropback = fields.qb_dropback.eq(1).to_numpy()
                if side == "defense":
                    probs = imputer.apply_situational_prevent(fields, probs)
                season_probs[season][side] = probs
                known = np.isfinite(probs).all(axis=1)
                season_mix = mix(probs[known], classes)
                shifted = {
                    label: season_mix[label]["mean_probability"] - side_result["bdb_labeled_mix"][label]
                    for label in classes
                }
                side_result.setdefault("seasons", {})[str(season)] = {
                    "tier": tier, "games": int(fields.game_id.nunique()), "plays": len(fields),
                    "dropback_share": float(dropback.mean()), "mix": season_mix, "unknown": int((~known).sum()),
                    "mix_dropbacks": mix(probs[dropback & known], classes),
                    "mix_other": mix(probs[~dropback & known], classes),
                    "mean_share_minus_bdb": shifted,
                    "shift_flag": any(abs(value) > SHIFT_POINTS for value in shifted.values()),
                }
                if args.local_predictions is not None:
                    frame = fields[[*imputer.PLAY_KEY, "season", "week"]].copy()
                    frame["side"], frame["tier"] = side, tier
                    for i, label in enumerate(classes):
                        frame[f"p_{label}"] = probs[:, i]
                    predictions.append(frame)
        results["sides"][side] = side_result
    if not args.development_only:
        results["joint_holdout"] = joint_results(development_pairs, holdout_pairs)
        results["seasonal_matchup_support"] = seasonal_matchup_support(season_probs)
    results["season_inputs"] = {
        str(season): {
            "games": int(fields.game_id.nunique()), "plays": len(fields),
            "regular_season_games": int(fields.loc[fields.season_type.eq("REG"), "game_id"].nunique()),
            "availability": availability(fields), "ngs_coverage": ngs_coverage_shares(fields),
        }
        for season, fields in seasons.items()
    }
    write_json(args.output, results)
    if predictions:
        args.local_predictions.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(predictions, ignore_index=True).to_parquet(args.local_predictions, index=False)


if __name__ == "__main__":
    main()
