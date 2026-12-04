# NFL scrimmage penalty model

`PenaltyModel` adds two stages around a penalty-free scrimmage transition.
A pre-snap whistle replaces the play and uses zero live seconds. If the
ball is snapped, a live flag can erase the play while retaining its elapsed
game-clock time, change the enforcement spot, or add yardage after a play
that stands. The stage and enforcement basis determine which parts of the
sampled play survive.

## API

`PenaltyModel.load()` loads the packaged, versioned [model](penalty_model.json).
Pass a `Path` to load another trained artifact.
`presnap_proba(state, offense_is_home=...)` gives a distribution over
`PresnapFoul` and `None`. `live_proba(state, offensive_call, ...)` gives a
conditional distribution over `LiveFoul` and `None`. DPI outcomes include
their individual spot-yard probabilities. Both foul types are frozen
dataclasses. `predict_proba` and `sample` use the pre-snap law when the call
is omitted and the live law when a call is supplied. Sampling requires the
caller's NumPy generator. Calls use the MDP vocabulary: `run`, `screen`,
`short_pass` and `long_pass`.

```python
from football_transition.penalty import PenaltyModel, resolve_snap

penalties = PenaltyModel.load()

def step(state, call, defense_call, home_offense, sample_clean_play, rng, accept=None):
    # sample_clean_play returns (GameState, live game-clock seconds deducted).
    foul = penalties.sample(state, rng=rng, offense_is_home=home_offense)
    if foul is not None:
        return resolve_snap(state, call, None, 0, foul)

    clean, elapsed = sample_clean_play(state, call, defense_call, rng=rng)
    foul = penalties.sample(
        state, call, rng=rng, defensive_call=defense_call, offense_is_home=home_offense,
    )
    return resolve_snap(state, call, clean, elapsed, foul, accept=accept)
```

For eligible live outcomes, the default accepts an enforcement if it is
strictly better for the non-offending team by score differential, possession,
new first down and net yards, in that order. The optional value hook receives
`(enforced_state, clean_state)` and returns whether to accept. Within a series
the default compares yards needed per down left before 4th down, so the
defense declines holding on an incomplete 3rd & 10 (4th & 10 beats 3rd & 20)
but accepts it after a 2-yard 1st-down run (1st & 20 beats 2nd & 8 for the
defense). An offense score stands against a defensive foul, and any score or
change of possession stands against an offensive dead-ball foul, since
enforcement on the try or kickoff is out of scope. A defensive foul on a
turnover, such as DPI on an interception or roughing on a 4th-down
incompletion, is weighed like any other, so the offense normally accepts it
and keeps the ball. Because the clean endpoint is a `GameState`, a short
4th-down gain that fails to convert looks like a change of possession, so a
defensive personal foul on it is enforced from the previous spot rather than
the dead-ball spot (a few yards short, and rare).
The caller can use `enforce_foul` directly for known single-foul administration.

## Foul catalogue and labels

| Family | PBP descriptions pooled | Basis | Yards | Down treatment |
| --- | --- | --- | ---: | --- |
| `offense_presnap_5` | False start, offensive delay, formation, offside and offensive substitution whistles | Previous spot | 5 | Replay |
| `defense_presnap_5` | Defensive offside, encroachment, neutral zone infraction and defensive substitution whistles | Previous spot | 5 | Replay or first by yards |
| `offense_presnap_other`, `defense_presnap_other` | Other identifiable whistles, e.g. disconcerting signals | Previous spot | 5 | Replay or first by yards |
| `offense_holding_10` | Offensive holding | Previous spot, or a safety near the offense's own goal | 10 | Replay |
| `offense_pass_interference_10` | Offensive pass interference | Previous spot | 10 | Replay |
| `offense_live_5` | Illegal shift, motion, ineligible receiver downfield, illegal touch pass or live formation, offside and substitution | Previous spot | 5 | Replay |
| `intentional_grounding` | Intentional grounding | Previous spot, or a safety near the offense's own goal | 10 | Loss of down |
| `defense_pass_interference` | Defensive pass interference | Foul spot | Sampled | Automatic first |
| `defense_holding_5` | Defensive holding, illegal contact and defensive illegal use of hands | Previous spot | 5 | Automatic first |
| `defense_personal_15` | Roughing the passer, unnecessary roughness, face mask and other personal or unsportsmanlike fouls | End of a play the offense keeps past the line; otherwise previous spot | 15 | Automatic first |
| `defense_live_5_no_first` | Defensive offside and substitution on a snapped play | Previous spot | 5 | Replay or first by yards |
| `offense_personal_15`, `offense_personal_15_dead_ball` | Offensive personal and unsportsmanlike fouls, including taunting and dangerous blocks | Previous spot or end of play if PBP indicates the play stands | 15 | Replay or keep the play's down result |
| `offense_live_other`, `defense_live_other` | Remaining parsed types, e.g. offensive illegal use of hands and illegal forward pass | Previous spot | 5 | Replay or first by yards |

Structured `penalty_type` and `penalty_team` cover accepted flags. The narrative
recovers declined flag type and team, distinguishes offside, illegal formation
and substitution whistles from flags on a snapped play, and captures evidence
that an offensive personal foul was enforced after the play. Standalone flags
without clear timing or enforcement inherit their assigned family's convention.
The “other” families are approximate five-yard pools. Automatic first down
comes from the catalogue. The observed `first_down_penalty` field also includes
first downs earned through displacement.

The model uses half the distance from the enforcement spot if a standard
penalty exceeds it. DPI follows a spot rule, with end-zone DPI at the 1 or
half the distance when snapped inside the 2. After an automatic first down
the new series is first and 10 or first and goal. On a replay the line to
gain stays fixed, as under NFL rules, so offensive holding on 2nd & 7 gives
2nd & 17. A defensive foul whose yards reach the line to gain awards a first
down. An offensive dead-ball foul after a play that gained a first down
gives first and 10 from the enforced spot, not first and 25 (NFL Rule
14-1-2-Item 4).

Offensive holding and grounding can happen in the offense's own end zone,
which is a safety (NFL Rules 11-5-1-a and 8-2-1-c). PBP does not record
where the foul happened, so the live law splits each family by the share
of accepted 2021–2024 fouls that were safeties. The share is binned by
yards to the offense's own goal line (1–4, 5–8, 9–12 and 13–20) with a
Jeffreys half-count, and is zero farther out. Grounding safeties come from
passers who drop or scramble back, so its bins reach 20 yards. The counts
are small: 7 grounding and 1 holding safety in the fit seasons. The report
lists fit and 2025 counts for each bin.

## Fit and scope

The live model uses observed run and throw depth. It pools screen with
short pass, and uses an internal unknown-depth category for sacks,
scrambles and nullified snaps without identifiable calls. The narrative can
recover depth on a nullified throw when the play text records it. Defensive
call is accepted by the API and ignored in prediction because PBP cannot
identify it. Down is 1–4, distance cut points are 2, 6 and 10 yards, and
field position cut points are 10, 20 and 80 yards to the opponent's goal.
When home offense is unknown, predictions marginalize over the fitting
sample's home share. The DPI law uses observed accepted enforcement yards
as a proxy for foul distance and treats enforcement to the 1 as a potential
end-zone foul. Yardage is pooled across calls and contexts.

The [protocol](../../../reports/penalty/protocol.md) defines the chronological
split and [results](../../../reports/penalty/results.json) report coverage,
calibration and the archived source SHA-256 hashes. The live hazard reflects
observed calls and outcomes in selected PBP records. It does not identify a
causal probability for an intended play call.

The cohort cleanly labels 185,802 of 186,527 opportunities (99.61%), including
36,547 of 36,704 in 2025 (99.57%). Among clean 2025 records, 8.83% drew a
flag. Pre-snap whistles made up 28.82% of labeled flags and 12.46% were
declined-only. Live flag rates were 8.00% for dropbacks and 4.01% for runs.
The widest call split was deep throws at 12.10% versus short throws at 6.80%.

2024 validation selected additive L2 multinomial logistic regression for both
stages. The frozen 2021–2023 fits scored as follows on 285 games in 2025.
Log losses are nats per clean opportunity and the paired 95% intervals
resample games.

| Stage | Model | Context-free baseline | Difference | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Pre-snap | 0.12594 | 0.12971 | −0.00377 | [−0.00465, −0.00282] |
| Live | 0.34944 | 0.36561 | −0.01617 | [−0.01800, −0.01436] |

The 35,617 snapped plays alone had live-stage log loss 0.35856 versus
0.37516. The pre-snap prediction for home offenses averaged 2.27% against an
observed 2.60%. Live short-pass prediction averaged 6.08% against 6.80%
observed. The shipped artifact refits on 149,255 clean 2021–2024
opportunities, including 1,067 accepted DPI records with usable yards.

Accepted penalties use the core adapter's snap restart. The model omits
10-second runoffs, untimed-down administration, compound and offsetting
fouls and special-teams penalties. Outside the end zone, grounding uses a
ten-yard estimate with half-distance protection, although about half of
accepted grounding fouls are enforced from a spot more than 10 yards back. The core
adapter requires separate administration when a live foul uses the last
remaining game-clock seconds in a period. Pre-snap defensive whistles are
enforced immediately, and scoring and possession-change edge cases follow
the composition approximations above.
