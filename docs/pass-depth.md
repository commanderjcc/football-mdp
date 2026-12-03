# Short and deep pass calls

The offensive action is the **designed depth of the primary passing concept**.
A deep call is designed for a primary target at least 15 yards downfield from
the line of scrimmage. A short call is below that cut. The audit also fits a
20-yard definition to show sensitivity to the boundary. Run and screen remain
separate actions. A secondary route that goes deep, the receiver's catch
depth after an adjustment, and the yards gained after the catch can all differ
from the designed primary depth. The two cutoffs are fitted separately, so
their probabilities can cross on individual plays.

An eligible throw to the charted first read or a designed target supplies an
air-yard proxy for that depth. The audit provisionally maps FTN `1` to first,
`2` to later, `DES` to a designed throw with no progression, and treats
`0` and blank as unresolved. FTN's published numeric mapping differs from
this interpretation. The [previous audit](../reports/pass-depth/results.md)
documents the distribution that motivated the provisional mapping. A checkdown
(`CHK`) or scramble suggests the offense moved off the primary concept.
A scramble drill (`SD`), throwaway, or later read likewise leaves designed
depth unobserved. Their realized air yards are excluded from the current
play's posterior evidence.

## Sacks and scrambles

An FTN `is_screen_pass=True` on a sack or scramble identifies a screen call
and takes precedence over the depth rule unless the play is a known RPO.
In the clean 2021–2025 cohort, FTN flagged six sacks and two scrambles
across its three charted seasons. No clean sack or scramble description
explicitly mentioned a screen. A BDB SCREEN route alone can be a checkdown.
With no independent film labels to distinguish a designed screen from
other receiver movement, unflagged aborted screens can still be assigned
to short or deep pass. This can understate screen failure rates and affect
the screen action's clock distribution.

On December 3, 2026, the owner chose a timing rule for #55. A sack or
scramble starting before **2.5 seconds** after the snap is short. At or
after 2.5 seconds it is deep. Early events proxy for a quick win by the
rush, while later events allow more time for routes to develop. Use the
same timing cutoff with either air-yard definition.

Apply the first available source in this order.

1. BDB snap to `qb_sack`, `qb_strip_sack`, or the `run` event on a charted
   QB scramble (2022 weeks 1–9).
2. Positive NGS participation `time_to_throw`, when populated for the play.
3. [Live-play time](../reports/live-play-timing/results.md) to the dead
   ball for sacks. For scrambles, subtract the estimated run duration
   from live time. Fit the duration on BDB scrambles with both timings
   as a linear function of nonnegative rushing yards. A fumble or a
   lateral can extend play after the QB event, so discard the live-time
   proxy on both. An estimate must be positive to supply timing.
4. The #64 pre-snap prior when all timing sources are missing. The
   displayed label uses the prior's more likely class, with ties labeled
   deep. The kernel keeps the full soft weights.

The export records `nonthrow_seconds`, `nonthrow_label`, and
`timing_source` for clean sacks and scrambles, including known screens and
RPOs. Those calls keep any available timing for analysis and have no
short/deep posterior. See the [threshold, calibration, and sensitivity report](../reports/pass-depth/nonthrow-timing.md).

## Kernel interface

Join the experimental posterior export to clean transition rows by
`game_id, play_id`. Use the export's `offensive_action` at full weight for
known screens and RPOs. Both the posterior and BDB exports group known
RPOs with runs regardless of the QB's post-snap read. FTN or BDB charting
supplies the RPO flag. The original play outcome stays on the row, including
throws, sacks and scrambles. This groups a conditional concept into the
four-action model. Uncharted RPOs and screens can still enter the binary
depth candidates, especially in 2021 and 2025. Use `eligibility` and
`screen_rpo_charted` to track that limitation.

In the BDB weeks 7–9 holdout, this moves 219 of 597 flagged RPOs into
`run`. Holding the updated defense labels fixed, mean yards gained in the
run cell changed from 4.22 to 4.48 against aggressive, 5.23 to 5.27 against
balanced man, and 4.77 to 4.84 against balanced zone. These are descriptive
changes in which plays enter each cell.

`football_transition.mdp_optimized.offensive_actions.latent_pass_depth.weighted_pass_rows`
takes eligible rows with a finite `p_deep`. Each input row contributes one
`short_pass` row with `weight = 1 - p_deep` and one `deep_pass` row with
`weight = p_deep`. A nonthrow with timing receives weight 1 on its label and
0 on the other action. Join `nonthrow_seconds` and `nonthrow_label` along
with the probabilities to enable the override. An older export with
probabilities alone retains the original soft allocation. The interface
preserves the defense action and transition outcome
columns supplied by the caller. Consumers using the legacy label
`long_pass` can map `deep_pass` to that label at the boundary. Use the weight
once in each action-conditional denominator and numerator. Drop zero-weight
rows if the fitting library requires positive weights. For the 20-yard
definition, pass `probability="p_deep_20"`.

Use the kernel's existing action pair and approved transition covariates
at fitting and inference. The call-prior and retrospective evidence fields
are for allocating training mass. In particular, the transition model must
remain independent of the call prior's down, distance, formation and
offense-history features as additional decision-context inputs.

Treat weighted rates as conditional on the label model. To propagate sampling
and fitted-label uncertainty, resample whole games and refit the label and
transition models together, carrying the original chronological order into
the tendency features. For label-imputation uncertainty, draw one action
per soft-weighted candidate from its fitted Bernoulli posterior in each
replicate and retain that action throughout the kernel fit. Keep anchored
throws and timing-labeled sacks and scrambles at their fixed labels;
draw only for rows whose kernel weight is fractional. Report a separate sensitivity
range across alternative depth cuts, read assumptions, and nonthrow
allocations. Conditional bootstrap intervals quantify uncertainty under
the chosen allocation. The timing labels operationalize the owner's
rule, and intended depth on unanchored throws remains experimental.

See the [latent pass-depth audit](../reports/pass-depth/latent-results.md).

## Defense on designed runs

For a designed run, the aggressive label uses the existing heavy-box rule.
The box is heavy when the defense has more players in the box than the
offense has linemen plus tight ends. A known non-heavy box allows a balanced
label when the coverage family is known. Missing box or personnel leaves the
aggressive-versus-balanced decision unresolved.

The tracking rusher count measures proximity to linemen or the line of
scrimmage and cannot distinguish a gap fit from a called extra rush.
NGS pass-rusher values are populated on many runs in later seasons, but
there is no independent run-rush charting to validate their interpretation
or the tracking proxy. The rusher count still supplies evidence on dropbacks.
Regenerate the BDB label exports before fitting an imputer with these rules.
