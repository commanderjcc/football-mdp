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

## Kernel interface

Join the experimental posterior export to clean transition rows by
`game_id, play_id`. Keep the established run and screen handling. Known RPOs
have conditional intent, so the binary pass-depth model leaves those rows
unassigned. A candidate can still contain an uncharted screen or RPO,
especially in 2021 and 2025. Use `eligibility` and `screen_rpo_charted` to
track that limitation.

`football_transition.mdp_optimized.offensive_actions.latent_pass_depth.weighted_pass_rows`
takes eligible rows with a finite `p_deep`. Each input row contributes one
`short_pass` row with `weight = 1 - p_deep` and one `deep_pass` row with
`weight = p_deep`. It preserves the defense action and transition outcome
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
per candidate from its fitted Bernoulli posterior in each replicate and
retain that action throughout the kernel fit. Report a separate sensitivity
range across alternative depth cuts, read assumptions, and nonthrow
allocations. Conditional bootstrap intervals alone cannot resolve call depth
on plays with no observed primary target. Keep historical short/deep intent
unknown for production fitting pending independent film validation.

See the [latent pass-depth audit](../reports/pass-depth/latent-results.md).
