# Is the clock-free kernel calibrated where end-of-half decisions live?

The kernel is not uniformly calibrated near half ends. The most consistent clock-stop error is **underpredicted incompletions** in the final two minutes, reversing the overprediction seen elsewhere. OOB supports investigating #89, especially in Q2, but weakens its blanket premise that the current model substantially understates OOB throughout both final-two-minute windows: the Q4 aggregate is close, with opposite errors by score situation. Live-duration medians are modestly too long in Q2. No kernel change is made.

Poster-ready findings (2024 validation; 2025 test; brackets are game-clustered 95% CIs):

- **Incompletions in Q2 final 2:00:** observed−predicted +1.87 pp [0.20, 3.48]; +2.72 pp [1.07, 4.30]. Elsewhere the errors are −1.40 pp [−1.88, −0.93]; −1.34 pp [−1.85, −0.85].
- **Incompletions in Q4 final 2:00:** +2.21 pp [0.09, 4.20]; +3.56 pp [1.36, 5.72]. Relative to everything else, the calibration-error shifts are +3.62 pp [1.53, 5.67]; +4.91 pp [2.68, 7.11]. This directly understates a clock-stopping outcome.
- **OOB in Q2 final 2:00, conditional on observed play/gain:** +3.02 pp [1.27, 4.82]; +1.57 pp [−0.47, 3.56]. Relative to everything else, shifts are +3.44 pp [1.62, 5.20]; +2.33 pp [0.29, 4.35]. The clock-stratum contrast repeats, although the standalone 2025 gap includes zero.
- **Q4 aggregate OOB:** +0.32 pp [−2.02, 2.43]; −0.40 pp [−2.39, 1.58]. The trailing subgroup has +1.50 pp [−1.61, 4.50]; +0.97 pp [−1.83, 3.78], so there is no clear evidence of a large missing OOB probability in that subgroup.
- **Q4 leading/tied OOB is overpredicted:** −2.18 pp [−4.14, −0.05]; −3.03 pp [−5.35, −0.37]. A clock-only increase could worsen this subgroup. Its contrasts with everything else include zero, so this is not proof that score conditioning is necessary.
- **The combined 2:00–5:00 window overpredicts OOB:** −1.99 pp [−3.23, −0.75]; −3.24 pp [−4.39, −2.08]. This stratum combines Q2 and Q4, whose clock rules differ.
- **Q2 live-duration median is too long:** observed−predictive median −0.195 s [−0.259, −0.118]; −0.123 s [−0.208, −0.042]. The residual shifts versus everything else are −0.144 s [−0.208, −0.068]; −0.105 s [−0.187, −0.027].
- **Q4 live-duration evidence is weaker:** median errors −0.143 s [−0.219, −0.071]; −0.081 s [−0.185, 0.020]. The 90% interval coverage is 90.26% and 92.49%, respectively; intervals are not consistently too narrow near half ends.

**Assessment of #89:** these diagnostics support testing a clock-aware OOB component, with Q2 the clearest target. They do not establish the proposed model's held-out log-score improvement, drive-validation safety, optimal bucket cuts or score interaction. Those require the separate fit/comparison specified in #89. They weaken the claim that both two-minute windows simply need a universal OOB increase.

[Poster figure (PNG)](calibration.png) · [Vector figure (PDF)](calibration.pdf) · [All numerical results](results.json)

## Results

All brackets below are game-clustered 95% bootstrap intervals. Rate differences are percentage points (pp); durations are seconds; log scores are nats per snap. Positive residuals mean observed exceeds predicted.

### 2024

Cohort: 34,242 snaps in 285 games. Overall mean log score: -2.316527 nats/snap.

| Stratum | Snaps | Games | OOB n | Live n | Prevent soft mass (%) | Mean log score [95% CI] |
|---|---:|---:|---:|---:|---:|---|
| Everything else | 26,551 | 285 | 19,879 | 25,555 | 0.00 | -2.338 [-2.350, -2.326] |
| Q2 final 2:00 | 2,511 | 285 | 1,553 | 2,384 | 5.50 | -2.158 [-2.195, -2.123] |
| Q2/Q4 2:00–5:00 | 3,647 | 285 | 2,666 | 3,475 | 0.00 | -2.330 [-2.361, -2.299] |
| Q4 final 2:00 | 1,533 | 272 | 961 | 1,365 | 7.89 | -2.174 [-2.226, -2.125] |
| Q4 final 2:00 leading/tied | 392 | 146 | 307 | 358 | 0.00 | -2.301 [-2.391, -2.216] |
| Q4 final 2:00 trailing | 1,141 | 223 | 654 | 1,007 | 10.60 | -2.130 [-2.191, -2.070] |

| Stratum | Metric | Observed | Predicted | Observed − predicted [95% CI] | Residual − everything else [95% CI] |
|---|---|---:|---:|---|---|
| Everything else | Gain ≥10 or TD (pp) | 22.39 | 21.77 | +0.62 [+0.11, +1.15] | reference |
| Everything else | Incomplete (pp) | 15.98 | 17.38 | -1.40 [-1.88, -0.93] | reference |
| Everything else | Interception (pp) | 1.06 | 1.16 | -0.09 [-0.22, +0.04] | reference |
| Everything else | Live 50% coverage (pp) | 51.22 | 50.00 | +1.22 [+0.60, +1.88] | reference |
| Everything else | Live 90% coverage (pp) | 90.99 | 90.00 | +0.99 [+0.63, +1.34] | reference |
| Everything else | Live median (s) (s) | 4.77 | 4.82 | -0.05 [-0.08, -0.02] | reference |
| Everything else | Log score (nats/snap) (nats/snap) | -2.34 | 0.00 | -2.34 [-2.35, -2.33] | reference |
| Everything else | OOB / observed play/gain (pp) | 13.58 | 14.00 | -0.42 [-0.83, +0.03] | reference |
| Everything else | Offense TD (pp) | 3.87 | 4.00 | -0.12 [-0.33, +0.09] | reference |
| Everything else | Sack (pp) | 3.61 | 3.73 | -0.12 [-0.34, +0.11] | reference |
| Q2 final 2:00 | Gain ≥10 or TD (pp) | 24.37 | 25.30 | -0.92 [-2.45, +0.67] | -1.54 [-3.19, +0.10] |
| Q2 final 2:00 | Incomplete (pp) | 26.64 | 24.77 | +1.87 [+0.20, +3.48] | +3.27 [+1.59, +4.98] |
| Q2 final 2:00 | Interception (pp) | 1.31 | 1.67 | -0.35 [-0.76, +0.07] | -0.26 [-0.67, +0.18] |
| Q2 final 2:00 | Live 50% coverage (pp) | 50.92 | 50.00 | +0.92 [-1.13, +3.08] | -0.30 [-2.38, +2.05] |
| Q2 final 2:00 | Live 90% coverage (pp) | 92.32 | 90.00 | +2.32 [+1.34, +3.37] | +1.34 [+0.30, +2.44] |
| Q2 final 2:00 | Live median (s) (s) | 4.82 | 5.01 | -0.19 [-0.26, -0.12] | -0.14 [-0.21, -0.07] |
| Q2 final 2:00 | Log score (nats/snap) (nats/snap) | -2.16 | 0.00 | -2.16 [-2.20, -2.12] | +0.18 [+0.14, +0.22] |
| Q2 final 2:00 | OOB / observed play/gain (pp) | 21.38 | 18.36 | +3.02 [+1.27, +4.82] | +3.44 [+1.62, +5.20] |
| Q2 final 2:00 | Offense TD (pp) | 4.58 | 5.49 | -0.91 [-1.68, -0.18] | -0.79 [-1.60, +0.00] |
| Q2 final 2:00 | Sack (pp) | 5.02 | 4.83 | +0.18 [-0.62, +1.10] | +0.30 [-0.51, +1.22] |
| Q2/Q4 2:00–5:00 | Gain ≥10 or TD (pp) | 22.18 | 22.22 | -0.03 [-1.41, +1.38] | -0.65 [-2.10, +0.84] |
| Q2/Q4 2:00–5:00 | Incomplete (pp) | 16.89 | 18.12 | -1.23 [-2.47, -0.04] | +0.18 [-1.07, +1.42] |
| Q2/Q4 2:00–5:00 | Interception (pp) | 0.99 | 1.22 | -0.23 [-0.52, +0.08] | -0.14 [-0.46, +0.20] |
| Q2/Q4 2:00–5:00 | Live 50% coverage (pp) | 52.40 | 50.00 | +2.40 [+0.79, +3.99] | +1.18 [-0.53, +2.90] |
| Q2/Q4 2:00–5:00 | Live 90% coverage (pp) | 90.88 | 90.00 | +0.88 [-0.10, +1.79] | -0.11 [-1.13, +0.85] |
| Q2/Q4 2:00–5:00 | Live median (s) (s) | 4.83 | 4.84 | -0.01 [-0.07, +0.05] | +0.04 [-0.02, +0.10] |
| Q2/Q4 2:00–5:00 | Log score (nats/snap) (nats/snap) | -2.33 | 0.00 | -2.33 [-2.36, -2.30] | +0.01 [-0.02, +0.04] |
| Q2/Q4 2:00–5:00 | OOB / observed play/gain (pp) | 12.27 | 14.26 | -1.99 [-3.23, -0.75] | -1.57 [-2.88, -0.32] |
| Q2/Q4 2:00–5:00 | Offense TD (pp) | 3.98 | 4.36 | -0.38 [-0.91, +0.15] | -0.26 [-0.82, +0.32] |
| Q2/Q4 2:00–5:00 | Sack (pp) | 4.20 | 3.85 | +0.35 [-0.25, +0.96] | +0.47 [-0.16, +1.12] |
| Q4 final 2:00 | Gain ≥10 or TD (pp) | 23.55 | 24.30 | -0.75 [-2.60, +1.10] | -1.37 [-3.27, +0.52] |
| Q4 final 2:00 | Incomplete (pp) | 25.31 | 23.10 | +2.21 [+0.09, +4.20] | +3.62 [+1.53, +5.67] |
| Q4 final 2:00 | Interception (pp) | 2.09 | 1.56 | +0.53 [-0.14, +1.27] | +0.62 [-0.05, +1.37] |
| Q4 final 2:00 | Live 50% coverage (pp) | 48.94 | 50.00 | -1.06 [-3.62, +1.56] | -2.29 [-5.07, +0.37] |
| Q4 final 2:00 | Live 90% coverage (pp) | 90.26 | 90.00 | +0.26 [-1.40, +1.88] | -0.73 [-2.42, +0.91] |
| Q4 final 2:00 | Live median (s) (s) | 4.82 | 4.97 | -0.14 [-0.22, -0.07] | -0.09 [-0.17, -0.02] |
| Q4 final 2:00 | Log score (nats/snap) (nats/snap) | -2.17 | 0.00 | -2.17 [-2.23, -2.12] | +0.16 [+0.11, +0.21] |
| Q4 final 2:00 | OOB / observed play/gain (pp) | 16.65 | 16.32 | +0.32 [-2.02, +2.43] | +0.74 [-1.63, +2.88] |
| Q4 final 2:00 | Offense TD (pp) | 5.15 | 5.50 | -0.35 [-1.28, +0.62] | -0.23 [-1.17, +0.75] |
| Q4 final 2:00 | Sack (pp) | 4.50 | 4.92 | -0.42 [-1.36, +0.55] | -0.30 [-1.22, +0.68] |
| Q4 final 2:00 leading/tied | Gain ≥10 or TD (pp) | 16.84 | 18.46 | -1.62 [-5.36, +2.17] | -2.24 [-5.98, +1.55] |
| Q4 final 2:00 leading/tied | Incomplete (pp) | 13.78 | 10.85 | +2.92 [-0.77, +6.81] | +4.32 [+0.68, +8.19] |
| Q4 final 2:00 leading/tied | Interception (pp) | 0.00 | 0.73 | -0.73 [-0.90, -0.56] | -0.64 [-0.84, -0.43] |
| Q4 final 2:00 leading/tied | Live 50% coverage (pp) | 51.68 | 50.00 | +1.68 [-3.50, +6.74] | +0.45 [-4.84, +5.52] |
| Q4 final 2:00 leading/tied | Live 90% coverage (pp) | 91.62 | 90.00 | +1.62 [-1.39, +4.29] | +0.63 [-2.39, +3.35] |
| Q4 final 2:00 leading/tied | Live median (s) (s) | 4.48 | 4.64 | -0.17 [-0.33, -0.04] | -0.12 [-0.28, +0.01] |
| Q4 final 2:00 leading/tied | Log score (nats/snap) (nats/snap) | -2.30 | 0.00 | -2.30 [-2.39, -2.22] | +0.04 [-0.05, +0.12] |
| Q4 final 2:00 leading/tied | OOB / observed play/gain (pp) | 6.84 | 9.02 | -2.18 [-4.14, -0.05] | -1.76 [-3.83, +0.42] |
| Q4 final 2:00 leading/tied | Offense TD (pp) | 4.59 | 3.04 | +1.55 [-0.17, +3.37] | +1.67 [-0.04, +3.50] |
| Q4 final 2:00 leading/tied | Sack (pp) | 2.81 | 2.52 | +0.28 [-1.03, +1.81] | +0.40 [-0.92, +1.93] |
| Q4 final 2:00 trailing | Gain ≥10 or TD (pp) | 25.85 | 26.30 | -0.45 [-2.71, +1.90] | -1.07 [-3.43, +1.26] |
| Q4 final 2:00 trailing | Incomplete (pp) | 29.27 | 27.30 | +1.97 [-0.64, +4.43] | +3.37 [+0.81, +5.87] |
| Q4 final 2:00 trailing | Interception (pp) | 2.80 | 1.85 | +0.96 [+0.07, +1.95] | +1.05 [+0.15, +2.06] |
| Q4 final 2:00 trailing | Live 50% coverage (pp) | 47.96 | 50.00 | -2.04 [-5.15, +1.02] | -3.26 [-6.55, -0.11] |
| Q4 final 2:00 trailing | Live 90% coverage (pp) | 89.77 | 90.00 | -0.23 [-2.15, +1.71] | -1.22 [-3.28, +0.72] |
| Q4 final 2:00 trailing | Live median (s) (s) | 4.99 | 5.09 | -0.10 [-0.24, +0.00] | -0.05 [-0.19, +0.05] |
| Q4 final 2:00 trailing | Log score (nats/snap) (nats/snap) | -2.13 | 0.00 | -2.13 [-2.19, -2.07] | +0.21 [+0.15, +0.27] |
| Q4 final 2:00 trailing | OOB / observed play/gain (pp) | 21.25 | 19.75 | +1.50 [-1.61, +4.50] | +1.92 [-1.25, +4.90] |
| Q4 final 2:00 trailing | Offense TD (pp) | 5.35 | 6.35 | -1.00 [-2.07, +0.17] | -0.88 [-2.00, +0.30] |
| Q4 final 2:00 trailing | Sack (pp) | 5.08 | 5.74 | -0.66 [-1.84, +0.58] | -0.54 [-1.71, +0.68] |

Season-wide event-rate sanity check (observed / predicted): Gain ≥10 or TD 22.563% / 22.190%, Incomplete 17.274% / 18.257%, Interception 1.119% / 1.217%, Offense TD 3.992% / 4.212%, Sack 3.814% / 3.875%.

### 2025

Cohort: 33,873 snaps in 285 games. Overall mean log score: -2.341489 nats/snap.

| Stratum | Snaps | Games | OOB n | Live n | Prevent soft mass (%) | Mean log score [95% CI] |
|---|---:|---:|---:|---:|---:|---|
| Everything else | 26,218 | 285 | 19,514 | 24,854 | 0.00 | -2.360 [-2.373, -2.348] |
| Q2 final 2:00 | 2,466 | 285 | 1,511 | 2,309 | 4.34 | -2.219 [-2.259, -2.180] |
| Q2/Q4 2:00–5:00 | 3,683 | 285 | 2,639 | 3,434 | 0.00 | -2.331 [-2.360, -2.303] |
| Q4 final 2:00 | 1,506 | 259 | 949 | 1,278 | 4.71 | -2.240 [-2.297, -2.184] |
| Q4 final 2:00 leading/tied | 399 | 144 | 326 | 357 | 0.00 | -2.391 [-2.511, -2.284] |
| Q4 final 2:00 trailing | 1,107 | 208 | 623 | 921 | 6.41 | -2.185 [-2.246, -2.125] |

| Stratum | Metric | Observed | Predicted | Observed − predicted [95% CI] | Residual − everything else [95% CI] |
|---|---|---:|---:|---|---|
| Everything else | Gain ≥10 or TD (pp) | 21.54 | 21.93 | -0.39 [-0.95, +0.15] | reference |
| Everything else | Incomplete (pp) | 16.52 | 17.87 | -1.34 [-1.85, -0.85] | reference |
| Everything else | Interception (pp) | 1.08 | 1.18 | -0.10 [-0.22, +0.02] | reference |
| Everything else | Live 50% coverage (pp) | 52.06 | 50.00 | +2.06 [+1.45, +2.67] | reference |
| Everything else | Live 90% coverage (pp) | 91.44 | 90.00 | +1.44 [+1.09, +1.80] | reference |
| Everything else | Live median (s) (s) | 4.80 | 4.82 | -0.02 [-0.05, +0.01] | reference |
| Everything else | Log score (nats/snap) (nats/snap) | -2.36 | 0.00 | -2.36 [-2.37, -2.35] | reference |
| Everything else | OOB / observed play/gain (pp) | 13.50 | 14.27 | -0.76 [-1.23, -0.32] | reference |
| Everything else | Offense TD (pp) | 3.85 | 3.98 | -0.13 [-0.35, +0.09] | reference |
| Everything else | Sack (pp) | 3.54 | 3.63 | -0.09 [-0.30, +0.15] | reference |
| Q2 final 2:00 | Gain ≥10 or TD (pp) | 24.98 | 25.38 | -0.40 [-2.11, +1.39] | -0.01 [-1.77, +1.79] |
| Q2 final 2:00 | Incomplete (pp) | 27.25 | 24.53 | +2.72 [+1.07, +4.30] | +4.06 [+2.35, +5.76] |
| Q2 final 2:00 | Interception (pp) | 1.38 | 1.63 | -0.25 [-0.70, +0.25] | -0.16 [-0.63, +0.37] |
| Q2 final 2:00 | Live 50% coverage (pp) | 51.19 | 50.00 | +1.19 [-0.86, +3.31] | -0.87 [-2.96, +1.31] |
| Q2 final 2:00 | Live 90% coverage (pp) | 91.90 | 90.00 | +1.90 [+0.75, +3.01] | +0.46 [-0.75, +1.64] |
| Q2 final 2:00 | Live median (s) (s) | 4.86 | 4.99 | -0.12 [-0.21, -0.04] | -0.11 [-0.19, -0.03] |
| Q2 final 2:00 | Log score (nats/snap) (nats/snap) | -2.22 | 0.00 | -2.22 [-2.26, -2.18] | +0.14 [+0.10, +0.18] |
| Q2 final 2:00 | OOB / observed play/gain (pp) | 20.19 | 18.62 | +1.57 [-0.47, +3.56] | +2.33 [+0.29, +4.35] |
| Q2 final 2:00 | Offense TD (pp) | 4.83 | 5.04 | -0.21 [-0.96, +0.55] | -0.08 [-0.86, +0.73] |
| Q2 final 2:00 | Sack (pp) | 4.54 | 4.21 | +0.33 [-0.37, +1.05] | +0.41 [-0.28, +1.14] |
| Q2/Q4 2:00–5:00 | Gain ≥10 or TD (pp) | 21.15 | 22.49 | -1.34 [-2.60, -0.06] | -0.95 [-2.25, +0.37] |
| Q2/Q4 2:00–5:00 | Incomplete (pp) | 18.08 | 18.89 | -0.81 [-1.90, +0.30] | +0.54 [-0.72, +1.79] |
| Q2/Q4 2:00–5:00 | Interception (pp) | 0.95 | 1.24 | -0.29 [-0.60, +0.04] | -0.19 [-0.53, +0.17] |
| Q2/Q4 2:00–5:00 | Live 50% coverage (pp) | 51.37 | 50.00 | +1.37 [-0.42, +3.16] | -0.69 [-2.49, +1.08] |
| Q2/Q4 2:00–5:00 | Live 90% coverage (pp) | 91.29 | 90.00 | +1.29 [+0.34, +2.29] | -0.15 [-1.17, +0.93] |
| Q2/Q4 2:00–5:00 | Live median (s) (s) | 4.74 | 4.83 | -0.09 [-0.16, -0.03] | -0.08 [-0.14, -0.02] |
| Q2/Q4 2:00–5:00 | Log score (nats/snap) (nats/snap) | -2.33 | 0.00 | -2.33 [-2.36, -2.30] | +0.03 [-0.00, +0.06] |
| Q2/Q4 2:00–5:00 | OOB / observed play/gain (pp) | 11.03 | 14.27 | -3.24 [-4.39, -2.08] | -2.48 [-3.69, -1.24] |
| Q2/Q4 2:00–5:00 | Offense TD (pp) | 4.48 | 4.77 | -0.29 [-0.93, +0.35] | -0.16 [-0.86, +0.52] |
| Q2/Q4 2:00–5:00 | Sack (pp) | 4.13 | 3.65 | +0.47 [-0.14, +1.06] | +0.56 [-0.06, +1.15] |
| Q4 final 2:00 | Gain ≥10 or TD (pp) | 23.04 | 23.80 | -0.76 [-2.90, +1.53] | -0.37 [-2.50, +1.92] |
| Q4 final 2:00 | Incomplete (pp) | 25.76 | 22.20 | +3.56 [+1.36, +5.72] | +4.91 [+2.68, +7.11] |
| Q4 final 2:00 | Interception (pp) | 1.46 | 1.48 | -0.02 [-0.57, +0.60] | +0.08 [-0.50, +0.73] |
| Q4 final 2:00 | Live 50% coverage (pp) | 53.29 | 50.00 | +3.29 [+0.71, +5.87] | +1.23 [-1.34, +3.88] |
| Q4 final 2:00 | Live 90% coverage (pp) | 92.49 | 90.00 | +2.49 [+0.92, +3.95] | +1.05 [-0.53, +2.60] |
| Q4 final 2:00 | Live median (s) (s) | 4.84 | 4.93 | -0.08 [-0.19, +0.02] | -0.06 [-0.17, +0.04] |
| Q4 final 2:00 | Log score (nats/snap) (nats/snap) | -2.24 | 0.00 | -2.24 [-2.30, -2.18] | +0.12 [+0.06, +0.18] |
| Q4 final 2:00 | OOB / observed play/gain (pp) | 15.81 | 16.21 | -0.40 [-2.39, +1.58] | +0.36 [-1.70, +2.42] |
| Q4 final 2:00 | Offense TD (pp) | 4.45 | 4.14 | +0.30 [-0.67, +1.37] | +0.43 [-0.54, +1.53] |
| Q4 final 2:00 | Sack (pp) | 4.58 | 4.05 | +0.54 [-0.40, +1.60] | +0.62 [-0.31, +1.69] |
| Q4 final 2:00 leading/tied | Gain ≥10 or TD (pp) | 13.78 | 18.31 | -4.53 [-7.33, -1.52] | -4.14 [-6.99, -1.06] |
| Q4 final 2:00 leading/tied | Incomplete (pp) | 12.53 | 10.71 | +1.83 [-1.23, +4.97] | +3.17 [+0.16, +6.32] |
| Q4 final 2:00 leading/tied | Interception (pp) | 0.25 | 0.71 | -0.46 [-0.83, +0.19] | -0.36 [-0.76, +0.31] |
| Q4 final 2:00 leading/tied | Live 50% coverage (pp) | 53.50 | 50.00 | +3.50 [-1.61, +8.90] | +1.44 [-3.68, +6.79] |
| Q4 final 2:00 leading/tied | Live 90% coverage (pp) | 92.44 | 90.00 | +2.44 [-1.28, +5.62] | +0.99 [-2.71, +4.14] |
| Q4 final 2:00 leading/tied | Live median (s) (s) | 4.49 | 4.64 | -0.16 [-0.29, +0.05] | -0.14 [-0.27, +0.07] |
| Q4 final 2:00 leading/tied | Log score (nats/snap) (nats/snap) | -2.39 | 0.00 | -2.39 [-2.51, -2.28] | -0.03 [-0.15, +0.08] |
| Q4 final 2:00 leading/tied | OOB / observed play/gain (pp) | 5.83 | 8.86 | -3.03 [-5.35, -0.37] | -2.27 [-4.62, +0.44] |
| Q4 final 2:00 leading/tied | Offense TD (pp) | 2.01 | 2.43 | -0.42 [-1.77, +1.11] | -0.29 [-1.66, +1.24] |
| Q4 final 2:00 leading/tied | Sack (pp) | 3.26 | 2.38 | +0.88 [-0.43, +2.36] | +0.96 [-0.35, +2.51] |
| Q4 final 2:00 trailing | Gain ≥10 or TD (pp) | 26.38 | 25.78 | +0.60 [-2.08, +3.39] | +0.99 [-1.68, +3.79] |
| Q4 final 2:00 trailing | Incomplete (pp) | 30.53 | 26.34 | +4.19 [+1.57, +6.87] | +5.53 [+2.82, +8.28] |
| Q4 final 2:00 trailing | Interception (pp) | 1.90 | 1.76 | +0.14 [-0.58, +1.00] | +0.24 [-0.50, +1.10] |
| Q4 final 2:00 trailing | Live 50% coverage (pp) | 53.20 | 50.00 | +3.20 [+0.22, +6.19] | +1.14 [-1.92, +4.13] |
| Q4 final 2:00 trailing | Live 90% coverage (pp) | 92.51 | 90.00 | +2.51 [+0.79, +4.12] | +1.07 [-0.73, +2.72] |
| Q4 final 2:00 trailing | Live median (s) (s) | 5.04 | 5.04 | -0.00 [-0.18, +0.09] | +0.01 [-0.16, +0.11] |
| Q4 final 2:00 trailing | Log score (nats/snap) (nats/snap) | -2.18 | 0.00 | -2.18 [-2.25, -2.12] | +0.18 [+0.11, +0.24] |
| Q4 final 2:00 trailing | OOB / observed play/gain (pp) | 21.03 | 20.05 | +0.97 [-1.83, +3.78] | +1.73 [-1.05, +4.56] |
| Q4 final 2:00 trailing | Offense TD (pp) | 5.33 | 4.76 | +0.57 [-0.58, +1.86] | +0.70 [-0.46, +1.99] |
| Q4 final 2:00 trailing | Sack (pp) | 5.06 | 4.65 | +0.41 [-0.79, +1.68] | +0.50 [-0.65, +1.79] |

Season-wide event-rate sanity check (observed / predicted): Gain ≥10 or TD 21.814% / 22.323%, Incomplete 17.884% / 18.656%, Interception 1.107% / 1.232%, Offense TD 4.015% / 4.148%, Sack 3.723% / 3.690%.

Both overall log scores reproduce the existing 2024 and 2025 evaluation JSON to 1e−12, and all five overall observed/predicted event rates agree to 1e−7. Tiny predictive-rate differences come from using the shipped sampler's float32 means and normalization instead of the evaluation script's float64 cell means. The detailed existing JSON is the comparison reference; `docs/kernel.md` summarizes these rates more coarsely.

## Method and reproduction

Run from the repository root with the existing read-only data and shipped kernel artifacts:

```sh
uv sync --locked
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --with matplotlib python scripts/kernel/end_of_half_calibration.py
```

The script writes `results.json`, `calibration.png` (220 dpi) and vector `calibration.pdf`. JSON is deterministic; seeds, bootstrap repetitions and SHA-256 input digests are recorded. No refit, policy, simulator rollout or data download is involved.

The cohort is the existing evaluator's known-endpoint clean scrimmage snaps, including regular season, postseason and overtime. The four main strata partition that cohort: Q2 ≤120 s; Q4 ≤120 s; Q2/Q4 >120 to ≤300 s; everything else (including overtime). Q4 ≤120 s is additionally split by pre-snap offense score differential (<0 versus ≥0); these subgroups overlap the Q4 parent and must not be added to the partition counts. The kernel was trained on 2022–23; 2024 is validation and 2025 test, both inspected here without selecting or modifying a model.

The log score reuses `kernel.evaluate.target_cell_probs`, the same mechanism-plus-yardage-bin or TD/safety-tail likelihood used by `snap_probabilities`. It averages the same seeded subset of 200 posterior draws, caching identical targets, and mixes each snap's own offense×defense weights. Focused tests establish equivalence to `snap_probabilities`. Scores exclude OOB and duration, as the existing scored target does. A log score is a predictive score, not an observed-minus-predicted rate; JSON uses a zero reference to carry it through the common bootstrap machinery.

Event probabilities use the default shipped sampler's posterior-mean cell laws at the real field position, mixed by the real soft call weights. Incomplete, sack and interception refer to the evaluator's mutually exclusive mechanisms, not all overlapping PBP flags. Offense TD and gain ≥10 or TD follow the existing evaluation definitions.

**OOB is a component calibration check**, conditional on observed non-scoring `play` mechanism snaps and their observed gain bins. Its denominator excludes incompletions, sacks, turnovers, touchdowns and safeties, exactly as the conjugate fit does; its prediction mixes offense weights with the shipped Beta means. This is not an unconditional probability of an OOB snap. Component sample sizes are shown separately. Missing OOB flags use the fit's false convention.

**Live duration is a pre-snap predictive check**, integrating over offense×defense, mechanism and legal/censored realized gain groups. It uses the shipped default moment-matched lognormal law, with the sampler's physical duration bounds, rather than the exact NIG Student-t predictive or posterior parameter draws. The observed and predictive medians are the pooled duration median and the median of the pooled mixture over the same valid-label snaps. Coverage uses each snap's own central equal-tailed 50%/90% predictive interval, endpoints included; its residual is coverage minus nominal coverage. Predictions are not capped at quarter time: NGS measures full snap-to-dead duration, including plays ending after expiry. Thus this diagnoses the live-duration component, not the amount actually removed from the quarter clock or between-play runoff.

All 95% intervals resample whole games within each season (2,000 repetitions). The same sampled game multiplicities are used in every stratum and its reference, preserving covariance when differencing calibration errors. Mean residuals are snap-weighted ratio estimators, and median residuals are differences of medians recomputed in each resample. These are held-out sampling intervals conditional on fixed model artifacts and soft labels; they exclude fitting, label and structural uncertainty. The comparisons are descriptive and unadjusted for multiple testing.

## Interpretation and limitations

Clock-relevant errors are particularly consequential for an end-of-half controller: OOB changes whether time runs after the play (Q2 final 2:00 and Q4 final 5:00 under the rules), and live seconds change the time available even on clock-stopping plays. The combined 2:00–5:00 stratum mixes Q2 (OOB generally restarts on ready) with Q4 (OOB stops until snap), so its average cannot identify those distinct rule effects. Incompletions also stop the clock; sack, interception, touchdown and explosive-gain errors change game value and can affect clock paths. They matter, but their rate errors and the joint log score do not by themselves establish a need for a clock-conditioned OOB component. OOB outside the relevant rule windows is not the same lost clock-stop opportunity. This study does not quantify the change in optimal policy or win probability from any discrepancy.

Prevent labels are defined only inside the end-of-half window, so Prevent soft mass concentrates there. Clock strata therefore differ in label support as well as field position, calls, teams and tactical intent. Using each snap's own labels controls their mixture in the prediction, but does not create exchangeability or identify a causal clock effect. Labels also use retrospective evidence (including throw depth and sack/scramble timing); this is not a deployable pre-snap call predictor. The intervals omit this label uncertainty, consistent with the limits raised in #77. No result establishes identifiable latent intended calls or causal action payoffs.

This is a clean-play, known-endpoint assessment, not a check of penalty, spike, kneel, timeout, fourth-down-policy or between-play-runoff behavior. Live-time missingness may be selective, and component populations differ. Averages may hide calibration variation within a stratum; the Q4 score split helps but does not remove that issue. Refs #89, #77; no shipped laws or existing report numbers are changed.

