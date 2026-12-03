# What counts as Prevent

Prevent is one of the four defensive calls in the transition kernel (prevent, aggressive, balanced man, balanced zone), and the action space requires it. Its definition is partly subjective. This page is the shared working definition for anyone labeling, auditing or modeling it. Issue #36 holds the history.

## Working definition

Prevent is a late-half shell that gives up short gains to stop big plays and keep the clock running. On film, call it Prevent when **all** of these hold:

1. **Clock context.** Roughly the last two minutes of the first half, or of the game when the defense is protecting a lead. The existing film sample's confirmed Prevent calls all came with 0:53 or less left.
2. **Deep, extra DBs.** Usually dime or more (6+ DBs; every 7+ DB look reviewed so far was Prevent). Two safeties aligned very deep, about 20–25 yards. The other DBs play with a soft cushion of about 10 yards.
3. **Light rush and light box.** Three rushers (drop 8) is the textbook version. **Four down linemen rushing to contain the QB is common in the NFL and still counts.** The box is light, usually 4 or fewer.

A drop-8 coverage on its own is **not** Prevent. Teams drop 8 on normal downs to disrupt quick-game timing ("quasi-prevent"). What separates Prevent is the **depth** of the secondary combined with the end-of-half context.

Prevent can be called against runs. Six film-confirmed runs against Prevent exist.

## Ambiguities and how we resolve them

| Case | Resolution |
| --- | --- |
| Soft two-deep zone late in Q4 with 1–2 minutes left | Check for Prevent depth and dime-or-heavier personnel on film. A normal two-deep alignment is balanced zone. |
| Drop 8 with normal safety depth | Not Prevent (quasi-prevent / balanced zone). |
| Four-man rush with dime and deep safeties at the end of a half | Prevent. |
| Conservative play calling in general ("playing not to lose") | Not a defensive call. Label only what the alignment shows. |
| PFF/NGS charting says no | Not decisive. Film review found PFF missed about half of real Prevent plays. |

## How the labeler implements it

`src/football_transition/mdp_optimized/defensive_actions/situational_prevent.py`. Results are in [film-results.md](../reports/prevent-detection/film-results.md).

- The window is the last 120 s of Q2 (offense 35+ yards out), or the last 120 s of Q4 with the offense trailing by any margin and 25+ yards out.
- **Tracking tier** (where BDB tracking exists): ≤4 defenders within 2 yd of the ball, plus either dime with a box of 4 or fewer, or two safeties 15+ yd deep with a light box or dime. A box over 5 or more than 4 initial rushers vetoes the call.
- **Portable tier** (nflverse only): 7+ DBs, or 6 DBs with a box of 4 or fewer. An observed 5+ rushers vetoes the call.
- The situation defines the *label* only. The transition kernel receives the action label and excludes clock and score as features.

The declared selection rule favored the 120 s window if film precision stayed at or above 75% and NGS 2021 precision fell by at most one third relative to 60 s. The selected rule reached 82.4% on the film sample, which already informed the thresholds. NGS 2021 precision was 22.9% versus 31.9% at 60 s, a relative drop of 28.3%. NGS under-records Prevent, so these precision figures are lower bounds against the incomplete charting. The 15 yd tracking threshold and unrestricted Q4 lead passed both limits without changing either gate. [Grid results](../reports/prevent-detection/film-results.md#threshold-grid)

## Sources

- Owner film review, 2026-12-02 and 2026-12-03: [film-gold-labels.csv](../reports/prevent-detection/film-gold-labels.csv), with summaries in the #36 comments.
- Michael MacKelvie, ["Why Teams Come Back – The Rubber Band Effect"](https://www.youtube.com/watch?v=8By4b6cTVFU) (paraphrased from auto-captions):
  - [5:02](https://www.youtube.com/watch?v=8By4b6cTVFU&t=302): definition, drop 11 vs drop 8, and "a little ambiguous"
  - [6:19](https://www.youtube.com/watch?v=8By4b6cTVFU&t=379): drop 8 is not only Prevent ("quasi-prevent")
  - [2:50](https://www.youtube.com/watch?v=8By4b6cTVFU&t=170): Vikings film with 7 DBs and safeties 20–25 yd deep
  - [8:05](https://www.youtube.com/watch?v=8By4b6cTVFU&t=485): safety depth creeps deeper late in games
  - [9:42](https://www.youtube.com/watch?v=8By4b6cTVFU&t=582): coaches' possession math for when to use it
  - [14:58](https://www.youtube.com/watch?v=8By4b6cTVFU&t=898): offenses attack it with short sideline throws

  The video describes a window of about two minutes and notes that some late soft shells blur into Prevent.
