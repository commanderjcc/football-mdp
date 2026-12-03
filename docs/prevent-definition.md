# What counts as Prevent

Prevent is one of the four defensive calls in the transition kernel (prevent, aggressive, balanced man, balanced zone), and the action space requires it. Its definition is partly subjective. This page is the shared working definition for anyone labeling, auditing or modeling it. Issue #36 holds the history.

## Working definition

Prevent is a late-half shell that gives up short gains to stop big plays and keep the clock running. On film, call it Prevent when **all** of these hold:

1. **Clock context.** The last minute or so of the first half, or of the game when the defense is protecting a lead. Every film-confirmed Prevent so far had 0:53 or less left.
2. **Deep, extra DBs.** Usually dime or more (6+ DBs; every 7+ DB look reviewed so far was Prevent). Two safeties aligned very deep, about 20–25 yards. The other DBs play with a soft cushion of about 10 yards.
3. **Light rush and light box.** Three rushers (drop 8) is the textbook version. **Four down linemen rushing to contain the QB is common in the NFL and still counts.** The box is light, usually 4 or fewer.

A drop-8 coverage on its own is **not** Prevent. Teams drop 8 on normal downs to disrupt quick-game timing ("quasi-prevent"). What separates Prevent is the **depth** of the secondary combined with the end-of-half context.

Prevent can be called against runs. Six film-confirmed runs against Prevent exist.

## Ambiguities and how we resolve them

| Case | Resolution |
| --- | --- |
| Soft two-deep zone late in Q4 with 1–2 minutes left | Not Prevent unless the safeties are at Prevent depth and the DB count is dime or more. The round-2 film review tests the 1:00–1:14 range. |
| Drop 8 with normal safety depth | Not Prevent (quasi-prevent / balanced zone). |
| Four-man rush with dime and deep safeties at the end of a half | Prevent. |
| Conservative play calling in general ("playing not to lose") | Not a defensive call. Label only what the alignment shows. |
| PFF/NGS charting says no | Not decisive. Film review found PFF missed about half of real Prevent plays. |

## How the labeler implements it

`src/football_transition/mdp_optimized/defensive_actions/situational_prevent.py`. Results are in [film-results.md](../reports/prevent-detection/film-results.md).

- The window is the last 60 s of Q2 (offense 35+ yards out), or the last 60 s of Q4 with the offense trailing and 25+ yards out.
- **Tracking tier** (where BDB tracking exists): ≤4 defenders within 2 yd of the ball, plus either dime with a box of 4 or fewer, or two safeties 15+ yd deep with a light box or dime. A box over 5 or more than 4 initial rushers vetoes the call.
- **Portable tier** (nflverse only): 7+ DBs, or 6 DBs with a box of 4 or fewer. An observed 5+ rushers vetoes the call.
- The situation defines the *label* only. Clock and score must not enter the transition kernel as features.

## Sources

- Owner film review, 2026-12-02 and 2026-12-03: [film-gold-labels.csv](../reports/prevent-detection/film-gold-labels.csv), with summaries in the #36 comments.
- Michael MacKelvie, ["Why Teams Come Back – The Rubber Band Effect"](https://www.youtube.com/watch?v=8By4b6cTVFU) (paraphrased from auto-captions):
  - [5:02](https://www.youtube.com/watch?v=8By4b6cTVFU&t=302): definition, drop 11 vs drop 8, and "a little ambiguous"
  - [6:19](https://www.youtube.com/watch?v=8By4b6cTVFU&t=379): drop 8 is not only Prevent ("quasi-prevent")
  - [2:50](https://www.youtube.com/watch?v=8By4b6cTVFU&t=170): Vikings film with 7 DBs and safeties 20–25 yd deep
  - [8:05](https://www.youtube.com/watch?v=8By4b6cTVFU&t=485): safety depth creeps deeper late in games
  - [9:42](https://www.youtube.com/watch?v=8By4b6cTVFU&t=582): coaches' possession math for when to use it
  - [14:58](https://www.youtube.com/watch?v=8By4b6cTVFU&t=898): offenses attack it with short sideline throws

  The video gives a broader clock window (under about 2:00) than our film data supports. It counts late "prevent-style" soft shells, which it admits blur into Prevent.
