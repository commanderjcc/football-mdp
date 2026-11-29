<img src="assets/icon.svg" width="64" height="64" alt="">

# test-football-model

## Goal

Model a football game as a Markov decision process (MDP) and predict the probability distribution of transitions between plays. Given the current game state, offensive and defensive play calls, and context such as team strength, the model should describe the next game state: for example, where the next play starts and how much time runs off the clock.

A play call is a broad category of action, such as an inside run or deep pass on offense and Cover-0 or drop eight on defense. The goal covers every snap, including special teams.

## Requirements

- Predict distributions over next-play states and elapsed time, conditioned on the current state, both teams’ play calls, and relevant context.
- Account for every kind of snap, including offensive plays, kicks, and other special-teams plays.
- Use NFL play-by-play and participation data while preserving the source records for inspection.
- Document data sources, coverage, and limitations, and provide a repeatable way to obtain the data.

See the [dataset guide](docs/data.md) for sources and download instructions.
