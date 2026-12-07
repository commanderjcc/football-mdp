"""Exact backward induction over one possession: the end-of-half analogue of the pseudo-full game.

Within a possession the score margin is fixed, and every score or change of
possession ends it. The possessing team ("O") faces a finite game over
(clock second, yardline, down, distance, both teams' timeouts). Its
possession-end values come from ``Continuation``: tries, kickoffs, punts and
the next possession, scored with the win-probability leaf. The game is
solved backward in clock time, like Melville et al.'s pseudo-full-game manager.

Each snap is a simultaneous zero-sum game. The offense picks run, screen,
short or deep; the defense picks Prevent, aggressive, balanced man or
balanced zone. Kneel, spike, field goal and punt are offense rows that the
defense call cannot affect. Each dead ball with a running clock is a
sequential choice: the offense either calls a timeout or leaves the
decision to the defense, then picks a tempo. Values are O's win probability.

``lindsey()`` reuses the same machinery for the Lindsey strategy: a one-snap
lookahead whose frontier, the next snap after the clock decision, is scored
by the leaf instead of by recursion.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import ClassVar

import numpy as np
from scipy import sparse

from football_transition.core.dataset import DEFENSE, OFFENSE
from football_transition.kernel.data import BIN_OF_GAIN, GAIN_MIN, band_of
from football_transition.transition.clock import WARNING_SECONDS, clock_zone
from football_transition.transition.step import KNEEL_SECONDS

from .laws import FG_MAX_YARDLINE, INCOMPLETE, PUNT_MIN_YARDLINE, SACK, TURNOVER, PlanningLaws
from .matrix import solve_games
from .value import Leaf

SPECIAL_ACTIONS = ("kneel", "spike", "field_goal", "punt")
ACTIONS = (*OFFENSE, *SPECIAL_ACTIONS)
TEMPOS = ("hurry", "normal", "drain")
NY, ND, NT = 99, 4, 4  # yardlines, downs, timeout counts 0..3
AB = NT * NT
GAME_TOLERANCE = 1e-6  # payoffs are float32 win probabilities; ties closer than this are ties
KNEEL_SAFE_YARDLINE = 95  # four kneels of a yard each from here stay out of the end zone


class Continuation:
    """O's win probability at the end of its possession, by score margin (O's view), over (t, A, B).

    ``A`` and ``B`` are O's and the opponent's timeouts; ``t`` is the clock after the
    play that ended the possession. Choices made at possession ends are optimized:
    the scoring team's try, and the kicking team's onside or regular kickoff.
    Kick-return and kick-coverage scores (well under 1% of kicks) are scored by the
    leaf at a typical next start instead of by recursion.

    A new possession is worth at least what four kneels guarantee the team with the ball:
    the chance they run out the clock times the end-of-half value (``kneel_out``). The leaf
    never reaches 0 or 1, so without this floor a turnover on downs to a leader who can
    kneel looked better than playing on.
    """

    def __init__(self, laws: PlanningLaws, leaf: Leaf, receives_second_half: bool):
        self.laws, self.leaf, self.receives = laws, leaf, bool(receives_second_half)
        self.q, self.horizon = laws.quarter, laws.horizon
        self.t = np.arange(laws.horizon + 1)
        self._a = np.arange(NT)[:, None]
        self._b = np.arange(NT)[None, :]
        kneel = self.kneel_out()  # (t, defense timeouts)
        self._o_kneels = kneel[:, None, :]  # (t, A, B): O has the ball, B defends
        self._opp_kneels = kneel[:, :, None]  # the opponent has the ball, A defends
        self.end = cache(self._end)
        self.opp_ball = cache(self._opp_ball)
        self.own_ball = cache(self._own_ball)
        self.kick = cache(self._kick)
        self.receive = cache(self._receive)
        self.free_kick = cache(self._free_kick)
        self.touchdown = cache(self._touchdown)
        self.defense_touchdown = cache(self._defense_touchdown)
        self.ball_at = cache(self._ball_at)
        self.kick_choice = cache(self._kick_choice)

    def kneel_out(self) -> np.ndarray:
        """(t, defense timeouts): probability that four kneels from 1st down run out the clock.

        The defense stops the first runoffs with its timeouts, called at once. The others
        are drain-tempo runoffs, drawn from a law that no simulator draw inside the
        two-minute warning falls below (``laws.drain_floor``, the lower end of both zones'
        quantile functions), so the probability is a lower bound. Each kneel takes
        ``KNEEL_SECONDS``.
        Above the two-minute warning (horizons beyond 120 s) the warning would stop a runoff,
        so no floor is claimed there.
        """
        T = len(self.t)
        drained = np.zeros((T, 4))  # P(the unstopped runoffs drain at least s seconds)
        reach = np.zeros((4, T))  # reach[n, s]: n runoffs drain >= s
        reach[0, 0] = 1.0
        pmf = self.laws.drain_floor
        for n in range(1, 4):
            for s in range(T):
                left = s - np.arange(pmf.size)
                reach[n, s] = pmf @ np.where(left <= 0, 1.0, reach[n - 1, np.clip(left, 0, T - 1)])
        need = np.maximum(np.ceil(self.t - 4 * KNEEL_SECONDS), 0).astype(int)
        for d in range(NT):
            drained[:, d] = reach[max(0, 3 - d), need]
        if self.q in (2, 4):
            drained[self.t > WARNING_SECONDS] = 0.0
        return drained

    # ------------------------------------------------------------ leaf states

    def _end(self, margin: int) -> float:
        if self.q == 4:
            return 1.0 if margin > 0 else 0.5 if margin == 0 else 0.0
        atoms = self.laws.kickoffs["standard"]
        live = atoms.points == 0
        p = atoms.probability[live] / atoms.probability[live].sum()
        receiver_has_ball = atoms.receiving[live]
        receiving = self.receives  # does O receive the second-half kickoff
        own = receiving == receiver_has_ball  # O has the ball after the kick
        wp = self.leaf(np.where(own, margin, -margin), 3, 900 - atoms.seconds[live], atoms.yardline[live], 1,
                       np.minimum(10, atoms.yardline[live]), 3, 3, 0)
        return float(np.sum(p * np.where(own, wp, 1 - wp)))

    def _opp_ball(self, margin: int) -> np.ndarray:
        """(t, opponent yardline, A, B): the opponent has 1st down at its yardline."""
        y = np.arange(1, NY + 1)[None, :, None, None]
        t = self.t[:, None, None, None]
        wp = self.leaf(-margin, self.q, t, y, 1, np.minimum(10, y), self._b[None, None], self._a[None, None],
                       not self.receives)
        floor = self._opp_kneels[:, None] * (1 - self.end(margin)) * (y <= KNEEL_SAFE_YARDLINE)
        value = np.minimum(1 - wp, 1 - floor)
        value[0] = self.end(margin)
        return value

    def _own_ball(self, margin: int) -> np.ndarray:
        """(t, own yardline, A, B): O has 1st down at its yardline."""
        y = np.arange(1, NY + 1)[None, :, None, None]
        t = self.t[:, None, None, None]
        value = self.leaf(margin, self.q, t, y, 1, np.minimum(10, y), self._a[None, None], self._b[None, None],
                          self.receives)
        value = np.maximum(value, self._o_kneels[:, None] * self.end(margin) * (y <= KNEEL_SAFE_YARDLINE))
        value[0] = self.end(margin)
        return value

    # ------------------------------------------------------------ kicks

    def _kick_atoms(self, margin: int, atoms, o_kicks: bool) -> np.ndarray:
        """(t, A, B) value of a kick's outcomes; ``o_kicks`` says whether O is the kicking team."""
        idx = np.maximum(self.t[:, None] - atoms.seconds[None, :], 0)
        live = atoms.points == 0
        opp, own = self.opp_ball(margin), self.own_ball(margin)
        receiver, kicker = (opp, own) if o_kicks else (own, opp)
        out = np.zeros((len(self.t), NT, NT))
        for mask, table in ((live & atoms.receiving, receiver), (live & ~atoms.receiving, kicker)):
            if mask.any():
                out += np.einsum("tnab,n->tab", table[idx[:, mask], atoms.yardline[mask] - 1],
                                 atoms.probability[mask])
        for pts in np.unique(atoms.points[~live]):
            mask = atoms.points == pts
            out += np.einsum("tnab,n->tab", self._rare_kick_score(margin, int(pts), o_kicks)[idx[:, mask]],
                             atoms.probability[mask])
        return out

    def _rare_kick_score(self, margin: int, kicker_points: int, kicker_is_o: bool) -> np.ndarray:
        pts = kicker_points if kicker_is_o else -kicker_points
        xp = self.laws.tries["extra_point"]
        if abs(pts) == 6:  # the scorer's try is taken as an expected extra point; ball at the scorer's 30
            return self.ball_at(margin + round(np.sign(pts) * (6 + xp)), 70, own=pts < 0)
        # A safety: the team that conceded it free-kicks from its 20; the other starts near midfield.
        return self.ball_at(margin + pts, 60, own=pts > 0)

    def _ball_at(self, margin: int, yardline: int, own: bool) -> np.ndarray:
        """(t, A, B): one column of ``own_ball`` / ``opp_ball`` without the full table."""
        t = self.t[:, None, None]
        if own:
            value = self.leaf(margin, self.q, t, yardline, 1, 10, self._a[None], self._b[None], self.receives)
            value = np.maximum(value, self._o_kneels * self.end(margin) * (yardline <= KNEEL_SAFE_YARDLINE))
        else:
            value = 1 - self.leaf(-margin, self.q, t, yardline, 1, 10, self._b[None], self._a[None],
                                  not self.receives)
            value = np.minimum(value, 1 - self._opp_kneels * (1 - self.end(margin)) * (yardline <= KNEEL_SAFE_YARDLINE))
        value = np.array(value, dtype=float)
        value[0] = self.end(margin)
        return value

    def _kick_value(self, margin: int, kind: str) -> np.ndarray:
        return self._kick_atoms(margin, self.laws.kickoffs[kind], o_kicks=True)

    def _receive_value(self, margin: int, kind: str) -> np.ndarray:
        return self._kick_atoms(margin, self.laws.kickoffs[kind], o_kicks=False)

    def _kick(self, margin: int) -> np.ndarray:
        return np.maximum(self._kick_value(margin, "standard"), self._kick_value(margin, "onside"))

    def _kick_choice(self, margin: int) -> np.ndarray:
        """(t, A, B) True where O's onside kick is worth more than a regular kickoff."""
        return self._kick_value(margin, "onside") > self._kick_value(margin, "standard")

    def _receive(self, margin: int) -> np.ndarray:
        return np.minimum(self._receive_value(margin, "standard"), self._receive_value(margin, "onside"))

    def _free_kick(self, margin: int) -> np.ndarray:
        return self._kick_value(margin, "safety")

    # ------------------------------------------------------------ scores

    def try_values(self, margin: int) -> dict[str, np.ndarray]:
        """O just scored a touchdown (margin before the six points); (t, A, B) per try."""
        p = self.laws.tries
        base = self.kick(margin + 6)
        return {"extra_point": p["extra_point"] * self.kick(margin + 7) + (1 - p["extra_point"]) * base,
                "two_point": p["two_point"] * self.kick(margin + 8) + (1 - p["two_point"]) * base}

    def _touchdown(self, margin: int) -> np.ndarray:
        values = self.try_values(margin)
        return np.maximum(values["extra_point"], values["two_point"])

    def _defense_touchdown(self, margin: int) -> np.ndarray:
        p = self.laws.tries
        base = self.receive(margin - 6)
        return np.minimum(p["extra_point"] * self.receive(margin - 7) + (1 - p["extra_point"]) * base,
                          p["two_point"] * self.receive(margin - 8) + (1 - p["two_point"]) * base)

    def safety(self, margin: int) -> np.ndarray:
        return self.free_kick(margin - 2)

    # ------------------------------------------------------------ fourth-down kicks

    def field_goal(self, margin: int) -> np.ndarray:
        """(snap t, yardline, A, B); attempts beyond ``FG_MAX_YARDLINE`` are -inf."""
        c = self.laws.field_goal_seconds
        after = np.maximum(self.t - c, 0)
        y = np.arange(1, NY + 1)
        spot = np.clip(y + 7, 20, 99)  # a miss gives the opponent the spot of the kick
        p = self.laws.field_goal[:, :, None, None]
        value = p * self.kick(margin + 3)[after][:, None] + (1 - p) * self.opp_ball(margin)[after][:, 100 - spot - 1]
        value[:, FG_MAX_YARDLINE:] = -np.inf
        value[0] = -np.inf
        return value

    def punt(self, margin: int) -> np.ndarray:
        value = np.full((len(self.t), NY, NT, NT), -np.inf)
        rare = {6: self.touchdown(margin), -6: self.defense_touchdown(margin)}
        opp, own = self.opp_ball(margin), self.own_ball(margin)
        for y, atoms in self.laws.punts.items():
            idx = np.maximum(self.t[:, None] - atoms.seconds[None, :], 0)
            live = atoms.points == 0
            total = np.zeros((len(self.t), NT, NT))
            # Receiving team's ball; a blocked punt the kicking team recovers short of the line
            # on 4th down also goes to the opponent; a recovered muff is a new series for O.
            for mask, table, spot in ((live & atoms.receiving, opp, atoms.yardline),
                                      (live & ~atoms.receiving & atoms.blocked, opp, 100 - atoms.yardline),
                                      (live & ~atoms.receiving & ~atoms.blocked, own, atoms.yardline)):
                if mask.any():
                    total += np.einsum("tnab,n->tab", table[idx[:, mask], spot[mask] - 1], atoms.probability[mask])
            for pts in np.unique(atoms.points[~live]):
                mask = atoms.points == pts
                table = rare.get(int(pts))
                if table is None:
                    table = self._rare_kick_score(margin, int(pts), kicker_is_o=True)
                total += np.einsum("tnab,n->tab", table[idx[:, mask]], atoms.probability[mask])
            value[:, y - 1] = total
        value[0] = -np.inf
        return value


@dataclass(frozen=True)
class SnapDecision:
    payoff: np.ndarray  # (4 offense calls, defense calls)
    special: np.ndarray  # (4,) kneel, spike, field goal, punt; -inf when unavailable
    value: float
    offense: np.ndarray  # probabilities over ACTIONS
    defense: np.ndarray  # probabilities over the defense calls


@dataclass(frozen=True)
class ClockOptions:
    tempo: np.ndarray  # (3,) value of each tempo with no timeout
    offense_timeout: float  # -inf without a timeout
    defense_timeout: float  # +inf without a timeout

    @property
    def offense_calls_timeout(self) -> bool:
        return self.offense_timeout > self.defense_response + 1e-12

    @property
    def defense_response(self) -> float:
        return min(self.defense_timeout, float(self.tempo.max()))

    @property
    def defense_calls_timeout(self) -> bool:
        return self.defense_timeout < float(self.tempo.max()) - 1e-12

    @property
    def best_tempo(self) -> str:
        """Ties (e.g. any runoff ends the half) go to the normal tempo."""
        best = self.tempo.max()
        for i in (1, 2, 0):
            if self.tempo[i] >= best - 1e-9:
                return TEMPOS[i]
        raise AssertionError

    @property
    def value(self) -> float:
        return max(self.offense_timeout, self.defense_response)


@dataclass
class Tables:
    snap: np.ndarray  # (T + 1, NP, 4, 4) value at the snap
    dead: np.ndarray | None  # (T + 1, NP, 4, 4) running-clock dead-ball values; None: computed on query
    rows: np.ndarray | None  # (T + 1, R, 16) frontier rows; only kept while solving
    solved: bool  # True: backward induction; False: Lindsey (leaf at the next snap)


class PossessionGame:
    _shared: ClassVar[dict] = {}  # per (laws, leaf, ...) objects reused across margins in one process

    def __init__(self, laws: PlanningLaws, leaf: Leaf, margin: int, receives_second_half: bool = False,
                 max_to_go: int = 20, defense_calls: tuple[str, ...] = DEFENSE):
        self.laws, self.leaf, self.margin = laws, leaf, int(margin)
        self.q, self.horizon, self.k = laws.quarter, laws.horizon, max_to_go
        self.calls = tuple(defense_calls)
        self.d_index = [DEFENSE.index(c) for c in self.calls]
        key = (id(laws), id(leaf), bool(receives_second_half))
        if key not in self._shared:
            self._shared[key] = Continuation(laws, leaf, receives_second_half)
        self.cont = self._shared[key]
        self.np = NY * ND * self.k
        y, dn, k = np.meshgrid(np.arange(1, NY + 1), np.arange(1, ND + 1), np.arange(1, self.k + 1), indexing="ij")
        self.y, self.dn, self.togo = y.ravel(), dn.ravel(), k.ravel()
        # Frontier row layout: running-clock and stopped-clock dead balls, touchdown, safety,
        # turnover on downs at each yardline, and interception / lost fumble at each play start.
        self.RUN, self.STOP = 0, self.np
        self.TD, self.SAF = 2 * self.np, 2 * self.np + 1
        self.TOD = self.SAF + 1
        self.INT = self.TOD + NY
        self.FUM = self.INT + 4 * NY
        self.R = self.FUM + 4 * NY
        self._build_specials()
        key = (id(laws), max_to_go, self.calls)
        if key not in self._shared:
            self._shared[key] = [self._scrimmage_matrix(o) for o in range(4)]
        self._matrices = self._shared[key]
        self._kneel_row, self._spike_row = self._special_rows()

    # ------------------------------------------------------------ indexing

    def index(self, y, dn, k) -> np.ndarray:
        y = np.clip(np.rint(y), 1, NY).astype(int)
        k = np.clip(np.minimum(np.ceil(np.asarray(k) - 1e-9), y), 1, self.k).astype(int)
        return ((y - 1) * ND + (np.asarray(dn) - 1)) * self.k + (k - 1)

    def _build_specials(self) -> None:
        c, m = self.cont, self.margin
        T = self.horizon + 1
        self.td = c.touchdown(m).reshape(T, AB)
        self.saf = c.safety(m).reshape(T, AB)
        opp = c.opp_ball(m)
        self.tod = opp[:, ::-1].reshape(T, NY, AB)  # O's yardline y -> opponent at 100 - y
        dtd = c.defense_touchdown(m).reshape(T, 1, AB)
        law, td = self.laws.turnover, self.laws.turnover_td
        flat = opp.reshape(T, NY, AB)
        self.turnovers = np.empty((2, 4, T, NY, AB))
        for mech in range(2):
            for o in range(4):
                returns = np.einsum("yz,tza->tya", law[mech, o], flat)
                p = td[mech, o][None, :, None]
                self.turnovers[mech, o] = p * dtd + (1 - p) * returns
        self.fg = c.field_goal(m).reshape(T, NY, AB)
        self.punt = c.punt(m).reshape(T, NY, AB)

    def _scrimmage_matrix(self, o: int):
        """Sparse law from (defense call, state) rows to (time group, frontier row) columns."""
        laws, R = self.laws, self.R
        rows, cols, vals = [], [], []
        y, dn, k = self.y, self.dn, self.togo
        band = band_of(y)
        f = np.arange(self.np)
        y2 = np.arange(1, NY + 1)[None, :]
        gain = y[:, None] - y2  # interior gains: every legal next yardline
        gi = gain - GAIN_MIN
        group = BIN_OF_GAIN[gi]
        first = gain >= k[:, None]
        nxt_first = self.index(np.broadcast_to(y2, gain.shape), 1, np.minimum(10, y2))
        later = np.where(first, nxt_first,
                         self.index(np.broadcast_to(y2, gain.shape), np.minimum(dn[:, None] + 1, 4),
                                    np.minimum(k[:, None] - gain, self.k)))
        turnover_on_downs = (~first) & (dn[:, None] == 4)
        oob = laws.oob[o][group]
        for di, d in enumerate(self.d_index):
            r = di * self.np + f
            mech = laws.mech[o, d, band]
            play = laws.play[o, d, band] * mech[:, :1]
            sack = laws.sack[o, d, band] * mech[:, 2:3]
            up = np.cumsum(play[:, ::-1], axis=1)[:, ::-1]
            low = np.cumsum(play, axis=1)
            td_p = up[f, y - GAIN_MIN]
            saf_p = low[f, y - 100 - GAIN_MIN]
            p = play[f[:, None], gi]
            run_col = np.where(turnover_on_downs, self.TOD + y2 - 1, self.RUN + later)
            stop_col = np.where(turnover_on_downs, self.TOD + y2 - 1, self.STOP + later)
            moving = np.where(turnover_on_downs, 1.0, 1 - oob)
            rows += [r, r, np.repeat(r, NY), np.repeat(r, NY)]
            cols += [BIN_OF_GAIN[y - GAIN_MIN] * R + self.TD, BIN_OF_GAIN[y - 100 - GAIN_MIN] * R + self.SAF,
                     (group * R + run_col).ravel(), (group * R + stop_col).ravel()]
            vals += [td_p, saf_p, (p * moving).ravel(), (p * np.where(turnover_on_downs, 0.0, oob)).ravel()]
            # Incomplete: the clock stops; a 4th-down incompletion turns the ball over.
            inc = np.where(dn == 4, self.TOD + y - 1, self.STOP + self.index(y, np.minimum(dn + 1, 4), k))
            rows.append(r)
            cols.append(INCOMPLETE * R + inc)
            vals.append(mech[:, 1])
            # Sack: the clock runs; gain <= 0 so the next yardline is at or behind the line.
            sack_low = np.cumsum(sack, axis=1)
            ps = np.where(gain <= 0, sack[f[:, None], gi], 0.0)
            sack_next = np.where(dn[:, None] == 4, self.TOD + y2 - 1,
                                 self.RUN + self.index(np.broadcast_to(y2, gain.shape), np.minimum(dn[:, None] + 1, 4),
                                                       np.minimum(k[:, None] - gain, self.k)))
            rows += [r, np.repeat(r, NY)]
            cols += [np.full(self.np, SACK * R + self.SAF), (SACK * R + sack_next).ravel()]
            vals += [sack_low[f, y - 100 - GAIN_MIN], ps.ravel()]
            rows += [r, r]
            cols += [TURNOVER * R + self.INT + o * NY + y - 1, TURNOVER * R + self.FUM + o * NY + y - 1]
            vals += [mech[:, 3], mech[:, 4]]
        rows, cols, vals = (np.concatenate(x) for x in (rows, cols, vals))
        keep = vals > 1e-12
        rows, cols, vals = rows[keep], cols[keep], vals[keep]
        used, compact = np.unique(cols, return_inverse=True)
        matrix = sparse.csr_matrix((vals.astype(np.float32), (rows, compact)),
                                   shape=(len(self.calls) * self.np, used.size))
        matrix.sum_duplicates()
        return matrix, used // R, used % R

    def _special_rows(self) -> tuple[np.ndarray, np.ndarray]:
        y, dn, k = self.y, self.dn, self.togo
        y1 = y + 1
        kneel = np.where(y1 >= 100, self.SAF,
                         np.where(dn == 4, self.TOD + np.minimum(y1, NY) - 1,
                                  self.RUN + self.index(np.minimum(y1, NY), np.minimum(dn + 1, 4),
                                                        np.minimum(k + 1, self.k))))
        spike = np.where(dn == 4, -1, self.STOP + self.index(y, np.minimum(dn + 1, 4), k))
        return kneel, spike

    # ------------------------------------------------------------ frontier rows

    def _rows(self, t: int, snap: np.ndarray, dead: np.ndarray) -> np.ndarray:
        """All frontier rows at clock ``t`` (R, 16)."""
        out = np.empty((self.R, AB), dtype=np.float32)
        out[self.RUN:self.STOP] = dead.reshape(self.np, AB)
        out[self.STOP:self.TD] = snap.reshape(self.np, AB)
        out[self.TD] = self.td[t]
        out[self.SAF] = self.saf[t]
        out[self.TOD:self.INT] = self.tod[t]
        out[self.INT:self.FUM] = self.turnovers[0, :, t].reshape(4 * NY, AB)
        out[self.FUM:] = self.turnovers[1, :, t].reshape(4 * NY, AB)
        return out

    def _frontier(self, tables: Tables, t: int, after: int, index: np.ndarray) -> np.ndarray:
        """Frontier rows ``index`` (n, 16) at clock ``after`` for a snap at ``t``."""
        index = np.asarray(index)
        crossed = self.q in (2, 4) and t > WARNING_SECONDS >= after
        if tables.rows is not None and not crossed:
            return tables.rows[after][index]
        out = np.empty((index.size, AB), dtype=np.float32)
        run = (index >= self.RUN) & (index < self.STOP)
        if run.any():
            states = index[run] - self.RUN
            if crossed:  # a play that ran through the two-minute warning stops the clock
                out[run] = tables.snap[after][states].reshape(-1, AB)
            elif tables.dead is not None:
                out[run] = tables.dead[after][states].reshape(-1, AB)
            else:  # tables loaded from disk keep only snap values; rebuild just these dead balls
                out[run] = self._dead_value(tables.snap, after, states).reshape(-1, AB)
        blocks = ((self.STOP, self.TD, tables.snap[after].reshape(self.np, AB)),
                  (self.TD, self.SAF, self.td[after][None]), (self.SAF, self.TOD, self.saf[after][None]),
                  (self.TOD, self.INT, self.tod[after]),
                  (self.INT, self.FUM, self.turnovers[0, :, after].reshape(4 * NY, AB)),
                  (self.FUM, self.R, self.turnovers[1, :, after].reshape(4 * NY, AB)))
        for lo, hi, source in blocks:
            mask = (index >= lo) & (index < hi)
            if mask.any():
                out[mask] = source[index[mask] - lo]
        return out

    def _time_weights(self, o: int, t: int) -> np.ndarray:
        time = self.laws.time[o]
        if t >= time.shape[1] - 1:
            return time
        w = time[:, : t + 1].copy()
        w[:, t] += time[:, t + 1:].sum(axis=1)
        return w  # (groups, j = 0..t); j = 0 carries no mass; longer plays end the period

    def cells(self, tables: Tables, t: int, states: np.ndarray | None = None) -> np.ndarray:
        """Scrimmage payoffs (n, 4 offense, defense calls, 16) at snap clock ``t``."""
        n = self.np if states is None else len(states)
        out = np.empty((n, 4, len(self.calls), AB))
        for o, (matrix, col_group, col_row) in enumerate(self._matrices):
            if states is not None:
                sel = (np.arange(len(self.calls))[:, None] * self.np + states[None, :]).ravel()
                matrix = matrix[sel]
                cols = np.unique(matrix.indices)
                matrix = matrix[:, cols]
                col_group, col_row = col_group[cols], col_row[cols]
            w = self._time_weights(o, t)
            last = min(t, w.shape[1] - 1)
            if states is None:
                # Smooth every frontier row by each time group's live-time law, then gather.
                window = self._window(tables, t, last)  # rows at t - last .. t - 1
                weights = np.ascontiguousarray(w[:, last:0:-1], dtype=np.float32)
                smoothed = (weights @ window.reshape(last, -1)).reshape(-1, self.R, AB)
                z = smoothed[col_group, col_row]
            else:
                z = np.zeros((col_row.size, AB), dtype=np.float32)
                for j in range(1, last + 1):
                    wj = w[col_group, j]
                    if wj.any():
                        z += wj[:, None] * self._frontier(tables, t, t - j, col_row)
            out[:, o] = (matrix @ z).reshape(len(self.calls), n, AB).transpose(1, 0, 2)
        return out

    def _window(self, tables: Tables, t: int, last: int) -> np.ndarray:
        """Frontier rows at clock t - last .. t - 1: (last, R, 16)."""
        window = tables.rows[t - last:t]
        if self.q in (2, 4) and t > WARNING_SECONDS:
            crossed = [i for i in range(last) if t - last + i <= WARNING_SECONDS]
            if crossed:
                window = window.copy()
                for i in crossed:  # a play that ran through the two-minute warning stops the clock
                    window[i, self.RUN:self.STOP] = window[i, self.STOP:self.TD]
        return window

    def specials(self, tables: Tables, t: int, states: np.ndarray | None = None) -> np.ndarray:
        """(n, 4 specials, 16) values of kneel, spike, field goal and punt."""
        s = np.arange(self.np) if states is None else states
        kneel = self._frontier(tables, t, t - 1, self._kneel_row[s])
        spike_row = self._spike_row[s]
        spike = np.where((spike_row >= 0)[:, None], self._frontier(tables, t, t - 1, np.maximum(spike_row, 0)),
                         -np.inf)
        y = self.y[s]
        fg = self.fg[t, y - 1]
        punt = np.where((self.dn[s] == 4)[:, None] & (y >= PUNT_MIN_YARDLINE)[:, None], self.punt[t, y - 1], -np.inf)
        return np.stack([kneel, spike, fg, punt], axis=1)

    # ------------------------------------------------------------ solving

    def _dead(self, snap: np.ndarray, t: int, states: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
        """Clock-decision option values at a running-clock dead ball at ``t``: tempo (3, n, 4, 4), timeouts."""
        s = slice(None) if states is None else states
        end = self.cont.end(self.margin)
        zone = clock_zone(self.q, t)

        def at(after: int) -> np.ndarray:
            if self.q in (2, 4) and t > WARNING_SECONDS >= after:
                return snap[int(WARNING_SECONDS)][s]
            if after <= 0:
                return np.full_like(snap[0][s], end)
            return snap[after][s]

        tempo = []
        for name in TEMPOS:
            pmf = self.laws.runoff[(name, zone)]
            tempo.append(sum(p * at(t - r) for r, p in enumerate(pmf) if p > 0))
        boundary = WARNING_SECONDS if self.q in (2, 4) and t > WARNING_SECONDS else 0.0
        available = int(t - boundary)
        timeouts = []
        for caller in ("offense", "defense"):
            pmf = self.laws.delay_pmf(caller, zone, available)
            v = sum(p * at(t - d) for d, p in enumerate(pmf) if p > 0)
            shifted = np.full_like(v, -np.inf if caller == "offense" else np.inf)
            if caller == "offense":
                shifted[..., 1:, :] = v[..., :-1, :]
            else:
                shifted[..., :, 1:] = v[..., :, :-1]
            timeouts.append(shifted)
        return np.stack(tempo), timeouts[0], timeouts[1]

    def _dead_value(self, snap: np.ndarray, t: int, states: np.ndarray | None = None) -> np.ndarray:
        if t == 0:
            return snap[0] if states is None else snap[0][states]
        tempo, o_to, d_to = self._dead(snap, t, states)
        return np.maximum(o_to, np.minimum(d_to, tempo.max(axis=0)))

    def _game_values(self, cells: np.ndarray, specials: np.ndarray, hint: np.ndarray | None = None):
        n = cells.shape[0]
        games = cells.transpose(0, 3, 1, 2).reshape(n * AB, 4, len(self.calls))
        value, row, col, chosen = solve_games(games, tolerance=GAME_TOLERANCE, hint=hint)
        if hint is not None:
            hint[:] = chosen
        special = specials.transpose(0, 2, 1).reshape(n * AB, 4)
        best = special.max(axis=1)
        return np.maximum(value, best).reshape(n, NT, NT), value, row, col, special

    def solve(self) -> Tables:
        """Backward induction from the end of the half to ``horizon`` seconds."""
        T = self.horizon
        end = self.cont.end(self.margin)
        snap = np.full((T + 1, self.np, NT, NT), end, dtype=np.float32)
        dead = snap.copy()
        rows = np.empty((T + 1, self.R, AB), dtype=np.float32)
        tables = Tables(snap, dead, rows, solved=True)
        rows[0] = self._rows(0, snap[0], dead[0])
        hint = np.full(self.np * AB, -1)
        for t in range(1, T + 1):
            snap[t] = self._game_values(self.cells(tables, t), self.specials(tables, t), hint)[0]
            dead[t] = self._dead_value(snap, t)
            rows[t] = self._rows(t, snap[t], dead[t])
        tables.rows = None
        return tables

    def lindsey(self) -> Tables:
        """One-snap lookahead tables: the next snap is scored by the leaf."""
        T = self.horizon
        c = self.cont
        snap = np.empty((T + 1, self.np, NT, NT), dtype=np.float32)
        snap[0] = c.end(self.margin)
        a, b = np.arange(NT)[None, :, None], np.arange(NT)[None, None, :]
        y, dn, k = (x[:, None, None] for x in (self.y, self.dn, self.togo))
        for s in range(1, T + 1):
            snap[s] = self.leaf(self.margin, self.q, s, y, dn, k, a, b, c.receives)
        return self.from_snap(snap, solved=False)

    def from_snap(self, snap: np.ndarray, solved: bool) -> Tables:
        """Tables from snap values alone (e.g. loaded from disk); dead balls are evaluated when queried."""
        return Tables(np.asarray(snap, dtype=np.float32), None, None, solved=solved)

    # ------------------------------------------------------------ decisions

    def snap_decision(self, tables: Tables, t: float, y: float, down: int, to_go: float, own_timeouts: int,
                      opp_timeouts: int) -> SnapDecision:
        t = int(min(max(round(t), 1), self.horizon))
        s = np.atleast_1d(self.index(y, down, to_go))
        ab = own_timeouts * NT + opp_timeouts
        payoff = self.cells(tables, t, s)[0, :, :, ab]
        special = self.specials(tables, t, s)[0, :, ab]
        value, row, col, _ = solve_games(payoff[None], tolerance=GAME_TOLERANCE)
        value, row, col = float(value[0]), row[0], col[0]
        offense = np.zeros(len(ACTIONS))
        best = int(np.argmax(special))
        if special[best] > value + 1e-12:
            offense[4 + best] = 1.0
            value = float(special[best])
        else:
            offense[:4] = row
        return SnapDecision(payoff, special, value, offense, col)

    def clock_options(self, tables: Tables, t: float, y: float, down: int, to_go: float, own_timeouts: int,
                      opp_timeouts: int) -> ClockOptions:
        t = int(min(max(round(t), 1), self.horizon))
        s = np.atleast_1d(self.index(y, down, to_go))
        tempo, o_to, d_to = self._dead(tables.snap, t, s)
        a, b = own_timeouts, opp_timeouts
        return ClockOptions(tempo[:, 0, a, b].astype(float), float(o_to[0, a, b]), float(d_to[0, a, b]))
