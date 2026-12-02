import numpy as np
import pandas as pd

from football_transition.core.presnap import defense_count, normalize_features, offense_counts


def test_grouped_and_roster_counts_normalize_without_ol_label_drift():
    a = offense_counts("1 RB, 1 TE, 3 WR")
    b = offense_counts("1 C, 1 G, 1 QB, 1 RB, 3 T, 1 TE, 3 WR")
    assert a == b == {"off_rb": 1, "off_te": 1, "off_wr": 3, "off_ol": 5}
    assert offense_counts("1 FB, 1 RB, 2 TE, 1 WR") == offense_counts("2 RB, 2 TE, 1 WR")
    assert offense_counts("6 OL, 1 RB, 2 TE, 1 WR")["off_ol"] == 6
    assert defense_count("4 DL, 2 LB, 5 DB") == defense_count("3 CB, 2 DE, 2 DT, 1 FS, 2 ILB, 1 SS") == 5
    for invalid in ["1 RB, 1 TE, 4 WR", "1 RB, 1 TE, 3 WR, 1 P", "5 OL, 1 C, 1 RB, 1 TE, 3 WR", "2 QB, 1 RB, 1 TE, 2 WR"]:
        assert offense_counts(invalid) is None
    assert defense_count("4 DL, 2 LB, 6 DB") is None
    assert defense_count("4 DL, 2 LB, 4 DB, 1 CB") is None


def test_zero_box_is_missing_and_empty_formation_does_not_guess_qb_location():
    p = pd.DataFrame({"offense_personnel": ["1 RB, 1 TE, 3 WR"]*3,
                      "defense_personnel": ["4 DL, 2 LB, 5 DB"]*3,
                      "offense_formation": ["EMPTY", "SHOTGUN", "PISTOL"],
                      "shotgun": [0, 1, 1], "defenders_in_box": [0, 7, 6], "yardline_100": [50, 10, 60]})
    out = normalize_features(p)
    assert out.formation.tolist() == [0, 1, 2]
    assert np.isnan(out.box_count.iloc[0])
    assert out.box_surplus.iloc[1] == 1
    assert out.box_x_compressed.iloc[1] == 1


