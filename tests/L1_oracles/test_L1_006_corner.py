"""L1: the right-angle corner value converges and confirms the 'about 0.56 of a square' rule."""

from pi_oracles.corner import l_bend_corner_squares_at, right_angle_corner_squares


def test_corner_value_converges_to_0_5587_squares():
    c, evidence = right_angle_corner_squares()
    raw = evidence["raw"]
    assert all(a > b for a, b in zip(raw, raw[1:])), "approaches from above"
    assert evidence["spread_of_last_two"] < 1e-6
    assert abs(c - 0.55873) < 1e-5
    assert round(c, 2) == 0.56


def test_longer_arms_do_not_change_the_corner_value():
    """The arms are long enough that the field is uniform at their ends."""
    assert abs(l_bend_corner_squares_at(40, arm=3) - l_bend_corner_squares_at(40, arm=5)) < 1e-9
