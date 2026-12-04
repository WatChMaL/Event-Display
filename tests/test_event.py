import numpy as np
import pytest

from watchmal_display.event import Event, SubEvent, dense_from_hits


def test_earliest_rule_keeps_the_earliest_hit_and_its_charge():
    q, t = dense_from_hits(np.array([3, 3, 1]), np.array([900.0, 100.0, 50.0]),
                           np.array([50.0, 2.0, 1.0]), 5, "earliest")
    assert t[3] == 100.0 and q[3] == 2.0
    assert t[1] == 50.0 and q[1] == 1.0
    assert np.isinf(t[[0, 2, 4]]).all() and (q[[0, 2, 4]] == 0).all()


def test_sum_rule_sums_charge_and_keeps_earliest_time():
    q, t = dense_from_hits(np.array([3, 3]), np.array([900.0, 100.0]), np.array([50.0, 2.0]), 5, "sum")
    assert (q[3], t[3]) == (52.0, 100.0)


def test_unknown_rule_raises():
    with pytest.raises(ValueError):
        dense_from_hits(np.array([1]), np.array([1.0]), np.array([1.0]), 3, "last")


def test_empty_hits():
    q, t = dense_from_hits(np.array([], int), np.array([]), np.array([]), 4)
    assert (q == 0).all() and np.isinf(t).all()


def test_event_helpers():
    q = np.array([0, 1.0, 0, 2.0])
    ev = Event(0, q, np.where(q > 0, 1.0, np.inf),
               sub_events=[SubEvent(("reco", 0), ["r"], "R0", q, q)])
    assert ev.n_hit == 2 and ev.hit_rows().tolist() == [1, 3]
    assert ev.sub_event(("reco", 0)).group == "reco"
    with pytest.raises(KeyError):
        ev.sub_event(("true", 0))
