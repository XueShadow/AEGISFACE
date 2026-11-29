from app.core.metrics import apcer_bpcer, acer, eer, threshold_for_apcer


def test_perfect_separation():
    live, spoof = [0.95, 0.97, 0.99], [0.01, 0.05, 0.2]
    assert apcer_bpcer(live, spoof, 0.5) == (0.0, 0.0)
    e, _ = eer(live, spoof)
    assert e == 0.0


def test_overlap_and_acer():
    live, spoof = [0.9, 0.8, 0.4, 0.95], [0.1, 0.6, 0.2, 0.3]
    a, b = apcer_bpcer(live, spoof, 0.5)
    assert a == 0.25 and b == 0.25
    assert acer(live, spoof, 0.5) == 0.25


def test_threshold_for_apcer_meets_constraint():
    live, spoof = [0.9, 0.8, 0.7, 0.95], [0.1, 0.75, 0.2, 0.3]
    t, a, b = threshold_for_apcer(live, spoof, max_apcer=0.0)
    assert a == 0.0 and t > 0.75
