from scripts.evaluate_standalone_logitboost import plan


def test_standalone_supplement_covers_every_requested_sampler_reducer_and_track():
    cells = plan()
    assert len(cells) == 64
    assert {c.track for c in cells} == {'diabetes', 'heart'}
    assert len({c.identity for c in cells}) == 64
    assert all(c.model == 'LogitBoost_true' and c.timeout == 600 for c in cells)
