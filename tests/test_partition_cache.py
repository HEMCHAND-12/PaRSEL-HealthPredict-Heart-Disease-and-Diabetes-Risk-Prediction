import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from scripts import partition_cache
from scripts.paper_protocol_replication import _indices_uncached, _overlap_count


def test_cached_outer_partition_is_exactly_the_same_group_safe_split(tmp_path, monkeypatch):
    monkeypatch.setenv("PARSEL_TRAINING_CACHE", str(tmp_path))
    X = pd.DataFrame({"value": np.repeat(np.arange(40),2)})
    y = np.tile([0,1],40)
    expected = _indices_uncached(y,X,42,"fully_group_safe")
    first = partition_cache.outer(_indices_uncached,y,X,42,"fully_group_safe")
    second = partition_cache.outer(lambda *args: (_ for _ in ()).throw(AssertionError("recomputed")),y,X,42,"fully_group_safe")
    for a,b,c in zip(expected,first,second,strict=True):
        np.testing.assert_array_equal(a,b); np.testing.assert_array_equal(a,c)
    assert _overlap_count(X,*second)==0


def test_cached_inner_folds_match_all_original_training_partitions(tmp_path, monkeypatch):
    monkeypatch.setenv("PARSEL_TRAINING_CACHE", str(tmp_path))
    X = pd.DataFrame({"value": np.repeat(np.arange(40),2)})
    y,groups=np.tile([0,1],40),np.repeat(np.arange(40),2)
    splitter=StratifiedGroupKFold(5,shuffle=True,random_state=42)
    expected=list(splitter.split(X,y,groups))
    actual=partition_cache.inner(splitter,X,y,groups)
    for left,right in zip(expected,actual,strict=True):
        for a,b in zip(left,right,strict=True):np.testing.assert_array_equal(a,b)
