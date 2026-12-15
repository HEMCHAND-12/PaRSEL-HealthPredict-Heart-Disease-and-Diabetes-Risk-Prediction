import numpy as np
import pandas as pd
import pytest

from scripts.clean_training_heart import make_heart_pipeline


@pytest.mark.filterwarnings("ignore:Class PassiveAggressiveClassifier is deprecated:FutureWarning")
def test_cleaning_option_filters_training_only_and_keeps_raw_prediction_rows():
    rng=np.random.RandomState(2); n=45
    X=pd.DataFrame({"age":rng.uniform(35,70,n),"gender":rng.randint(1,3,n),"height":rng.uniform(150,185,n),
       "weight":rng.uniform(55,90,n),"ap_hi":rng.uniform(110,170,n),"ap_lo":rng.uniform(65,90,n),
       "cholesterol":rng.randint(1,4,n),"gluc":rng.randint(1,4,n),"smoke":rng.randint(0,2,n),"alco":rng.randint(0,2,n),"active":rng.randint(0,2,n)})
    X.loc[0,"height"]=90
    y=np.array([0]*30+[1]*15)
    config={"seed":42,"stack_oof_folds":2,"sampler":"ROS","sampling_policy":"exact_balance","reducer":"LDA","threshold":.5}
    candidate={"meta":"LogitBoost_true","meta_parameters":{"n_estimators":3},
        "base_overrides":{"PAC":{"max_iter":20,"tol":None},"Ridge":{"solver":"lsqr"},"SGD":{"max_iter":20,"tol":None},"XGBoost":{"n_estimators":3,"max_depth":2}}}
    raw=make_heart_pipeline(candidate,config).fit(X,y)
    cleaned=make_heart_pipeline(candidate,config,"cleaning_rules_v1").fit(X,y)
    assert cleaned.training_rows_before_==45 and cleaned.training_rows_after_==44
    assert raw.sampling_audit_[-1]['class_counts_before']==[30,15]
    assert cleaned.sampling_audit_[-1]['class_counts_before']==[29,15]
    assert cleaned.predict_proba(X.iloc[[0]]).shape==(1,2)  # no test-row filtering


def test_unknown_cleaning_option_is_rejected():
    with pytest.raises(ValueError,match="Unknown cleaning"):
        make_heart_pipeline({}, {}, "invented")
