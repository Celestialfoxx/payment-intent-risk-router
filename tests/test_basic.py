from src.baseline import KeywordRiskBaseline
from src.data_generator import generate_dataset
from src.model import StatusAwareRiskModel
from src.preprocessing import split_dataset


def test_data_generation_schema():
    df = generate_dataset(n=50, seed=1)
    expected = {"text", "true_intent", "current_status", "amount", "bank_recently_changed", "risk_label"}
    assert expected.issubset(df.columns)
    assert len(df) == 50
    assert set(df["risk_label"]).issubset({"allow", "review", "block"})


def test_baseline_predicts_all_rows():
    df = generate_dataset(n=60, seed=2)
    model = KeywordRiskBaseline().fit(df)
    preds = model.predict(df)
    assert len(preds) == len(df)
    assert set(preds).issubset({"allow", "review", "block"})


def test_status_aware_model_runs():
    df = generate_dataset(n=120, seed=3)
    train_df, test_df = split_dataset(df, seed=3)
    model = StatusAwareRiskModel().fit(train_df)
    preds = model.predict(test_df)
    assert len(preds) == len(test_df)
    assert set(preds).issubset({"allow", "review", "block"})
