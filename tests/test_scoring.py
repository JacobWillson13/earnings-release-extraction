import json

import pandas as pd

from ere import baseline, scoring

GOLD = json.dumps({"period_end": "2026-03-28", "fiscal_period": "Q2", "currency": "USD",
                   "revenue": 2512345678, "net_income": -12412000, "diluted_eps": -0.42})


def test_parse_output_handles_fences_and_noise():
    assert scoring.parse_output('```json\n{"a": 1}\n```') == {"a": 1}
    assert scoring.parse_output('thinking... {"a": {"b": 2}} trailing') == {"a": {"b": 2}}
    assert scoring.parse_output("no json here") is None
    assert scoring.parse_output('{"a": 1') is None


def test_amount_rules():
    assert scoring.amount_correct(2_512_000_000, 2_512_345_678)          # printed in millions
    assert scoring.amount_correct(2_500_000_000, 2_512_345_678)          # within 0.5%
    assert not scoring.amount_correct(2_400_000_000, 2_512_345_678)
    assert scoring.amount_correct(-12_000_000, -12_412_000)              # "(12)" in millions
    assert scoring.amount_correct(-12_400_000, -12_412_000)              # "(12.4)" in millions
    assert not scoring.amount_correct(12_412_000, -12_412_000)           # sign matters
    assert not scoring.amount_correct(-13_000_000, -12_412_000)
    assert scoring.amount_correct("1,234", 1234) and not scoring.amount_correct(None, 5)


def test_score_one_record_and_invalid():
    good = json.dumps({"period_end": "2026-03-28", "fiscal_period": "Q2", "currency": "USD",
                       "revenue": 2512000000, "net_income": -12412000, "diluted_eps": -0.42})
    r = scoring.score_one(good, GOLD)
    assert r["record"] and r["valid_json"] and r["diluted_eps"]
    bad_eps = json.loads(good) | {"diluted_eps": -0.44}
    assert not scoring.score_one(json.dumps(bad_eps), GOLD)["record"]
    missing_key = {k: v for k, v in json.loads(good).items() if k != "currency"}
    r = scoring.score_one(json.dumps(missing_key), GOLD)
    assert not r["valid_json"] and not r["revenue"] and not r["record"]
    q4 = json.loads(GOLD) | {"diluted_eps": None}
    r = scoring.score_one(json.dumps(json.loads(good) | {"diluted_eps": 9.99}), json.dumps(q4))
    assert r["record"] and r["diluted_eps"] is None                      # EPS not scored for derived Q4


def test_summarize_and_compare():
    # Same context columns as the real test split; fiscal_period there is the label ("Q2").
    test = pd.DataFrame({"accession_number": ["a", "b"], "target": [GOLD, GOLD], "prompt": ["x", "y"],
                         "fiscal_period": ["Q2", "Q2"], "cik": ["1", "2"]})
    good = json.dumps({"period_end": "2026-03-28", "fiscal_period": "Q2", "currency": "USD",
                       "revenue": 2512000000, "net_income": -12412000, "diluted_eps": -0.42})
    a = scoring.score_frame(pd.DataFrame({"accession_number": ["a"], "output": [good]}), test)
    b = scoring.score_frame(pd.DataFrame({"accession_number": ["a", "b"], "output": [good, good]}), test)
    assert list(a.columns).count("fiscal_period") == 1 and (a["label_fiscal_period"] == "Q2").all()
    assert scoring.summarize(a)["record"]["mean"] == 0.5               # missing prediction = wrong
    assert scoring.summarize(b)["record"]["mean"] == 1.0
    c = scoring.compare(a, b)
    assert c["diff"] == 0.5 and c["b_only_correct"] == 1
    assert "| a |" in scoring.report_markdown({"a": scoring.summarize(a)}, {})


RELEASE = """Acme Corp Reports Second Quarter Fiscal 2026 Results
SAN JOSE -- Acme today reported results for the quarter ended March 28, 2026.

| (In millions, except per share amounts) | Three Months Ended | |
| | March 28, 2026 | March 29, 2025 |
| Total net revenue | $2,512 | $2,301 |
| Cost of revenue | 1,200 | 1,100 |
| Net loss margin | (0.5)% | 1.0% |
| Net (loss) income | $(12.4) | $30 |
| Net (loss) income per share: | | |
| Basic | $(0.42) | $0.11 |
| Diluted | $(0.42) | $0.10 |
| Weighted-average shares: | | |
| Diluted | 295.1 | 290.0 |
"""


def test_regex_baseline_on_a_release():
    prompt = "Extract...\n\n<release>\n" + RELEASE + "\n</release>"
    got = baseline.extract(prompt)
    assert got == {"period_end": "2026-03-28", "fiscal_period": "Q2", "currency": "USD",
                   "revenue": 2_512_000_000, "net_income": -12_400_000, "diluted_eps": -0.42}
    assert scoring.score_one(baseline.predict(prompt), GOLD)["record"]


def test_eval_cli_regex_end_to_end(tmp_path, monkeypatch):
    from ere import evaluate
    root, state = tmp_path / "data", tmp_path / "state"
    (root / "splits/test").mkdir(parents=True)
    prompt = "Extract...\n\n<release>\n" + RELEASE + "\n</release>"
    pd.DataFrame({"accession_number": ["0001-26-1", "0001-26-2"], "prompt": [prompt, "nothing"],
                  "target": [GOLD, GOLD]}).to_parquet(root / "splits/test/part-0.parquet")
    monkeypatch.setenv("DATA_ROOT", str(root))
    monkeypatch.setenv("STATE_DIR", str(state))
    evaluate.main(["predict", "--system", "regex", "--name", "regex"])
    evaluate.main(["predict", "--system", "regex", "--name", "regex"])          # resume: nothing to redo
    assert len((root / "eval/regex/predictions.jsonl").read_text().splitlines()) == 2
    evaluate.main(["score", "regex"])
    report = json.loads((root / "eval/report.json").read_text())
    assert report["systems"]["regex"]["record"]["mean"] == 0.5


def test_training_sets_are_nested():
    from ere import train
    df = pd.DataFrame({"accession_number": [str(i) for i in range(20_000)], "prompt": "p", "target": "t"})
    small, val = train.select(df, 1000)
    big, val2 = train.select(df, 16000)
    assert small["accession_number"].isin(big["accession_number"]).all()
    assert val.equals(val2) and not val["accession_number"].isin(big["accession_number"]).any()
