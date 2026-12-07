from ere.release_index import build_index, summarize


def test_keeps_only_item_202_8ks_since_start(submissions_zip):
    df = build_index(submissions_zip, "2023-01-01")
    assert sorted(df["accession_number"]) == [
        "0000000001-23-000001",   # from the overflow file
        "0000000001-26-000003",
        "0000000001-26-000005",   # the 8-K/A, kept and flagged
    ]


def test_amendments_flagged_and_metadata_joined(submissions_zip):
    df = build_index(submissions_zip, "2023-01-01").set_index("accession_number")
    assert bool(df.loc["0000000001-26-000005", "is_amendment"]) is True
    assert bool(df.loc["0000000001-26-000003", "is_amendment"]) is False
    assert df.loc["0000000001-23-000001", "name"] == "ACME CHIPS INC"
    assert df.loc["0000000001-26-000003", "sic"] == "3674"
    assert df.loc["0000000001-26-000005", "items"] == "2.02,9.01"


def test_start_date_cutoff(submissions_zip):
    df = build_index(submissions_zip, "2024-01-01")
    assert "0000000001-23-000001" not in set(df["accession_number"])


def test_summary_mentions_threshold(submissions_zip):
    text = summarize(build_index(submissions_zip, "2023-01-01"), max_rps=8)
    assert "UNDER" in text and "amendments" in text
