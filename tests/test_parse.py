from ere.parse_releases import html_to_text, number_variants, trim_release, value_in_text

RELEASE = """
<html><body>
<p>ACME Chips Reports Second Quarter Fiscal 2026 Results</p>
<p>Revenue of $2.5 billion, up 12% year over year.</p>
<table>
 <tr><td>(in millions, except per share)</td><td></td><td>Q2 FY26</td><td></td><td>Q2 FY25</td></tr>
 <tr><td>Revenue</td><td>$</td><td>2,500.0</td><td>$</td><td>2,232.1</td></tr>
 <tr><td>Net income (loss)</td><td>$</td><td>(300.0</td><td>)</td><td>210.4</td></tr>
 <tr><td>Diluted earnings per share</td><td>$</td><td>(0.42</td><td>)</td><td>0.29</td></tr>
</table>
<table><tr><td>Investor contact</td><td>ir@acme.example</td></tr></table>
</body></html>
"""


def test_html_to_text_merges_split_cells():
    text = html_to_text(RELEASE)
    assert "| Revenue | $2,500.0 | $2,232.1 |" in text
    assert "| Net income (loss) | $(300.0) | 210.4 |" in text
    assert "Second Quarter Fiscal 2026 Results" in text


def test_trim_keeps_financial_tables_only():
    trimmed, kept = trim_release(html_to_text(RELEASE))
    assert kept == 1
    assert "Diluted earnings per share" in trimmed and "Investor contact" not in trimmed


def test_value_in_text_scales_and_signs():
    text = html_to_text(RELEASE)
    assert value_in_text(2_500_000_000, text)              # in millions, one decimal
    assert value_in_text(-300_000_000, text)               # net loss shown in parentheses
    assert value_in_text(-0.42, text, kind="eps")
    assert not value_in_text(2_600_000_000, text)
    assert not value_in_text(0.43, text, kind="eps")
    assert value_in_text(None, text)                       # nothing to check


def test_value_in_text_billion_phrase_and_boundaries():
    assert value_in_text(2_500_000_000, "Revenue of $2.5 billion")
    assert not value_in_text(2_500_000, "order 12,500 units")  # 2,500 inside 12,500 must not match
    assert "2,500.0" in number_variants(2_500_000_000, "amount")


def test_trim_carries_scale_note_to_each_table():
    from ere.parse_releases import trim_release
    filler = "Company commentary. " * 120                         # pushes the note past the headline
    text = "\n".join([
        "Acme reports results", filler,
        "(In thousands, except per share data)",
        "| Total revenue | $6,914 | $14,344 |",
        "| Net loss | $(1,200) | $(900) |",
        "More commentary.",
        "| Segment | Units |",                                      # not a financial table: dropped
        "($ in millions)",
        "| Net sales by region | 12.4 | 10.1 |",
        "| Diluted earnings per share | $0.12 | $0.10 |",
        "Balance sheet data follows.",
        "| (in thousands) | | |",
        "| Total revenue | 6,914 | 14,344 |",
    ])
    trimmed, kept = trim_release(text)
    assert kept == 3
    tables = trimmed.split("\n\n")[1:]
    assert tables[0].startswith("(In thousands, except per share data)\n| Total revenue")
    assert tables[1].startswith("($ in millions)\n| Net sales by region")
    assert tables[2].count("thousands") == 1                    # its own note row; nothing prepended


def test_trim_without_any_note_is_unchanged():
    from ere.parse_releases import trim_release
    text = "Acme reports results\n| Total revenue | 6,914 | 14,344 |"
    assert trim_release(text) == ("Acme reports results\n\n| Total revenue | 6,914 | 14,344 |", 1)


def test_scale_notes_do_not_change_which_tables_fit():
    from ere import parse_releases
    from ere.parse_releases import trim_release
    table = "| Total revenue | " + " | ".join(["1,000"] * 40) + " |"
    text = "Acme\n(in thousands)\n" + "\n".join(f"{table}\nNote {i}." for i in range(6))
    plain = text.replace("(in thousands)", "Commentary 123")       # same length, no scale note
    headline = trim_release(plain, 10**9)[0].split("\n\n")[0]
    budget = len(headline) + 3 * (len(table) + 2) + 1                   # room for exactly 3 tables
    with_note, kept_note = trim_release(text, budget)
    without, kept_plain = trim_release(plain, budget)
    assert kept_note == kept_plain == 3
    assert with_note.count("(in thousands)\n| Total revenue") == 3
    assert [l for l in with_note.splitlines() if l != "(in thousands)"] == \
           [l for l in without.splitlines() if l != "Commentary 123"]
