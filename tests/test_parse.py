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
