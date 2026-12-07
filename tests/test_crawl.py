import json
import os

from ere.crawl_exhibits import Doc, Manifest, choose_exhibit, index_url, parse_filing_index, run
from ere.sec_client import NotFound


def test_index_url():
    assert index_url("0000320193", "0000320193-26-000010") == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019326000010/0000320193-26-000010-index.htm")


def test_parse_and_choose_prefers_ex991_text(index_html):
    docs = parse_filing_index(index_html)
    types = [d.doc_type for d in docs]
    assert types == ["8-K", "EX-99.2", "EX-99.1", "EX-101.SCH"]
    assert docs[0].href.endswith("/abc-20260428.htm") and "ix?doc" not in docs[0].href
    doc, status = choose_exhibit(docs)
    assert status == "ok" and doc.doc_type == "EX-99.1" and doc.filename == "ex991.htm"


def _doc(t, name):
    return Doc("1", "", name, "https://www.sec.gov/" + name, t, "1")


def test_choose_pdf_only_and_missing():
    assert choose_exhibit([_doc("EX-99.1", "r.pdf")]) == (None, "pdf_only")
    assert choose_exhibit([_doc("8-K", "a.htm"), _doc("EX-10.1", "c.htm")]) == (None, "no_ex99")
    doc, status = choose_exhibit([_doc("EX-99.2", "b.htm"), _doc("EX-99", "a.htm")])
    assert doc.doc_type == "EX-99"
    doc, status = choose_exhibit([_doc("EX-99.01", "r.pdf"), _doc("EX-99.2", "b.htm")])
    assert status == "ok" and doc.filename == "b.htm"   # falls back past a PDF-only 99.1


class FakeClient:
    def __init__(self, pages):
        self.pages = pages
        self.request_count = 0

    def get(self, url):
        self.request_count += 1
        if url not in self.pages:
            raise NotFound(url)
        return self.pages[url]


def test_run_writes_exhibits_and_resumes(tmp_path, index_html):
    root = str(tmp_path / "data")
    rows = [
        {"accession_number": "0001234567-26-000010", "cik": "1234567", "is_amendment": False},
        {"accession_number": "0001234567-26-000011", "cik": "1234567", "is_amendment": True},
        {"accession_number": "0001234567-26-000012", "cik": "1234567", "is_amendment": False},
    ]
    pages = {
        index_url("1234567", "0001234567-26-000010"): index_html.encode(),
        "https://www.sec.gov/Archives/edgar/data/1234567/000123456726000010/ex991.htm": b"<p>Revenue $2.5 billion</p>",
    }
    manifest = Manifest(str(tmp_path / "state" / "manifest.jsonl"), None)
    counts = run(rows, FakeClient(pages), root, manifest, workers=2, log_every_s=0)
    assert counts == {"ok": 1, "skipped_amendment": 1, "not_found": 1}

    exhibit = tmp_path / "data/raw/filings/8k/0001234567/000123456726000010/ex991.htm"
    assert exhibit.read_bytes() == b"<p>Revenue $2.5 billion</p>"
    recs = [json.loads(l) for l in open(manifest.local_path)]
    ok = next(r for r in recs if r["status"] == "ok")
    assert ok["exhibit_type"] == "EX-99.1" and ok["ex99_types"] == ["EX-99.1", "EX-99.2"]

    # Second run: everything is final, so nothing is fetched again.
    client = FakeClient(pages)
    assert run(rows, client, root, manifest, workers=2) == {}
    assert client.request_count == 0


def test_errors_are_retried_on_next_run(tmp_path):
    class Boom(FakeClient):
        def get(self, url):
            raise RuntimeError("network down")

    rows = [{"accession_number": "0001234567-26-000010", "cik": "1234567", "is_amendment": False}]
    manifest = Manifest(str(tmp_path / "m.jsonl"), None)
    assert run(rows, Boom({}), str(tmp_path), manifest, workers=1) == {"error": 1}
    assert manifest.done() == set()


def test_manifest_tolerates_torn_line(tmp_path):
    path = tmp_path / "m.jsonl"
    path.write_text('{"accession_number": "a", "status": "ok"}\n{"accession_number": "b", "sta')
    assert Manifest(str(path), None).done() == {"a"}
