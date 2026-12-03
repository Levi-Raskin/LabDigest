from labdigest.models import Paper, normalize_arxiv_id, normalize_doi
from labdigest.store import Store


def test_id_prefers_doi_then_arxiv_then_pmid():
    assert Paper(source="x", title="t", doi="https://doi.org/10.1234/ABC").id == "doi:10.1234/abc"
    assert Paper(source="x", title="t", arxiv_id="arXiv:2401.00001v3").id == "arxiv:2401.00001"
    assert Paper(source="x", title="t", pmid="PMID 12345").id == "pmid:12345"


def test_untrusted_text_is_cleaned():
    p = Paper(source="x", title="Hello\x00 ‮world\n\n  again", abstract="a​b", doi="10.1234/x")
    assert "\x00" not in p.title and "‮" not in p.title and "\n" not in p.title
    assert "​" not in p.abstract


def test_non_http_urls_are_dropped():
    assert Paper(source="x", title="t", doi="10.1234/x", url="javascript:alert(1)").url == ""
    assert Paper(source="x", title="t", doi="10.1234/x", url="https://example.org/a").url == "https://example.org/a"


def test_normalizers():
    assert normalize_doi("doi:10.1234/Foo") == "10.1234/foo"
    assert normalize_doi("not a doi") is None
    assert normalize_arxiv_id("https://arxiv.org/abs/hep-th/9901001v2") == "hep-th/9901001"


def test_upsert_is_idempotent_and_dedupes(tmp_path):
    s = Store(tmp_path / "t.db")
    p = Paper(source="biorxiv", title="A Great Preprint", authors=["Ada Lovelace"], doi="10.1101/x.1",
              abstract="x" * 80, published_at="2026-12-01")
    pid, new = s.upsert_paper(p)
    assert new
    assert s.upsert_paper(p) == (pid, False)
    assert s.count_papers() == 1


def test_preprint_and_journal_version_count_as_one(tmp_path):
    s = Store(tmp_path / "t.db")
    pre = Paper(source="biorxiv", title="A Great Preprint!", authors=["Ada Lovelace"], doi="10.1101/x.1",
                abstract="x" * 80, journal="bioRxiv")
    jour = Paper(source="pubmed", title="A great preprint", authors=["Ada B. Lovelace"], doi="10.1234/journal.5",
                 pmid="999", abstract="y" * 120, journal="Systematic Biology")
    pid, _ = s.upsert_paper(pre)
    pid2, new = s.upsert_paper(jour)
    assert (pid2, new) == (pid, False)
    assert s.count_papers() == 1
    merged = s.get_paper(pid)
    assert merged.published_doi == "10.1234/journal.5" and merged.pmid == "999"
    assert merged.link.endswith("10.1234/journal.5")  # links to the journal version
    assert len(merged.abstract) == 120


def test_published_doi_link_dedupes(tmp_path):
    s = Store(tmp_path / "t.db")
    pre = Paper(source="biorxiv", title="Totally different title", doi="10.1101/x.2", published_doi="10.5555/jv",
                abstract="x" * 80)
    jv = Paper(source="openalex", title="Another title entirely", doi="10.5555/jv", abstract="x" * 80)
    s.upsert_paper(pre)
    assert s.upsert_paper(jv)[1] is False


def test_migrations_are_versioned(tmp_path):
    s = Store(tmp_path / "t.db")
    assert s.schema_version >= 1
    s.close()
    assert Store(tmp_path / "t.db").schema_version >= 1  # re-opening is safe
