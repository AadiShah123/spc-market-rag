from __future__ import annotations

from datetime import date

from app.rag.news_rss import deduplicate_documents, jaccard_similarity, parse_google_news_rss
from app.rag.ranker import rank_evidence_chunks
from app.rag.schemas import DateWindow, EvidenceDocument


def test_monday_aware_date_window() -> None:
    # 2026-11-23 is a Monday -> widens to [t-3, t+1] = [Nov 20, Nov 24]
    w_mon = DateWindow.from_anchor(date(2026, 11, 23))
    assert w_mon.is_monday_widened is True
    assert w_mon.window_start == date(2026, 11, 20)
    assert w_mon.window_end == date(2026, 11, 24)
    assert w_mon.contains(date(2026, 11, 20)) is True
    assert w_mon.contains(date(2026, 11, 19)) is False

    # 2026-08-27 is a Thursday -> standard [t-2, t+1] = [Aug 25, Aug 28]
    w_thu = DateWindow.from_anchor(date(2026, 8, 27))
    assert w_thu.is_monday_widened is False
    assert w_thu.window_start == date(2026, 8, 25)
    assert w_thu.window_end == date(2026, 8, 28)


def test_rss_parser_enforces_strict_date_window() -> None:
    window = DateWindow.from_anchor(date(2026, 8, 27))  # [2026-08-25 .. 2026-08-28]
    sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>NVIDIA beats Q2 revenue estimates on AI chip demand - Reuters</title>
        <link>https://example.com/in-window</link>
        <pubDate>Thu, 27 Aug 2026 14:30:00 GMT</pubDate>
        <description>NVIDIA posted strong quarterly results.</description>
        <source url="https://reuters.com">Reuters</source>
      </item>
      <item>
        <title>Old NVIDIA article from prior week - CNBC</title>
        <link>https://example.com/too-old</link>
        <pubDate>Mon, 17 Aug 2026 10:00:00 GMT</pubDate>
        <description>Out of window.</description>
        <source url="https://cnbc.com">CNBC</source>
      </item>
      <item>
        <title>Future NVIDIA article after window - Bloomberg</title>
        <link>https://example.com/too-new</link>
        <pubDate>Tue, 01 Sep 2026 10:00:00 GMT</pubDate>
        <description>Out of window.</description>
        <source url="https://bloomberg.com">Bloomberg</source>
      </item>
    </channel></rss>"""

    docs = parse_google_news_rss(sample_xml, window=window)
    assert len(docs) == 1
    assert docs[0].url == "https://example.com/in-window"
    assert docs[0].publisher == "Reuters"
    assert docs[0].published_date == date(2026, 8, 27)


def test_jaccard_headline_deduplication() -> None:
    d1 = EvidenceDocument(
        doc_id="rss_1", source_type="GOOGLE_NEWS_RSS",
        title="Reliance Industries reports strong quarterly earnings growth",
        url="https://a.com/1", published_date=date(2026, 11, 2),
        publisher="Reuters", raw_text="Reliance Industries reports strong quarterly earnings growth.",
    )
    d2 = EvidenceDocument(
        doc_id="rss_2", source_type="GOOGLE_NEWS_RSS",
        title="Reliance Industries reports strong quarterly earnings growth today",
        url="https://b.com/2", published_date=date(2026, 11, 2),
        publisher="Syndicated Wire", raw_text="Reliance Industries reports strong quarterly earnings growth today.",
    )
    d3 = EvidenceDocument(
        doc_id="rss_3", source_type="GOOGLE_NEWS_RSS",
        title="Reliance Jio expands nationwide 5G enterprise rollout",
        url="https://c.com/3", published_date=date(2026, 11, 2),
        publisher="Mint", raw_text="Reliance Jio expands nationwide 5G enterprise rollout.",
    )

    assert jaccard_similarity(d1.title, d2.title) >= 0.75
    deduped = deduplicate_documents([d1, d2, d3], jaccard_threshold=0.75)
    assert [d.doc_id for d in deduped] == ["rss_1", "rss_3"]


def test_entity_match_gate_blocks_unrelated_news() -> None:
    window = DateWindow.from_anchor(date(2026, 8, 27))
    unrelated = EvidenceDocument(
        doc_id="rss_bad", source_type="GOOGLE_NEWS_RSS",
        title="Oil prices steady ahead of OPEC meeting",
        url="https://example.com/oil", published_date=date(2026, 8, 27),
        publisher="Reuters", raw_text="Crude oil futures traded flat on Thursday.",
    )
    chunks, entity_ok = rank_evidence_chunks(
        documents=[unrelated], ticker="NVDA", company_name="NVIDIA", direction="NEGATIVE", window=window
    )
    assert entity_ok is False
    assert chunks == []


def test_official_sec_exhibit_outranks_generic_rss() -> None:
    window = DateWindow.from_anchor(date(2026, 8, 27))
    shared_text = "NVIDIA reported quarterly revenue growth and raised earnings guidance."

    rss_doc = EvidenceDocument(
        doc_id="rss_nvda", source_type="GOOGLE_NEWS_RSS",
        title="NVIDIA quarterly revenue and earnings guidance",
        url="https://blog.example.com/nvda", published_date=date(2026, 8, 27),
        publisher="Generic Blog", raw_text=shared_text, is_official_filing=False,
    )
    sec_doc = EvidenceDocument(
        doc_id="sec_nvda", source_type="SEC_EX99_1",
        title="NVIDIA quarterly revenue and earnings guidance",
        url="https://www.sec.gov/Archives/edgar/data/1045810/0001/ex99-1.htm",
        published_date=date(2026, 8, 27), publisher="SEC EDGAR",
        raw_text=shared_text, is_official_filing=True,
    )

    chunks, entity_ok = rank_evidence_chunks(
        documents=[rss_doc, sec_doc], ticker="NVDA", company_name="NVIDIA", direction="POSITIVE", window=window
    )
    assert entity_ok is True
    assert len(chunks) == 2
    assert chunks[0].source_type == "SEC_EX99_1"
    assert chunks[0].final_score > chunks[1].final_score