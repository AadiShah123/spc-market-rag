from __future__ import annotations

import hashlib
import re
import time
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Dict, List, Set, Tuple
from urllib.parse import quote_plus, urlparse

import httpx
from bs4 import BeautifulSoup

from app.rag.schemas import DateWindow, EvidenceDocument

GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search?q={query}&hl={hl}&gl={gl}&ceid={ceid}"
BSE_ANN_API_URL = (
    "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
    "?pageno=1&strCat=-1&strPrevDate={start}&strScrip={scrip}&strSearch=P&strToDate={end}&strType=C"
)

RSS_CACHE_DIR = Path(".cache/rss")
RSS_CACHE_TTL_SECONDS = 24 * 3600

# Low-signal social & forum domains excluded before BM25+ ranking
BLOCKED_SOCIAL_DOMAINS: Set[str] = {
    "facebook.com",
    "fb.com",
    "reddit.com",
    "instagram.com",
    "youtube.com",
    "youtu.be",
    "tiktok.com",
    "x.com",
    "twitter.com",
    "stocktwits.com",
    "threads.net",
}
BLOCKED_SOCIAL_PUBLISHERS: Set[str] = {
    "facebook",
    "reddit",
    "instagram",
    "youtube",
    "tiktok",
    "twitter",
    "x",
    "stocktwits",
    "threads",
}

# Starter BSE scrip codes for major NSE/BSE blue chips (modular plug-in; soft-falls back to RSS if absent)
BSE_SCRIP_MAP: Dict[str, str] = {
    "RELIANCE": "500325",
    "TCS": "532540",
    "INFY": "500209",
    "HDFCBANK": "500180",
    "ICICIBANK": "532174",
    "SBIN": "500112",
    "BHARTIARTL": "532454",
    "ITC": "500875",
    "LT": "500510",
    "TATAMOTORS": "500570",
    "HINDUNILVR": "500696",
    "WIPRO": "507685",
    "BAJFINANCE": "500034",
}

CATALYST_TERMS_US = "earnings OR results OR guidance OR revenue OR SEC OR deal OR acquisition OR lawsuit OR stock"
CATALYST_TERMS_IN = "earnings OR results OR profit OR revenue OR SEBI OR NSE OR BSE OR order OR deal OR shares"

STOPWORDS: Set[str] = {
    "the", "a", "an", "of", "to", "in", "on", "for", "with", "at", "by", "from",
    "and", "or", "is", "are", "was", "were", "as", "it", "its", "this", "that",
}


def _tokenize_headline(text: str) -> Set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}


def jaccard_similarity(text_a: str, text_b: str) -> float:
    set_a = _tokenize_headline(text_a)
    set_b = _tokenize_headline(text_b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _is_blocked_social_source(publisher: str, source_url: str = "") -> bool:
    pub_norm = re.sub(r"[^a-z0-9]+", " ", publisher.lower()).strip()
    if pub_norm in BLOCKED_SOCIAL_PUBLISHERS:
        return True
    if source_url:
        host = (urlparse(source_url).hostname or "").lower().removeprefix("www.")
        if any(host == d or host.endswith(f".{d}") for d in BLOCKED_SOCIAL_DOMAINS):
            return True
    return False


def deduplicate_documents(
    docs: List[EvidenceDocument],
    jaccard_threshold: float = 0.75,
) -> List[EvidenceDocument]:
    """Drop near-duplicate syndicated news headlines while keeping official filings intact."""
    kept: List[EvidenceDocument] = []
    for doc in docs:
        if doc.is_official_filing:
            kept.append(doc)
            continue
        is_dup = any(
            (not prev.is_official_filing) and jaccard_similarity(doc.title, prev.title) >= jaccard_threshold
            for prev in kept
        )
        if not is_dup:
            kept.append(doc)
    return kept


def _clean_rss_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    text = BeautifulSoup(raw_html, "html.parser").get_text(separator=" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def _fetch_rss_xml_cached(client: httpx.Client, url: str) -> Tuple[str, bool]:
    """Read Google News RSS XML from .cache/rss/ (24h TTL) before hitting the network."""
    cache_key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    cache_file = RSS_CACHE_DIR / f"{cache_key}.xml"

    if cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime
        if age < RSS_CACHE_TTL_SECONDS:
            try:
                cached_xml = cache_file.read_text(encoding="utf-8")
                if "<rss" in cached_xml[:500].lower():
                    return cached_xml, True
            except Exception:
                pass

    resp = client.get(url)
    resp.raise_for_status()
    xml_text = resp.text

    # Only persist valid RSS XML (never cache Google HTML rate-limit / CAPTCHA pages)
    if "<rss" in xml_text[:500].lower():
        try:
            RSS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(xml_text, encoding="utf-8")
        except Exception:
            pass

    return xml_text, False


def parse_google_news_rss(
    xml_text: str,
    window: DateWindow,
    max_items: int = 25,
) -> List[EvidenceDocument]:
    """Parse Google News RSS XML, drop social domains, and enforce [window_start, window_end]."""
    docs: List[EvidenceDocument] = []
    root = ET.fromstring(xml_text)

    for item in root.findall("./channel/item"):
        title_raw = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_str = (item.findtext("pubDate") or "").strip()
        desc_raw = item.findtext("description") or ""
        source_el = item.find("source")
        publisher = (source_el.text or "Google News").strip() if source_el is not None else "Google News"
        source_url = str(source_el.attrib.get("url", "")) if source_el is not None else ""

        if not title_raw or not link or not pub_str:
            continue

        if _is_blocked_social_source(publisher, source_url):
            continue

        try:
            pub_dt = parsedate_to_datetime(pub_str).date()
        except Exception:
            continue

        # Hard temporal gate: reject anything outside [window_start, window_end]
        if not window.contains(pub_dt):
            continue

        # Strip trailing " - Publisher" suffix that Google News appends to titles
        title_clean = re.sub(r"\s+-\s+[^-]+$", "", title_raw).strip() or title_raw
        desc_clean = _clean_rss_html(desc_raw)
        combined_text = (
            title_clean
            if (not desc_clean or desc_clean.lower() == title_clean.lower())
            else f"{title_clean}. {desc_clean}"
        )

        doc_id = f"rss_{hashlib.sha256(link.encode('utf-8')).hexdigest()[:10]}"
        docs.append(
            EvidenceDocument(
                doc_id=doc_id,
                source_type="GOOGLE_NEWS_RSS",
                title=title_clean,
                url=link,
                published_date=pub_dt,
                publisher=publisher,
                raw_text=combined_text,
                is_official_filing=False,
            )
        )
        if len(docs) >= max_items:
            break

    return deduplicate_documents(docs, jaccard_threshold=0.75)


def fetch_google_news_rss(
    ticker: str,
    company_name: str,
    exchange: str,
    window: DateWindow,
    timeout_sec: float = 8.0,
) -> Tuple[List[EvidenceDocument], str, bool, str]:
    """
    Fetch localized US or India Google News RSS strictly inside window (with 24h local disk cache).
    Includes a small-cap safe fallback query if the strict catalyst query returns 0 hits.
    Returns (docs, query_used, fallback_triggered, status_string).
    """
    base_ticker = ticker.strip().upper().split(".")[0]
    is_india = exchange in {"NSE", "BSE"}
    hl, gl, ceid = ("en-IN", "IN", "IN:en") if is_india else ("en-US", "US", "US:en")
    catalyst_terms = CATALYST_TERMS_IN if is_india else CATALYST_TERMS_US

    # Google 'before:' operator is exclusive, so add +1 day in query, then enforce exact date in Python
    after_str = window.window_start.isoformat()
    before_str = (window.window_end + timedelta(days=1)).isoformat()

    entity_expr = f'"{company_name}" OR {base_ticker}' if company_name.upper() != base_ticker else f'"{base_ticker}"'
    strict_query = f"({entity_expr}) ({catalyst_terms}) after:{after_str} before:{before_str}"
    fallback_query = f'"{company_name}" after:{after_str} before:{before_str}'

    headers = {"User-Agent": "Mozilla/5.0 (compatible; SPCMarketRAG/1.0)"}

    try:
        with httpx.Client(headers=headers, timeout=timeout_sec, follow_redirects=True) as client:
            url_strict = GOOGLE_NEWS_RSS_URL.format(
                query=quote_plus(strict_query), hl=hl, gl=gl, ceid=ceid
            )
            xml_strict, hit_strict = _fetch_rss_xml_cached(client, url_strict)
            docs = parse_google_news_rss(xml_strict, window=window)

            if docs:
                tag = "|cache" if hit_strict else ""
                return docs, strict_query, False, f"ok:{len(docs)}_docs(gl={gl}{tag})"

            # Small-cap resilience: same date window, broader entity-only query
            url_fb = GOOGLE_NEWS_RSS_URL.format(
                query=quote_plus(fallback_query), hl=hl, gl=gl, ceid=ceid
            )
            xml_fb, hit_fb = _fetch_rss_xml_cached(client, url_fb)
            fb_docs = parse_google_news_rss(xml_fb, window=window)
            tag = "|cache" if hit_fb else ""
            return fb_docs, fallback_query, True, f"ok_fallback:{len(fb_docs)}_docs(gl={gl}{tag})"
    except Exception as exc:
        return [], strict_query, False, f"degraded:{type(exc).__name__}"


def fetch_bse_announcements(
    ticker: str,
    window: DateWindow,
    timeout_sec: float = 4.0,
) -> Tuple[List[EvidenceDocument], str]:
    """
    Modular India BSE Corporate Announcements plug-in.
    Tight timeout + automatic soft fallback so RSS seamlessly handles any BSE block/miss.
    """
    base_ticker = ticker.strip().upper().split(".")[0]
    scrip = BSE_SCRIP_MAP.get(base_ticker)
    if not scrip:
        return [], f"fallback_to_rss:unmapped_scrip({base_ticker})"

    start_fmt = window.window_start.strftime("%Y%m%d")
    end_fmt = window.window_end.strftime("%Y%m%d")
    url = BSE_ANN_API_URL.format(start=start_fmt, end=end_fmt, scrip=scrip)
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://www.bseindia.com/",
        "Origin": "https://www.bseindia.com",
        "Accept": "application/json, text/plain, */*",
    }

    docs: List[EvidenceDocument] = []
    try:
        with httpx.Client(headers=headers, timeout=timeout_sec, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            payload = resp.json()
            rows = payload.get("Table", []) if isinstance(payload, dict) else []

            for row in rows[:8]:
                headline = str(row.get("NEWSSUB") or row.get("HEADLINE") or "").strip()
                detail = str(row.get("MORE") or "").strip()
                dt_raw = str(row.get("NEWS_DT") or row.get("DT_TM") or "").strip()
                att_name = str(row.get("ATTACHMENTNAME") or "").strip()
                if not headline or not dt_raw:
                    continue

                try:
                    pub_dt = date.fromisoformat(dt_raw[:10])
                except ValueError:
                    continue
                if not window.contains(pub_dt):
                    continue

                att_url = (
                    f"https://www.bseindia.com/xml-data/corpfiling/AttachLive/{att_name}"
                    if att_name
                    else f"https://www.bseindia.com/stock-share-price/x/x/{scrip}/corp-announcements/"
                )
                body = f"{headline}. {detail}".strip(". ")
                docs.append(
                    EvidenceDocument(
                        doc_id=f"bse_{hashlib.sha256((att_url + headline).encode('utf-8')).hexdigest()[:10]}",
                        source_type="BSE_ANNOUNCEMENT",
                        title=headline,
                        url=att_url,
                        published_date=pub_dt,
                        publisher="BSE Corporate Announcements",
                        raw_text=body,
                        is_official_filing=True,
                    )
                )
        return docs, f"ok:{len(docs)}_docs(scrip={scrip})"
    except Exception as exc:
        return [], f"fallback_to_rss:{type(exc).__name__}"