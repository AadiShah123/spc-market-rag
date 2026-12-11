from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx
from bs4 import BeautifulSoup

from app.config import settings
from app.rag.schemas import DateWindow, EvidenceDocument

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_SUBMISSIONS_FILE_URL = "https://data.sec.gov/submissions/{filename}"
SEC_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}"

CACHE_PATH = Path(".cache/sec_company_tickers.json")
CACHE_TTL_SECONDS = 7 * 24 * 3600
MAX_DOC_CHARS = 24_000
MIN_REQUEST_INTERVAL_SEC = 0.15  # Strictly < 8 req/sec per SEC fair-access policy

_LAST_REQ_TS: float = 0.0
_CIK_MAP_MEMORY: Optional[Dict[str, str]] = None


def _rate_limited_get(client: httpx.Client, url: str) -> httpx.Response:
    global _LAST_REQ_TS
    elapsed = time.monotonic() - _LAST_REQ_TS
    if elapsed < MIN_REQUEST_INTERVAL_SEC:
        time.sleep(MIN_REQUEST_INTERVAL_SEC - elapsed)
    resp = client.get(url)
    _LAST_REQ_TS = time.monotonic()
    resp.raise_for_status()
    return resp


def _sec_headers() -> Dict[str, str]:
    return {
        "User-Agent": settings.sec_user_agent,
        "Accept-Encoding": "gzip, deflate",
    }


def _load_ticker_cik_map(client: httpx.Client) -> Dict[str, str]:
    global _CIK_MAP_MEMORY
    if _CIK_MAP_MEMORY is not None:
        return _CIK_MAP_MEMORY

    raw_data: Optional[dict] = None
    if CACHE_PATH.exists():
        age = time.time() - CACHE_PATH.stat().st_mtime
        if age < CACHE_TTL_SECONDS:
            try:
                raw_data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            except Exception:
                raw_data = None

    if raw_data is None:
        resp = _rate_limited_get(client, SEC_TICKERS_URL)
        raw_data = resp.json()
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(raw_data), encoding="utf-8")

    mapping: Dict[str, str] = {}
    for entry in raw_data.values():
        sym = str(entry.get("ticker", "")).strip().upper()
        cik_num = entry.get("cik_str")
        if sym and cik_num is not None:
            mapping[sym] = f"{int(cik_num):010d}"

    _CIK_MAP_MEMORY = mapping
    return mapping


def _clean_html_text(html_body: str) -> str:
    soup = BeautifulSoup(html_body, "html.parser")
    for tag in soup(["script", "style", "noscript", "ix:header"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_DOC_CHARS]


def _make_doc_id(prefix: str, url: str) -> str:
    return f"{prefix}_{hashlib.sha256(url.encode('utf-8')).hexdigest()[:10]}"


def _find_exhibit_99_1(index_json: dict, primary_doc: str) -> Optional[str]:
    """Identify Exhibit 99.1 (earnings/press release) inside an 8-K filing directory."""
    items = index_json.get("directory", {}).get("item", [])
    candidates: List[str] = []
    for item in items:
        name = str(item.get("name", ""))
        lower = name.lower()
        if not lower.endswith((".htm", ".html", ".txt")):
            continue
        if name == primary_doc or "index" in lower:
            continue
        if re.search(r"(ex|exhibit)[-_.]?99[-_.]?1|99[-_.]?1", lower):
            return name
        if "99" in lower and "ex" in lower:
            candidates.append(name)
    return candidates[0] if candidates else None


def _extract_window_filings(
    block: dict,
    window: DateWindow,
    max_filings: int,
) -> List[Tuple[str, date, str, str, str]]:
    """Extract (form_type, filing_date, accession_nodash, primary_doc, description) inside window."""
    forms = block.get("form", [])
    filing_dates = block.get("filingDate", [])
    accessions = block.get("accessionNumber", [])
    primary_docs = block.get("primaryDocument", [])
    descriptions = block.get("primaryDocDescription", [])

    matches: List[Tuple[str, date, str, str, str]] = []
    for idx, (form_type, f_date_str) in enumerate(zip(forms, filing_dates)):
        if form_type not in {"8-K", "8-K/A", "6-K"}:
            continue
        try:
            f_date = date.fromisoformat(f_date_str)
        except ValueError:
            continue
        if window.contains(f_date):
            acc_nodash = str(accessions[idx]).replace("-", "")
            primary_name = str(primary_docs[idx]) if idx < len(primary_docs) else ""
            desc = str(descriptions[idx] if idx < len(descriptions) else form_type) or form_type
            matches.append((form_type, f_date, acc_nodash, primary_name, desc))
            if len(matches) >= max_filings:
                break
    return matches


def fetch_sec_8k_documents(
    ticker: str,
    window: DateWindow,
    max_filings: int = 3,
    timeout_sec: float = 8.0,
) -> Tuple[List[EvidenceDocument], str]:
    """
    Fetch date-windowed US Form 8-K (and Exhibit EX-99.1 if attached) from SEC EDGAR.
    Automatically checks historical archive overflow files for 5Y-10Y lookbacks.
    """
    symbol = ticker.strip().upper().split(".")[0]
    docs: List[EvidenceDocument] = []

    try:
        with httpx.Client(headers=_sec_headers(), timeout=timeout_sec, follow_redirects=True) as client:
            cik_map = _load_ticker_cik_map(client)
            cik = cik_map.get(symbol)
            if not cik:
                return [], f"skipped:ticker_not_in_sec_map({symbol})"

            sub_resp = _rate_limited_get(client, SEC_SUBMISSIONS_URL.format(cik=cik))
            filings_root = sub_resp.json().get("filings", {})
            recent = filings_root.get("recent", {})

            matched = _extract_window_filings(recent, window, max_filings)

            # Follow SEC historical overflow archives only when the target window predates recent filings
            if len(matched) < max_filings:
                for archive_meta in filings_root.get("files", []):
                    try:
                        f_from = date.fromisoformat(str(archive_meta.get("filingFrom", "")))
                        f_to = date.fromisoformat(str(archive_meta.get("filingTo", "")))
                        fname = str(archive_meta.get("name", ""))
                    except ValueError:
                        continue
                    if not fname or window.window_end < f_from or window.window_start > f_to:
                        continue
                    try:
                        arch_resp = _rate_limited_get(client, SEC_SUBMISSIONS_FILE_URL.format(filename=fname))
                        more = _extract_window_filings(arch_resp.json(), window, max_filings - len(matched))
                        matched.extend(more)
                    except Exception:
                        continue
                    if len(matched) >= max_filings:
                        break

            if not matched:
                return [], f"ok:0_filings_in_window(cik={cik})"

            cik_int = int(cik)
            for form_type, f_date, acc_nodash, primary_name, desc in matched:
                base_url = SEC_ARCHIVES_BASE.format(cik_int=cik_int, acc_nodash=acc_nodash)

                if primary_name:
                    primary_url = f"{base_url}/{primary_name}"
                    try:
                        p_resp = _rate_limited_get(client, primary_url)
                        p_text = _clean_html_text(p_resp.text)
                        if len(p_text) >= 120:
                            docs.append(
                                EvidenceDocument(
                                    doc_id=_make_doc_id("sec8k", primary_url),
                                    source_type="SEC_8K",
                                    title=f"SEC Form {form_type}: {desc} ({symbol}, {f_date.isoformat()})",
                                    url=primary_url,
                                    published_date=f_date,
                                    publisher="SEC EDGAR",
                                    raw_text=p_text,
                                    is_official_filing=True,
                                )
                            )
                    except Exception:
                        pass

                try:
                    idx_resp = _rate_limited_get(client, f"{base_url}/index.json")
                    ex_name = _find_exhibit_99_1(idx_resp.json(), primary_name)
                    if ex_name:
                        ex_url = f"{base_url}/{ex_name}"
                        ex_resp = _rate_limited_get(client, ex_url)
                        ex_text = _clean_html_text(ex_resp.text)
                        if len(ex_text) >= 120:
                            docs.append(
                                EvidenceDocument(
                                    doc_id=_make_doc_id("secex99", ex_url),
                                    source_type="SEC_EX99_1",
                                    title=f"SEC Form {form_type} Exhibit 99.1 Press Release ({symbol}, {f_date.isoformat()})",
                                    url=ex_url,
                                    published_date=f_date,
                                    publisher="SEC EDGAR",
                                    raw_text=ex_text,
                                    is_official_filing=True,
                                )
                            )
                except Exception:
                    pass

            return docs, f"ok:{len(docs)}_docs(cik={cik})"
    except Exception as exc:
        return docs, f"degraded:{type(exc).__name__}"