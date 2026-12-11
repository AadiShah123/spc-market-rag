from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Sequence, Set, Tuple

from app.rag.schemas import DateWindow, EvidenceChunk, EvidenceDocument

TIER1_PUBLISHERS = {
    "reuters",
    "bloomberg",
    "wall street journal",
    "wsj",
    "cnbc",
    "financial times",
    "barron's",
    "marketwatch",
    "yahoo finance",
    "the economic times",
    "economic times",
    "livemint",
    "mint",
    "moneycontrol",
    "business standard",
    "ndtv profit",
    "cnbc tv18",
}

ENTITY_STOPWORDS = {
    "limited", "ltd", "inc", "corp", "corporation", "company", "co",
    "holdings", "group", "industries", "india", "the", "of", "and",
}

POSITIVE_TERMS = ["surge", "rally", "jump", "beat", "beats", "upgrade", "record", "growth", "soar", "strong"]
NEGATIVE_TERMS = ["drop", "fall", "plunge", "miss", "misses", "downgrade", "cut", "probe", "lawsuit", "slump", "weak"]
CORE_CATALYST_TERMS = [
    "earnings", "revenue", "guidance", "quarter", "results", "profit",
    "outlook", "acquisition", "merger", "regulatory", "dividend", "filing",
]


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_document(
    doc: EvidenceDocument,
    chunk_words: int = 220,
    overlap_words: int = 40,
) -> List[Tuple[str, str]]:
    """Split long filings into overlapping word chunks while keeping short news items intact."""
    words = doc.raw_text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [(f"{doc.doc_id}_c0", " ".join(words))]

    step = max(chunk_words - overlap_words, 1)
    chunks: List[Tuple[str, str]] = []
    for idx, start in enumerate(range(0, len(words), step)):
        piece = words[start : start + chunk_words]
        if not piece:
            break
        chunks.append((f"{doc.doc_id}_c{idx}", " ".join(piece)))
        if start + chunk_words >= len(words):
            break
    return chunks


def _build_entity_tokens(ticker: str, company_name: str) -> Tuple[str, Set[str]]:
    base_ticker = ticker.strip().upper().split(".")[0].lower()
    name_tokens = {
        tok for tok in tokenize(company_name)
        if len(tok) >= 3 and tok not in ENTITY_STOPWORDS
    }
    if not name_tokens and len(base_ticker) >= 2:
        name_tokens.add(base_ticker)
    return base_ticker, name_tokens


def chunk_matches_entity(
    chunk_text: str,
    title: str,
    is_official_filing: bool,
    base_ticker: str,
    entity_tokens: Set[str],
) -> bool:
    """
    Entity-match gate (prepares Layer 1 anti-hallucination bouncer):
      - Official filings fetched via the company's own CIK / BSE scrip pass automatically.
      - News items must explicitly mention the ticker or a distinctive company-name token.
    """
    if is_official_filing:
        return True
    haystack = set(tokenize(f"{title} {chunk_text}"))
    if len(base_ticker) >= 2 and base_ticker in haystack:
        return True
    return bool(haystack & entity_tokens)


def _authority_multiplier(doc: EvidenceDocument) -> float:
    if doc.source_type == "SEC_EX99_1":
        return 1.50
    if doc.source_type in {"SEC_8K", "BSE_ANNOUNCEMENT"}:
        return 1.35
    pub_low = doc.publisher.lower()
    if any(t1 in pub_low for t1 in TIER1_PUBLISHERS):
        return 1.15
    return 1.00


def _proximity_multiplier(doc: EvidenceDocument, window: DateWindow) -> float:
    delta_days = abs((doc.published_date - window.anchor_date).days)
    if delta_days == 0:
        return 1.25
    if delta_days == 1:
        return 1.10
    return 0.95


def _bm25_plus_scores(
    tokenized_corpus: Sequence[List[str]],
    query_tokens: Sequence[str],
    k1: float = 1.5,
    b: float = 0.75,
    delta: float = 0.5,
) -> List[float]:
    """
    Zero-dependency BM25+ with strictly non-negative Robertson-Sparck Jones IDF.
    Safe even on tiny corpora (1-5 documents) where classic BM25 can return 0 or negative scores.
    """
    n_docs = len(tokenized_corpus)
    if n_docs == 0:
        return []

    doc_lens = [len(d) for d in tokenized_corpus]
    avgdl = max(sum(doc_lens) / n_docs, 1.0)

    df_counter: Counter[str] = Counter()
    tf_list: List[Counter[str]] = []
    for doc_tokens in tokenized_corpus:
        tf = Counter(doc_tokens)
        tf_list.append(tf)
        for term in tf:
            df_counter[term] += 1

    unique_q = list(dict.fromkeys(query_tokens))
    scores: List[float] = []
    for tf, dl in zip(tf_list, doc_lens):
        score = 0.0
        for term in unique_q:
            df = df_counter.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            freq = tf.get(term, 0)
            if freq > 0:
                denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
                score += idf * (((freq * (k1 + 1.0)) / denom) + delta)
        scores.append(score)
    return scores


def rank_evidence_chunks(
    documents: Sequence[EvidenceDocument],
    ticker: str,
    company_name: str,
    direction: str,
    window: DateWindow,
    top_k: int = 8,
) -> Tuple[List[EvidenceChunk], bool]:
    """
    Chunk documents, apply entity-match gate, and rank deterministically via:
      final_score = bm25_plus * source_authority * temporal_proximity
    Returns (top_k_chunks, entity_match_passed).
    """
    if not documents:
        return [], False

    base_ticker, entity_tokens = _build_entity_tokens(ticker, company_name)

    candidate_items: List[Tuple[EvidenceDocument, str, str]] = []
    for doc in documents:
        for chunk_id, chunk_text in chunk_document(doc):
            if chunk_matches_entity(
                chunk_text=chunk_text,
                title=doc.title,
                is_official_filing=doc.is_official_filing,
                base_ticker=base_ticker,
                entity_tokens=entity_tokens,
            ):
                candidate_items.append((doc, chunk_id, chunk_text))

    if not candidate_items:
        return [], False

    dir_terms = POSITIVE_TERMS if direction.upper() == "POSITIVE" else NEGATIVE_TERMS
    query_tokens = (
        [base_ticker]
        + list(entity_tokens)
        + CORE_CATALYST_TERMS
        + dir_terms
    )

    tokenized_corpus = [tokenize(f"{doc.title} {text}") for doc, _, text in candidate_items]
    bm25_scores = _bm25_plus_scores(tokenized_corpus, query_tokens)

    ranked: List[EvidenceChunk] = []
    for (doc, chunk_id, chunk_text), bm25 in zip(candidate_items, bm25_scores):
        auth = _authority_multiplier(doc)
        prox = _proximity_multiplier(doc, window)
        # Small positive floor ensures matched official filings still rank cleanly if wording is terse
        final = round(max(bm25, 0.25) * auth * prox, 4)
        ranked.append(
            EvidenceChunk(
                chunk_id=chunk_id,
                doc_id=doc.doc_id,
                source_type=doc.source_type,
                title=doc.title,
                url=doc.url,
                published_date=doc.published_date,
                publisher=doc.publisher,
                text=chunk_text,
                is_official_filing=doc.is_official_filing,
                bm25_score=round(bm25, 4),
                authority_multiplier=auth,
                proximity_multiplier=prox,
                final_score=final,
            )
        )

    ranked.sort(key=lambda c: (-c.final_score, c.published_date, c.chunk_id))
    return ranked[:top_k], True