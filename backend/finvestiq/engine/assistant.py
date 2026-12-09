"""Financial NLP, metric extraction, summarisation, anomalies, comparisons, queries and research reports.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import datetime as _dt
import enum
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sstats

from .backtesting import (
    run_strategy_backtest,
)
from .foundations import (
    DEFAULT_RISK_FREE_RATE,
    TRADING_DAYS_PER_YEAR,
    ArrayLike,
    ConvergenceError,
    InsufficientDataError,
    NotFoundError,
    ResultBase,
    ValidationError,
    annuity_payment,
    as_array,
    as_matrix,
    cagr,
    clamp,
    future_value,
    pct_change,
    present_value,
    rank_percentile,
    require,
    safe_divide,
    zscore,
)
from .market import (
    SYNTHETIC_UNIVERSE,
    MarketDataProvider,
    analyze_equity,
    atr,
    bollinger_bands,
    detect_trend,
    get_market_data_provider,
    macd,
    relative_volume,
    support_resistance_levels,
)
from .portfolio import (
    OptimizationConstraints,
    OptimizationResult,
    PerformanceReport,
    Portfolio,
    construct_portfolio,
    estimate_inputs,
    maximum_sharpe_portfolio,
    peer_percentile,
    performance_report,
    portfolio_statistics,
    sharpe_ratio,
)
from .risk import (
    VaRResult,
    build_risk_report,
    historical_var,
    max_drawdown,
    parametric_var,
    risk_dashboard_payload,
)
from .simulation import (
    GarchResult,
    fit_garch,
)
from .statements import (
    _RATIO_META,
    CompanyFinancials,
    RatioValue,
    analyze_cash_flows,
    compute_ratios,
    dupont_five_step,
    earnings_quality,
    roe_driver_diagnosis,
)
from .statistics import (
    TestResult,
    annualized_volatility,
    log_returns,
    simple_returns,
    volatility_regime,
)
from .valuation import (
    DCFResult,
    dcf_from_company,
    gordon_growth_value,
)

# =============================================================================
# SECTION 61. FINANCIAL NATURAL LANGUAGE PROCESSING
# =============================================================================

# Compact finance-domain sentiment lexicons in the spirit of the
# Loughran-McDonald categories (curated for this project, not copied).
POSITIVE_TERMS: frozenset[str] = frozenset("""
accelerate accelerated accelerating achieve achieved achievement advance advanced advantage beat beats benefit
benefited boost boosted breakthrough strong stronger strongest strength strengthen strengthened exceed exceeded
exceeding exceeds excellent expand expanded expansion favorable gain gained gains grew grow growing growth
improve improved improvement improving increase increased innovative leadership momentum outperform
outperformed profitable profitability progress record resilient robust solid success successful surge surpass
surpassed upgrade upgraded upside win won tailwind tailwinds optimistic confident confidence efficient
efficiency rebound recovered recovery healthy raise raised raising accretive
""".split())

NEGATIVE_TERMS: frozenset[str] = frozenset("""
adverse adversely challenge challenged challenging concern concerns decline declined declining decrease
decreased deficit deteriorate deteriorated deterioration difficult difficulty disappoint disappointed
disappointing downgrade downgraded downturn drop dropped fail failed failure fall fell headwind headwinds
impair impaired impairment lawsuit litigation lose loss losses lower miss missed negative penalty pressure
pressured recall restructuring risk risks shortfall slow slowdown slowed slowing soft softer softness
uncertain uncertainty unfavorable volatile volatility weak weaker weakness writedown write-down layoff
layoffs default delinquent delinquencies dilution dilutive bankruptcy investigation subpoena warning
""".split())

UNCERTAINTY_TERMS: frozenset[str] = frozenset("""
approximately believe could depend depends depending estimate estimated expect may might possible
possibly predict probable risk uncertain uncertainty unclear unknown unpredictable variable fluctuate
fluctuation assume assumption anticipate appear appears roughly tentative
""".split())

LITIGIOUS_TERMS: frozenset[str] = frozenset("""
allegation allegations allege alleged arbitration claim claims class-action complaint court defendant
indictment injunction lawsuit lawsuits litigation plaintiff regulatory settlement subpoena tribunal verdict
""".split())

NEGATORS: frozenset[str] = frozenset({"not", "no", "never", "neither", "nor", "without", "hardly", "barely", "didn't",
                                      "doesn't", "isn't", "wasn't", "weren't", "won't", "cannot", "can't"})

INTENSIFIERS: dict[str, float] = {"very": 1.5, "significantly": 1.6, "substantially": 1.6, "sharply": 1.7,
                                  "strongly": 1.5, "slightly": 0.6, "modestly": 0.7, "marginally": 0.5,
                                  "materially": 1.4, "dramatically": 1.8, "meaningfully": 1.4}

STOPWORDS: frozenset[str] = frozenset("""
a an and are as at be been being but by for from has have had he her his i if in into is it its itself me
more most my of on or our ours over she so such than that the their them then there these they this those
to too under up was we were what when where which while who whom why will with would you your also
""".split())

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-']*|\$?\d[\d,]*\.?\d*%?")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def tokenize(text: str, *, lower: bool = True, remove_stopwords: bool = False) -> list[str]:
    """Word and number tokens (keeps hyphenated words and percentages)."""
    tokens = _TOKEN_RE.findall(text or "")
    if lower:
        tokens = [t.lower() for t in tokens]
    if remove_stopwords:
        tokens = [t for t in tokens if t.lower() not in STOPWORDS]
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while protecting common abbreviations and decimals."""
    if not text:
        return []
    protected = re.sub(r"\b(Inc|Corp|Co|Ltd|Mr|Mrs|Ms|Dr|vs|U\.S|e\.g|i\.e|approx|est)\.", lambda m: m.group(0).replace(".", "<DOT>"), text)
    parts = _SENTENCE_RE.split(protected.strip())
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def stem(word: str) -> str:
    """Very small suffix-stripping stemmer adequate for keyword matching."""
    w = word.lower()
    for suffix in ("ational", "ization", "fulness", "ousness", "iveness", "ations", "ments", "ingly",
                   "ation", "ment", "ness", "ings", "edly", "ies", "ing", "ers", "ed", "ly", "es", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    return w


@dataclass
class SentimentResult(ResultBase):
    score: float
    label: str
    positive_hits: int
    negative_hits: int
    uncertainty_hits: int
    litigious_hits: int
    word_count: int
    tone: float
    top_positive: list[str]
    top_negative: list[str]


def lexicon_sentiment(text: str) -> SentimentResult:
    """Finance lexicon sentiment with negation handling and intensifiers.

    ``score`` lies in [-1, 1]; ``tone`` is (pos - neg) / words * 100.
    """
    tokens = tokenize(text)
    pos = neg = 0.0
    pos_words: Counter = Counter()
    neg_words: Counter = Counter()
    unc = lit = 0
    for i, tok in enumerate(tokens):
        window = tokens[max(0, i - 3) : i]
        negated = any(w in NEGATORS for w in window)
        weight = 1.0
        if i > 0 and tokens[i - 1] in INTENSIFIERS:
            weight = INTENSIFIERS[tokens[i - 1]]
        if tok in POSITIVE_TERMS:
            if negated:
                neg += weight
                neg_words[f"not {tok}"] += 1
            else:
                pos += weight
                pos_words[tok] += 1
        elif tok in NEGATIVE_TERMS:
            if negated:
                pos += weight * 0.5
                pos_words[f"not {tok}"] += 1
            else:
                neg += weight
                neg_words[tok] += 1
        if tok in UNCERTAINTY_TERMS:
            unc += 1
        if tok in LITIGIOUS_TERMS:
            lit += 1
    total = pos + neg
    score = (pos - neg) / total if total else 0.0
    words = max(len(tokens), 1)
    label = "positive" if score > 0.2 else "negative" if score < -0.2 else "neutral"
    return SentimentResult(score=float(score), label=label, positive_hits=int(round(pos)), negative_hits=int(round(neg)),
                           uncertainty_hits=unc, litigious_hits=lit, word_count=len(tokens),
                           tone=float((pos - neg) / words * 100),
                           top_positive=[w for w, _ in pos_words.most_common(5)],
                           top_negative=[w for w, _ in neg_words.most_common(5)])


def sentence_sentiments(text: str) -> list[dict[str, Any]]:
    """Sentiment for each sentence (useful for highlighting)."""
    return [{"sentence": s, "score": lexicon_sentiment(s).score, "label": lexicon_sentiment(s).label}
            for s in split_sentences(text)]


def readability(text: str) -> dict[str, float]:
    """Flesch reading ease, Flesch-Kincaid grade and Gunning fog index."""
    sentences = max(len(split_sentences(text)), 1)
    words = [t for t in tokenize(text) if t[0].isalpha()]
    n_words = max(len(words), 1)

    def syllables(word: str) -> int:
        w = word.lower().strip("'")
        groups = re.findall(r"[aeiouy]+", w)
        count = len(groups)
        if w.endswith("e") and count > 1 and not w.endswith(("le", "ee")):
            count -= 1
        return max(count, 1)

    syl = [syllables(w) for w in words]
    complex_words = sum(1 for s in syl if s >= 3)
    wps = n_words / sentences
    spw = sum(syl) / n_words
    return {"flesch_reading_ease": 206.835 - 1.015 * wps - 84.6 * spw,
            "flesch_kincaid_grade": 0.39 * wps + 11.8 * spw - 15.59,
            "gunning_fog": 0.4 * (wps + 100 * complex_words / n_words),
            "words": float(n_words), "sentences": float(sentences)}


def keyword_frequencies(text: str, top_n: int = 20, *, min_length: int = 3) -> list[tuple[str, int]]:
    """Most frequent content words (stopwords and numbers removed)."""
    tokens = [t for t in tokenize(text, remove_stopwords=True) if t[0].isalpha() and len(t) >= min_length]
    return Counter(tokens).most_common(top_n)


def ngrams(tokens: Sequence[str], n: int = 2) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def key_phrases(text: str, top_n: int = 10) -> list[tuple[str, int]]:
    """Frequent bigrams/trigrams of content words (RAKE-like)."""
    sentences = split_sentences(text)
    counts: Counter = Counter()
    for s in sentences:
        toks = tokenize(s)
        phrase: list[str] = []
        for t in toks + ["."]:
            if t in STOPWORDS or not t[0].isalpha():
                if 2 <= len(phrase) <= 4:
                    counts[" ".join(phrase)] += 1
                phrase = []
            else:
                phrase.append(t)
    return counts.most_common(top_n)


def tfidf_vectors(documents: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """TF-IDF matrix (documents x vocabulary) with L2-normalised rows."""
    require(len(documents) >= 1, "at least one document is required")
    docs = [[stem(t) for t in tokenize(d, remove_stopwords=True) if t[0].isalpha()] for d in documents]
    vocab = sorted({t for d in docs for t in d})
    index = {t: i for i, t in enumerate(vocab)}
    mat = np.zeros((len(docs), len(vocab)))
    for r, d in enumerate(docs):
        for t, cnt in Counter(d).items():
            mat[r, index[t]] = cnt / max(len(d), 1)
    df = (mat > 0).sum(axis=0)
    idf = np.log((1 + len(docs)) / (1 + df)) + 1
    mat *= idf
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return vocab, np.divide(mat, norms, out=np.zeros_like(mat), where=norms > 0)


def document_similarity(doc_a: str, doc_b: str) -> float:
    """Cosine similarity of TF-IDF vectors of two documents."""
    _, mat = tfidf_vectors([doc_a, doc_b])
    return float(mat[0] @ mat[1])


def detect_forward_looking(text: str) -> list[str]:
    """Sentences that contain guidance or forward-looking language."""
    markers = re.compile(r"\b(expect|expects|anticipate|guidance|outlook|forecast|plan|plans|intend|target|"
                         r"will|next (quarter|year)|fiscal (20\d\d|year)|going forward|project(ed|s)?)\b", re.I)
    return [s for s in split_sentences(text) if markers.search(s)]


def named_entities(text: str) -> dict[str, list[str]]:
    """Lightweight pattern-based entity extraction for financial text."""
    tickers = sorted(set(re.findall(r"(?:\$|\b(?:NYSE|NASDAQ|ticker)[:\s]+)([A-Z]{1,5})\b", text)))
    companies = sorted(set(m.strip() for m in re.findall(
        r"\b((?:[A-Z][a-zA-Z&]+\s){0,3}[A-Z][a-zA-Z&]+(?:,)?\s(?:Inc|Corp|Corporation|Ltd|LLC|plc|Group|Holdings|Co)\.?)",
        text)))
    money = re.findall(r"(?:US)?\$\s?\d[\d,]*(?:\.\d+)?\s?(?:billion|million|thousand|bn|mn|m|b|k)?", text, re.I)
    percents = re.findall(r"-?\d+(?:\.\d+)?\s?(?:%|percent|per cent|basis points|bps)", text, re.I)
    quarters = sorted(set(re.findall(r"\b(?:Q[1-4]|first|second|third|fourth)[\s-]*(?:quarter)?\s*(?:of\s*)?(?:fiscal\s*)?(?:20\d\d|FY\d\d)\b", text, re.I)))
    dates = re.findall(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b", text)
    return {"tickers": tickers, "companies": companies, "money": [m.strip() for m in money],
            "percentages": [p.strip() for p in percents], "periods": quarters, "dates": dates}


# =============================================================================
# SECTION 62. FINANCIAL METRIC EXTRACTION
# =============================================================================

METRIC_PATTERNS: dict[str, list[str]] = {
    "revenue": [r"(?:total\s+)?(?:net\s+)?(?:revenue|revenues|sales|turnover)"],
    "net_income": [r"net\s+(?:income|earnings|profit)", r"profit\s+attributable"],
    "operating_income": [r"operating\s+(?:income|profit)", r"\bEBIT\b(?!DA)"],
    "ebitda": [r"(?:adjusted\s+)?EBITDA"],
    "gross_margin": [r"gross\s+margin"],
    "operating_margin": [r"operating\s+margin"],
    "eps": [r"(?:diluted\s+)?(?:earnings|EPS)\s+per\s+(?:diluted\s+)?share", r"\bdiluted\s+EPS\b", r"\bEPS\b"],
    "free_cash_flow": [r"free\s+cash\s+flow"],
    "operating_cash_flow": [r"operating\s+cash\s+flows?",
                            r"(?:cash\s+(?:flow\s+)?from|net\s+cash\s+provided\s+by)\s+operat\w+(?:\s+activities)?"],
    "capex": [r"capital\s+expenditures?", r"\bcapex\b"],
    "dividend": [r"(?:quarterly\s+)?dividend"],
    "buyback": [r"(?:share\s+)?(?:repurchase|buyback)s?(?:\s+program)?"],
    "cash": [r"(?<!operating\s)(?<!free\s)cash(?!\s+flow)(?:\s+and\s+(?:cash\s+)?equivalents)?(?:\s+and\s+(?:short-term\s+)?(?:marketable\s+securities|investments))?"],
    "debt": [r"(?:total|long-term)\s+debt"],
    "users": [r"(?:monthly\s+)?active\s+users|subscribers|customers"],
}

_SCALE_WORDS: dict[str, float] = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mn": 1e6, "m": 1e6, "mm": 1e6,
                                  "billion": 1e9, "bn": 1e9, "b": 1e9, "trillion": 1e12, "tn": 1e12}

_NUMBER_RE = re.compile(
    r"(?P<neg>\(|-|negative\s)?(?P<cur>US\$|\$|€|£|¥)?\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s?"
    r"(?P<scale>thousand|million|billion|trillion|mn|bn|tn|mm|[kmb](?![a-z]))?\s?(?P<pct>%|percent|per cent|bps|basis points)?",
    re.I,
)


@dataclass
class ExtractedMetric(ResultBase):
    metric: str
    value: float
    unit: str
    raw: str
    sentence: str
    change: Optional[float] = None
    period: Optional[str] = None
    confidence: float = 0.5


def parse_number(text: str) -> Optional[tuple[float, str]]:
    """Parse the first number in text into (value, unit) with scale words applied."""
    m = _NUMBER_RE.search(text)
    if not m:
        return None
    value = float(m.group("num").replace(",", ""))
    scale = (m.group("scale") or "").lower()
    pct = (m.group("pct") or "").lower()
    if pct in {"bps", "basis points"}:
        return value / 1e4, "ratio"
    if pct:
        return value / 100.0, "ratio"
    value *= _SCALE_WORDS.get(scale, 1.0)
    if m.group("neg"):
        value = -value
    unit = "currency" if m.group("cur") else "number"
    return value, unit


def _change_near(sentence: str, start: int) -> Optional[float]:
    tail = sentence[start : start + 140]
    m = re.search(r"\b(up|increased?|rose|grew|growth of|higher by|gain of|down|decreased?|declined?|fell|lower by|"
                  r"drop of)\b[^.%]{0,25}?(\d+(?:\.\d+)?)\s?(%|percent|bps|basis points)", tail, re.I)
    if not m:
        return None
    val = float(m.group(2)) / (1e4 if m.group(3).lower() in {"bps", "basis points"} else 100.0)
    return -val if m.group(1).lower().startswith(("down", "decreas", "declin", "fell", "lower", "drop")) else val


_RATIO_METRICS = frozenset({"gross_margin", "operating_margin"})
_METRIC_VALUE_RE = re.compile(r"(?:of|was|were|at|to|reached|totaled|totalled|came in at|:|is|=)?\s*"
                              r"((?:\(|-)?(?:US\$|\$|€|£)?\s?\d[\d,]*(?:\.\d+)?\s?"
                              r"(?:thousand|million|billion|trillion|mn|bn|[kmb](?![a-z]))?\s?(?:%|percent|bps)?)", re.I)


def extract_metrics(text: str, metrics: Optional[Sequence[str]] = None) -> list[ExtractedMetric]:
    """Find financial metrics with their values, YoY change and period in free text."""
    wanted = list(metrics) if metrics else list(METRIC_PATTERNS)
    period_re = re.compile(r"\b(?:Q[1-4]\s?(?:FY)?\s?'?\d{2,4}|(?:first|second|third|fourth)\s+quarter(?:\s+of)?(?:\s+fiscal)?\s+\d{4}|"
                           r"(?:fiscal\s+(?:year\s+)?|FY\s?)\d{2,4}|full[- ]year\s+\d{4})\b", re.I)
    found: list[ExtractedMetric] = []
    for sentence in split_sentences(text):
        period_match = period_re.search(sentence)
        period = period_match.group(0) if period_match else None
        for metric in wanted:
            for pattern in METRIC_PATTERNS.get(metric, []):
                for m in re.finditer(pattern, sentence, re.I):
                    window = sentence[m.end() : m.end() + 80]
                    num_match, parsed = None, None
                    # A level metric ("revenue grew 12% to $4.2 billion") takes the first non-percentage figure;
                    # the percentage is the change and is picked up by _change_near instead.
                    for candidate in _METRIC_VALUE_RE.finditer(window):
                        cand = parse_number(candidate.group(1))
                        if cand is None:
                            continue
                        is_ratio = cand[1] == "ratio"
                        if is_ratio == (metric in _RATIO_METRICS):
                            num_match, parsed = candidate, cand
                            break
                    if num_match is None or parsed is None:
                        continue
                    value, unit = parsed
                    confidence = 0.6 + (0.2 if unit in ("currency", "ratio") else 0.0) + (0.1 if period else 0.0)
                    found.append(ExtractedMetric(metric=metric, value=value, unit=unit,
                                                 raw=num_match.group(1).strip(), sentence=sentence,
                                                 change=_change_near(sentence, m.end()), period=period,
                                                 confidence=min(confidence, 0.95)))
                    break
                else:
                    continue
                break
    # Keep the highest-confidence, first-mentioned value per metric and period.
    best: dict[tuple[str, Optional[str]], ExtractedMetric] = {}
    for item in found:
        key = (item.metric, item.period)
        if key not in best or item.confidence > best[key].confidence:
            best[key] = item
    return list(best.values())


def metrics_to_dict(items: Sequence[ExtractedMetric]) -> dict[str, float]:
    """Flatten extracted metrics into ``{metric: value}`` (first period wins)."""
    out: dict[str, float] = {}
    for it in items:
        out.setdefault(it.metric, it.value)
    return out


def extract_tables(text: str) -> list[pd.DataFrame]:
    """Parse whitespace or pipe delimited numeric tables embedded in text."""
    tables: list[pd.DataFrame] = []
    block: list[list[str]] = []

    def flush() -> None:
        if len(block) >= 2:
            width = max(len(r) for r in block)
            rows = [r + [""] * (width - len(r)) for r in block]
            frame = pd.DataFrame(rows[1:], columns=[c or f"col{i}" for i, c in enumerate(rows[0])])
            tables.append(frame)
        block.clear()

    for line in (text or "").splitlines():
        if "|" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            block.append(cells)
        elif re.search(r"\S+\s{2,}\S+", line) and re.search(r"\d", line):
            block.append(re.split(r"\s{2,}", line.strip()))
        else:
            flush()
    flush()
    return tables


def guidance_extraction(text: str) -> list[dict[str, Any]]:
    """Extract numeric guidance ranges such as 'revenue of $10.2 to $10.5 billion'."""
    out = []
    pattern = re.compile(r"(revenue|sales|EPS|earnings per share|operating margin|gross margin|capex|capital expenditures|"
                         r"free cash flow)[^.]{0,60}?(?:between|of|in the range of|to be)?\s*"
                         r"((?:\$)?\d[\d,]*(?:\.\d+)?)\s*(?:%|billion|million)?\s*(?:to|-|and)\s*((?:\$)?\d[\d,]*(?:\.\d+)?)\s*"
                         r"(%|billion|million|bn|mn)?", re.I)
    for sentence in detect_forward_looking(text):
        for m in pattern.finditer(sentence):
            scale = (m.group(4) or "").lower()
            mult = _SCALE_WORDS.get(scale, 1.0)
            low = float(m.group(2).replace("$", "").replace(",", ""))
            high = float(m.group(3).replace("$", "").replace(",", ""))
            if scale == "%":
                low, high, mult = low / 100, high / 100, 1.0
            out.append({"metric": m.group(1).lower(), "low": low * mult, "high": high * mult,
                        "midpoint": (low + high) / 2 * mult, "sentence": sentence})
    return out


# =============================================================================
# SECTION 63. EARNINGS REPORT SUMMARISATION
# =============================================================================


def _sentence_scores(sentences: Sequence[str], *, damping: float = 0.85, iterations: int = 50) -> np.ndarray:
    """TextRank over a TF-IDF cosine similarity graph."""
    if len(sentences) == 1:
        return np.array([1.0])
    _, mat = tfidf_vectors(sentences)
    sim = mat @ mat.T
    np.fill_diagonal(sim, 0.0)
    row_sums = sim.sum(axis=1, keepdims=True)
    trans = np.divide(sim, row_sums, out=np.full_like(sim, 1.0 / len(sentences)), where=row_sums > 0)
    scores = np.full(len(sentences), 1.0 / len(sentences))
    for _ in range(iterations):
        new = (1 - damping) / len(sentences) + damping * trans.T @ scores
        if np.abs(new - scores).sum() < 1e-9:
            scores = new
            break
        scores = new
    return scores


def extractive_summary(text: str, max_sentences: int = 5, *, boost_numbers: bool = True) -> list[str]:
    """Pick the most central sentences (TextRank) in their original order.

    Sentences with figures and financial vocabulary receive a small boost so
    summaries of earnings releases keep the key numbers.
    """
    sentences = split_sentences(text)
    if len(sentences) <= max_sentences:
        return sentences
    scores = _sentence_scores(sentences)
    if boost_numbers:
        for i, s in enumerate(sentences):
            if re.search(r"\d", s):
                scores[i] *= 1.25
            if re.search(r"\b(revenue|income|margin|EPS|guidance|cash flow|growth)\b", s, re.I):
                scores[i] *= 1.2
            if i == 0:
                scores[i] *= 1.1
    top = sorted(np.argsort(scores)[::-1][:max_sentences])
    return [sentences[i] for i in top]


@dataclass
class EarningsSummary(ResultBase):
    company: Optional[str]
    period: Optional[str]
    headline: str
    key_points: list[str]
    metrics: dict[str, float]
    metric_details: list[ExtractedMetric]
    guidance: list[dict[str, Any]]
    sentiment: SentimentResult
    forward_looking: list[str]
    risks: list[str]
    beat_miss: dict[str, str]


def summarize_earnings_report(text: str, *, company: Optional[str] = None,
                              consensus: Optional[Mapping[str, float]] = None,
                              max_points: int = 5) -> EarningsSummary:
    """Structured summary of an earnings release or call transcript."""
    require(bool(text and text.strip()), "report text is empty")
    details = extract_metrics(text)
    metrics = metrics_to_dict(details)
    sentiment = lexicon_sentiment(text)
    entities = named_entities(text)
    period = next((d.period for d in details if d.period), entities["periods"][0] if entities["periods"] else None)
    name = company or (entities["companies"][0] if entities["companies"] else None)
    risks = [s for s in split_sentences(text)
             if any(t in NEGATIVE_TERMS or t in LITIGIOUS_TERMS for t in tokenize(s))][:5]
    beat_miss: dict[str, str] = {}
    for key, expected in (consensus or {}).items():
        if key in metrics and expected:
            diff = metrics[key] / expected - 1
            beat_miss[key] = f"{'beat' if diff > 0.005 else 'miss' if diff < -0.005 else 'in line'} ({diff:+.1%} vs consensus)"
    parts = []
    if "revenue" in metrics:
        rev = next(d for d in details if d.metric == "revenue")
        chg = f", {rev.change:+.1%} year over year" if rev.change is not None else ""
        parts.append(f"revenue of {format_money(metrics['revenue'])}{chg}")
    if "eps" in metrics:
        parts.append(f"EPS of {metrics['eps']:.2f}")
    if "net_income" in metrics:
        parts.append(f"net income of {format_money(metrics['net_income'])}")
    headline = (f"{name or 'The company'} reported " + ", ".join(parts) if parts
                else f"{name or 'The company'} report tone is {sentiment.label}")
    if period:
        headline += f" for {period}"
    headline += f"; overall tone is {sentiment.label}."
    return EarningsSummary(company=name, period=period, headline=headline,
                           key_points=extractive_summary(text, max_points), metrics=metrics, metric_details=details,
                           guidance=guidance_extraction(text), sentiment=sentiment,
                           forward_looking=detect_forward_looking(text)[:5], risks=risks, beat_miss=beat_miss)


def format_money(value: float, currency: str = "$") -> str:
    """Human readable money with K/M/B/T suffixes."""
    if value is None or not math.isfinite(value):
        return "n/a"
    sign = "-" if value < 0 else ""
    v = abs(value)
    for threshold, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if v >= threshold:
            return f"{sign}{currency}{v / threshold:,.2f}{suffix}"
    return f"{sign}{currency}{v:,.2f}"


def format_pct(value: Optional[float], digits: int = 1) -> str:
    """Percentage formatting that tolerates None / NaN."""
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def compare_reports(previous_text: str, current_text: str) -> dict[str, Any]:
    """Language changes between two reports: similarity, tone shift, new risk terms."""
    prev_tokens = set(tokenize(previous_text))
    curr_tokens = set(tokenize(current_text))
    new_negative = sorted((curr_tokens - prev_tokens) & NEGATIVE_TERMS)
    dropped_positive = sorted((prev_tokens - curr_tokens) & POSITIVE_TERMS)
    s_prev, s_curr = lexicon_sentiment(previous_text), lexicon_sentiment(current_text)
    return {"similarity": document_similarity(previous_text, current_text), "tone_change": s_curr.tone - s_prev.tone,
            "sentiment_change": s_curr.score - s_prev.score, "new_negative_terms": new_negative,
            "dropped_positive_terms": dropped_positive,
            "uncertainty_change": s_curr.uncertainty_hits / max(s_curr.word_count, 1)
            - s_prev.uncertainty_hits / max(s_prev.word_count, 1)}


# =============================================================================
# SECTION 64. FINANCIAL ANOMALY DETECTION
# =============================================================================


def zscore_anomalies(values: ArrayLike, threshold: float = 3.0, *, robust: bool = True) -> list[dict[str, Any]]:
    """Points whose (robust) z-score exceeds the threshold."""
    x = as_array(values, "values", min_length=5)
    if robust:
        med = np.median(x)
        mad = np.median(np.abs(x - med)) * 1.4826
        if mad > 0:
            z = (x - med) / mad
        else:
            # More than half the values are identical: fall back to the mean
            # absolute deviation so isolated departures are still detected.
            mean_ad = np.mean(np.abs(x - med)) * 1.2533
            z = (x - med) / mean_ad if mean_ad > 0 else np.zeros_like(x)
    else:
        z = zscore(x)
    return [{"index": int(i), "value": float(x[i]), "zscore": float(z[i])} for i in np.where(np.abs(z) > threshold)[0]]


def iqr_anomalies(values: ArrayLike, k: float = 1.5) -> list[dict[str, Any]]:
    """Tukey fence outliers."""
    x = as_array(values, "values", min_length=4)
    q1, q3 = np.quantile(x, [0.25, 0.75])
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    return [{"index": int(i), "value": float(x[i]), "side": "high" if x[i] > hi else "low"}
            for i in np.where((x < lo) | (x > hi))[0]]


def isolation_forest_anomalies(features: Any, contamination: float = 0.05, seed: int = 0,
                               names: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Multivariate anomaly detection with scikit-learn's IsolationForest."""
    x = as_matrix(features, "features", min_rows=10)
    from sklearn.ensemble import IsolationForest

    model = IsolationForest(contamination=contamination, random_state=seed, n_estimators=200)
    labels = model.fit_predict(x)
    scores = -model.score_samples(x)
    idx = np.where(labels == -1)[0]
    rows = [{"index": int(i), "score": float(scores[i]), "label": names[i] if names else None} for i in idx]
    return {"anomalies": sorted(rows, key=lambda r: -r["score"]), "scores": scores.tolist(),
            "threshold": float(np.min(scores[idx])) if len(idx) else None}


def benford_analysis(values: ArrayLike, alpha: float = 0.05) -> dict[str, Any]:
    """First-digit Benford's law test (chi-square and mean absolute deviation)."""
    x = np.abs(as_array(values, "values", min_length=50))
    x = x[x >= 1]
    require(len(x) >= 50, "at least 50 values >= 1 are required for a Benford test")
    first = np.array([int(str(int(v))[0]) for v in x])
    observed = np.array([(first == d).mean() for d in range(1, 10)])
    expected = np.log10(1 + 1 / np.arange(1, 10))
    chi2 = float(len(x) * np.sum((observed - expected) ** 2 / expected))
    p = float(sstats.chi2.sf(chi2, 8))
    mad = float(np.mean(np.abs(observed - expected)))
    conformity = ("close conformity" if mad < 0.006 else "acceptable conformity" if mad < 0.012
                  else "marginal conformity" if mad < 0.015 else "nonconformity")
    return {"observed": observed.tolist(), "expected": expected.tolist(), "chi_square": chi2, "p_value": p,
            "mad": mad, "conformity": conformity, "suspicious": p < alpha and mad >= 0.015, "n": int(len(x))}


def ratio_anomalies(company_ratios: Mapping[str, float], peer_ratios: Mapping[str, Sequence[float]],
                    threshold: float = 2.0) -> list[dict[str, Any]]:
    """Ratios that deviate strongly from the peer distribution (robust z-score)."""
    out = []
    for name, value in company_ratios.items():
        peers = np.asarray(peer_ratios.get(name, []), dtype=float)
        peers = peers[np.isfinite(peers)]
        if len(peers) < 3 or not math.isfinite(value):
            continue
        med = float(np.median(peers))
        mad = float(np.median(np.abs(peers - med)) * 1.4826) or float(peers.std(ddof=1)) or 1e-9
        z = (value - med) / mad
        if abs(z) >= threshold:
            out.append({"ratio": name, "value": value, "peer_median": med, "robust_z": z,
                        "direction": "above peers" if z > 0 else "below peers"})
    return sorted(out, key=lambda r: -abs(r["robust_z"]))


def statement_anomalies(company: CompanyFinancials, growth_threshold: float = 0.5) -> list[dict[str, Any]]:
    """Red flags across periods: divergent growth rates and unusual line item jumps."""
    flags: list[dict[str, Any]] = []
    periods = company.periods
    for prev, curr in zip(periods, periods[1:]):
        rev_g = pct_change(curr.income.revenue, prev.income.revenue)
        rec_g = pct_change(curr.balance.receivables, prev.balance.receivables)
        inv_g = pct_change(curr.balance.inventory, prev.balance.inventory)
        ni_g = pct_change(curr.income.net_income, prev.income.net_income)
        ocf_g = pct_change(curr.cash_flow.operating_cash_flow, prev.cash_flow.operating_cash_flow)
        if math.isfinite(rec_g) and math.isfinite(rev_g) and rec_g - rev_g > 0.2:
            flags.append({"period": curr.period, "flag": "receivables growing much faster than revenue",
                          "receivables_growth": rec_g, "revenue_growth": rev_g})
        if math.isfinite(inv_g) and math.isfinite(rev_g) and inv_g - rev_g > 0.25:
            flags.append({"period": curr.period, "flag": "inventory build-up outpacing sales",
                          "inventory_growth": inv_g, "revenue_growth": rev_g})
        if math.isfinite(ni_g) and math.isfinite(ocf_g) and ni_g > 0.1 and ocf_g < -0.1:
            flags.append({"period": curr.period, "flag": "earnings up while operating cash flow fell",
                          "net_income_growth": ni_g, "ocf_growth": ocf_g})
        for item in ("selling_general_admin", "research_development", "other_operating_expense"):
            g = pct_change(getattr(curr.income, item), getattr(prev.income, item))
            if math.isfinite(g) and abs(g) > growth_threshold and getattr(prev.income, item) > 0:
                flags.append({"period": curr.period, "flag": f"{item.replace('_', ' ')} changed by {g:+.0%}",
                              "growth": g})
        gm_prev = safe_divide(prev.income.gross_profit, prev.income.revenue)
        gm_curr = safe_divide(curr.income.gross_profit, curr.income.revenue)
        if math.isfinite(gm_prev) and math.isfinite(gm_curr) and abs(gm_curr - gm_prev) > 0.05:
            flags.append({"period": curr.period, "flag": f"gross margin moved {gm_curr - gm_prev:+.1%}",
                          "previous": gm_prev, "current": gm_curr})
    return flags


def transaction_anomalies(amounts: ArrayLike, timestamps: Optional[Sequence[Any]] = None, *, round_threshold: float = 0.2,
                          z_threshold: float = 3.5) -> dict[str, Any]:
    """Journal-entry style tests: outliers, round-number concentration, duplicates and weekend postings."""
    x = as_array(amounts, "amounts", min_length=10)
    outliers = zscore_anomalies(x, z_threshold)
    round_share = float(np.mean(np.isclose(np.mod(np.abs(x), 1000), 0)))
    counts = Counter(np.round(x, 2).tolist())
    duplicates = [{"amount": k, "count": v} for k, v in counts.items() if v > 1]
    weekend = 0
    if timestamps is not None:
        weekend = int(sum(1 for t in pd.to_datetime(list(timestamps)) if t.weekday() >= 5))
    flags = []
    if round_share > round_threshold:
        flags.append(f"{round_share:.0%} of amounts are round thousands")
    if duplicates:
        flags.append(f"{len(duplicates)} duplicated amounts")
    if weekend:
        flags.append(f"{weekend} entries posted on weekends")
    if outliers:
        flags.append(f"{len(outliers)} statistical outliers")
    return {"outliers": outliers, "round_number_share": round_share, "duplicates": duplicates[:20],
            "weekend_entries": weekend, "benford": benford_analysis(x) if np.sum(np.abs(x) >= 1) >= 50 else None,
            "flags": flags}


def price_anomalies(close: ArrayLike, volume: Optional[ArrayLike] = None, window: int = 20,
                    threshold: float = 4.0) -> list[dict[str, Any]]:
    """Unusual price moves, optionally confirmed by abnormal volume."""
    c = as_array(close, "close", min_length=window + 2)
    r = simple_returns(c)
    s = pd.Series(r)
    z = ((s - s.rolling(window).mean().shift(1)) / s.rolling(window).std().shift(1)).to_numpy()
    rel_vol = relative_volume(volume, window)[1:] if volume is not None else None
    out = []
    for i in np.where(np.abs(np.nan_to_num(z)) > threshold)[0]:
        row = {"index": int(i + 1), "return": float(r[i]), "zscore": float(z[i])}
        if rel_vol is not None and math.isfinite(rel_vol[i]):
            row["relative_volume"] = float(rel_vol[i])
            row["volume_confirmed"] = bool(rel_vol[i] > 2)
        out.append(row)
    return out


# =============================================================================
# SECTION 65. COMPANY COMPARISON
# =============================================================================


@dataclass
class CompanyProfile(ResultBase):
    """Normalised fundamentals used for side-by-side comparisons."""

    ticker: str
    name: str
    sector: str
    metrics: dict[str, float]

    @classmethod
    def from_financials(cls, company: CompanyFinancials) -> "CompanyProfile":
        latest = company.latest
        prev = company.previous
        ratios = {r.name: r.value for r in compute_ratios(latest, prev)}
        inc = latest.income
        metrics = {
            "revenue": inc.revenue,
            "net_income": inc.net_income,
            "ebitda": inc.ebitda,
            "free_cash_flow": latest.cash_flow.free_cash_flow,
            "revenue_growth": pct_change(inc.revenue, prev.income.revenue) if prev else float("nan"),
            "eps_growth": pct_change(inc.eps_diluted, prev.income.eps_diluted) if prev else float("nan"),
            **{k: v for k, v in ratios.items() if isinstance(v, (int, float))},
        }
        return cls(company.ticker, company.name or company.ticker, company.sector, metrics)


COMPARISON_DIMENSIONS: dict[str, list[tuple[str, bool]]] = {
    # dimension -> [(metric, higher_is_better)]
    "growth": [("revenue_growth", True), ("eps_growth", True)],
    "profitability": [("gross_margin", True), ("operating_margin", True), ("net_margin", True), ("roe", True),
                      ("roic", True)],
    "financial_health": [("current_ratio", True), ("debt_to_equity", False), ("interest_coverage", True),
                         ("net_debt_to_ebitda", False)],
    "efficiency": [("asset_turnover", True), ("cash_conversion_cycle", False), ("inventory_turnover", True)],
    "cash_generation": [("fcf_margin", True), ("ocf_to_net_income", True)],
    "valuation": [("pe_ratio", False), ("ev_to_ebitda", False), ("pb_ratio", False), ("fcf_yield", True)],
}


def compare_companies(profiles: Sequence[CompanyProfile], *, dimensions: Optional[Sequence[str]] = None,
                      weights: Optional[Mapping[str, float]] = None) -> dict[str, Any]:
    """Rank companies on each dimension using percentile scores and build a composite."""
    require(len(profiles) >= 2, "at least two companies are required for a comparison")
    dims = list(dimensions) if dimensions else list(COMPARISON_DIMENSIONS)
    for d in dims:
        require(d in COMPARISON_DIMENSIONS, f"unknown dimension '{d}'", allowed=sorted(COMPARISON_DIMENSIONS))
    w = {d: 1.0 for d in dims}
    if weights:
        w.update({k: float(v) for k, v in weights.items() if k in w})
    tickers = [p.ticker for p in profiles]
    dim_scores: dict[str, dict[str, float]] = {t: {} for t in tickers}
    metric_table: dict[str, dict[str, float]] = {t: {} for t in tickers}
    for dim in dims:
        per_metric: list[np.ndarray] = []
        for metric, hib in COMPARISON_DIMENSIONS[dim]:
            vals = np.array([p.metrics.get(metric, float("nan")) for p in profiles], dtype=float)
            for t, v in zip(tickers, vals):
                metric_table[t][metric] = float(v)
            mask = np.isfinite(vals)
            if mask.sum() < 2:
                continue
            if metric in {"pe_ratio", "ev_to_ebitda", "pb_ratio"}:
                mask &= vals > 0
                if mask.sum() < 2:
                    continue
            ranks = np.full(len(vals), np.nan)
            pct = rank_percentile(vals[mask])
            ranks[mask] = pct if hib else 1 - pct
            per_metric.append(ranks)
        if per_metric:
            stacked = np.vstack(per_metric)
            avg = np.nanmean(np.where(np.isfinite(stacked), stacked, np.nan), axis=0)
            for t, s in zip(tickers, avg):
                dim_scores[t][dim] = float(s * 100) if math.isfinite(s) else float("nan")
    composite = {}
    for t in tickers:
        valid = {d: s for d, s in dim_scores[t].items() if math.isfinite(s)}
        total_w = sum(w[d] for d in valid)
        composite[t] = sum(s * w[d] for d, s in valid.items()) / total_w if total_w else float("nan")
    ranking = sorted(tickers, key=lambda t: -composite[t] if math.isfinite(composite[t]) else float("inf"))
    leaders = {d: max(tickers, key=lambda t: dim_scores[t].get(d, -1) if math.isfinite(dim_scores[t].get(d, float("nan"))) else -1)
               for d in dims}
    return {"ranking": ranking, "composite_scores": composite, "dimension_scores": dim_scores,
            "dimension_leaders": leaders, "metrics": metric_table}


def comparison_narrative(result: Mapping[str, Any]) -> list[str]:
    """Plain-English takeaways from :func:`compare_companies`."""
    lines = []
    ranking = result["ranking"]
    scores = result["composite_scores"]
    lines.append(f"{ranking[0]} ranks first overall with a composite score of {scores[ranking[0]]:.0f}/100, "
                 f"ahead of {', '.join(ranking[1:3])}.")
    for dim, leader in result["dimension_leaders"].items():
        score = result["dimension_scores"][leader].get(dim)
        if score is not None and math.isfinite(score):
            lines.append(f"{leader} leads on {dim.replace('_', ' ')} ({score:.0f}/100).")
    weakest = ranking[-1]
    weak_dims = sorted(((d, s) for d, s in result["dimension_scores"][weakest].items() if math.isfinite(s)),
                       key=lambda kv: kv[1])[:2]
    if weak_dims:
        lines.append(f"{weakest} trails the group, mainly on " + " and ".join(d.replace("_", " ") for d, _ in weak_dims) + ".")
    return lines


def peer_benchmark_table(target: CompanyProfile, peers: Sequence[CompanyProfile],
                         metrics: Optional[Sequence[str]] = None) -> list[dict[str, Any]]:
    """Target metric vs peer median, quartiles and percentile rank."""
    names = list(metrics) if metrics else sorted({m for dim in COMPARISON_DIMENSIONS.values() for m, _ in dim})
    hib_map = {m: h for dim in COMPARISON_DIMENSIONS.values() for m, h in dim}
    rows = []
    for m in names:
        vals = np.array([p.metrics.get(m, float("nan")) for p in peers], dtype=float)
        vals = vals[np.isfinite(vals)]
        tv = target.metrics.get(m, float("nan"))
        if len(vals) == 0 or not math.isfinite(tv):
            continue
        rows.append({"metric": m, "target": tv, "peer_median": float(np.median(vals)),
                     "peer_q1": float(np.quantile(vals, 0.25)), "peer_q3": float(np.quantile(vals, 0.75)),
                     "percentile": peer_percentile(tv, vals, hib_map.get(m, True))})
    return rows


def similarity_matrix(profiles: Sequence[CompanyProfile], metrics: Sequence[str]) -> dict[str, Any]:
    """Cosine similarity of standardised metric vectors (find closest comparables)."""
    mat = np.array([[p.metrics.get(m, np.nan) for m in metrics] for p in profiles], dtype=float)
    col_mean = np.nanmean(mat, axis=0)
    col_std = np.nanstd(mat, axis=0)
    col_std[col_std == 0] = 1.0
    z = np.nan_to_num((mat - col_mean) / col_std)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    unit = np.divide(z, norms, out=np.zeros_like(z), where=norms > 0)
    sim = unit @ unit.T
    tickers = [p.ticker for p in profiles]
    closest = {}
    for i, t in enumerate(tickers):
        order = [j for j in np.argsort(sim[i])[::-1] if j != i]
        closest[t] = [tickers[j] for j in order[:3]]
    return {"tickers": tickers, "matrix": sim.tolist(), "closest": closest}


# =============================================================================
# SECTION 66. NATURAL LANGUAGE FINANCIAL QUERIES
# =============================================================================


class QueryIntent(str, enum.Enum):
    PRICE = "price"
    PERFORMANCE = "performance"
    VOLATILITY = "volatility"
    RISK = "risk"
    TECHNICAL = "technical"
    COMPARE = "compare"
    CORRELATION = "correlation"
    OPTIMIZE = "optimize"
    VALUATION = "valuation"
    FORECAST = "forecast"
    DEFINITION = "definition"
    CALCULATION = "calculation"
    BACKTEST = "backtest"
    UNKNOWN = "unknown"


@dataclass
class ParsedQuery(ResultBase):
    text: str
    intent: QueryIntent
    symbols: list[str]
    period_days: Optional[int]
    metric: Optional[str]
    parameters: dict[str, Any]
    confidence: float


_INTENT_KEYWORDS: list[tuple[QueryIntent, tuple[str, ...]]] = [
    (QueryIntent.OPTIMIZE, ("optimize", "optimise", "optimal portfolio", "efficient frontier", "max sharpe",
                            "maximum sharpe", "minimum variance", "risk parity", "allocate")),
    (QueryIntent.BACKTEST, ("backtest", "back-test", "strategy", "crossover strategy", "momentum strategy")),
    (QueryIntent.FORECAST, ("forecast", "predict", "projection", "next month", "next week", "arima", "garch")),
    (QueryIntent.CORRELATION, ("correlation", "correlated", "covariance")),
    (QueryIntent.COMPARE, ("compare", " vs ", " versus ", "better than", "outperform")),
    (QueryIntent.RISK, ("var", "value at risk", "expected shortfall", "cvar", "drawdown", "risk", "stress")),
    (QueryIntent.VOLATILITY, ("volatility", "volatile", "vol ", "standard deviation")),
    (QueryIntent.TECHNICAL, ("rsi", "macd", "bollinger", "moving average", "sma", "ema", "atr", "stochastic",
                             "support", "resistance", "trend", "technical")),
    (QueryIntent.VALUATION, ("valuation", "dcf", "intrinsic value", "fair value", "undervalued", "overvalued",
                             "discounted cash flow", "dividend discount")),
    (QueryIntent.CALCULATION, ("calculate", "compute", "npv", "irr", "present value", "future value", "loan",
                               "payment", "cagr", "black-scholes", "option price")),
    (QueryIntent.PERFORMANCE, ("return", "performance", "perform", "gain", "how did", "sharpe", "sortino",
                               "ytd", "year to date")),
    (QueryIntent.DEFINITION, ("what is", "what are", "define", "explain", "meaning of", "how does")),
    (QueryIntent.PRICE, ("price", "quote", "trading at", "how much is", "worth", "cost of")),
]

_PERIOD_PATTERNS: list[tuple[str, int]] = [
    (r"\b(\d+)\s*(?:trading\s+)?days?\b", 1), (r"\b(\d+)\s*weeks?\b", 5), (r"\b(\d+)\s*months?\b", 21),
    (r"\b(\d+)\s*(?:years?|yrs?)\b", 252),
]

_NAMED_PERIODS: dict[str, int] = {"today": 1, "this week": 5, "past week": 5, "last week": 5, "this month": 21,
                                  "past month": 21, "last month": 21, "quarter": 63, "last quarter": 63,
                                  "ytd": 252, "year to date": 252, "this year": 252, "past year": 252,
                                  "last year": 252, "annual": 252, "decade": 2520}

_COMPANY_ALIASES: dict[str, str] = {
    "apple": "AAPL", "microsoft": "MSFT", "nvidia": "NVDA", "amazon": "AMZN", "google": "GOOGL",
    "alphabet": "GOOGL", "jpmorgan": "JPM", "jp morgan": "JPM", "exxon": "XOM", "exxonmobil": "XOM",
    "johnson & johnson": "JNJ", "johnson and johnson": "JNJ", "procter": "PG", "s&p 500": "SPY", "s&p": "SPY",
    "nasdaq": "QQQ", "treasuries": "TLT", "long bonds": "TLT", "gold": "GLD", "oil": "USO",
    "bitcoin": "BTC-USD", "btc": "BTC-USD", "ethereum": "ETH-USD", "eth": "ETH-USD", "euro": "EURUSD",
    "yen": "USDJPY", "pound": "GBPUSD", "sterling": "GBPUSD",
}

_NON_TICKERS: frozenset[str] = frozenset({"I", "A", "VS", "AND", "OR", "THE", "VAR", "CVAR", "ES", "RSI", "MACD",
                                          "ATR", "SMA", "EMA", "DCF", "NPV", "IRR", "YTD", "USD", "EPS", "PE",
                                          "ROE", "ROA", "GDP", "CAGR", "ETF", "WHAT", "HOW", "IS", "OF", "FOR",
                                          "MY", "ME", "TO", "IN", "ON", "AT", "IT", "BY", "BE", "DO", "IF", "AN"})


def extract_symbols(text: str, known: Optional[Iterable[str]] = None) -> list[str]:
    """Find ticker symbols and company names mentioned in a query."""
    found: list[str] = []
    lowered = text.lower()
    for alias in sorted(_COMPANY_ALIASES, key=len, reverse=True):
        if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", lowered):
            sym = _COMPANY_ALIASES[alias]
            if sym not in found:
                found.append(sym)
    known_set = {k.upper() for k in (known or SYNTHETIC_UNIVERSE)}
    for tok in re.findall(r"\$?\b[A-Z]{1,5}(?:-USD)?\b", text):
        sym = tok.lstrip("$").upper()
        if sym in _NON_TICKERS:
            continue
        if tok.startswith("$") or sym in known_set:
            if sym not in found:
                found.append(sym)
    return found


def extract_period(text: str) -> Optional[int]:
    """Translate phrases like '6 months' or 'year to date' into trading days."""
    lowered = text.lower()
    for pattern, mult in _PERIOD_PATTERNS:
        m = re.search(pattern, lowered)
        if m:
            return int(m.group(1)) * mult
    for phrase in sorted(_NAMED_PERIODS, key=len, reverse=True):
        if phrase in lowered:
            return _NAMED_PERIODS[phrase]
    return None


def _extract_numbers(text: str) -> list[float]:
    vals = []
    for m in re.finditer(r"-?\$?\d[\d,]*(?:\.\d+)?\s?(%|k|m|bn|b|million|billion)?", text, re.I):
        parsed = parse_number(m.group(0).replace("$", ""))
        if parsed:
            vals.append(parsed[0])
    return vals


def parse_financial_query(text: str) -> ParsedQuery:
    """Rule-based intent and entity extraction for natural language questions."""
    require(bool(text and text.strip()), "query is empty")
    require(len(text) <= 1000, "query is too long (max 1000 characters)")
    lowered = f" {text.lower()} "
    scores: Counter = Counter()
    for intent, keywords in _INTENT_KEYWORDS:
        for kw in keywords:
            if kw in lowered:
                scores[intent] += 2 if " " in kw.strip() else 1
    symbols = extract_symbols(text)
    if len(symbols) >= 2 and not scores:
        scores[QueryIntent.COMPARE] += 1
    if scores:
        intent, top = scores.most_common(1)[0]
        confidence = min(0.95, 0.5 + 0.15 * top - 0.1 * (len(scores) - 1))
    else:
        intent, confidence = (QueryIntent.PRICE, 0.4) if symbols else (QueryIntent.UNKNOWN, 0.1)
    if intent is QueryIntent.DEFINITION and symbols:
        # "What is the price of AAPL?" asks for data about a symbol, not a definition.
        others = [i for i, _ in scores.most_common() if i is not QueryIntent.DEFINITION]
        intent = others[0] if others else QueryIntent.PRICE
    params: dict[str, Any] = {}
    m = re.search(r"(\d{2}(?:\.\d+)?)\s*%?\s*(?:confidence|var)", lowered)
    if m:
        params["confidence"] = float(m.group(1)) / 100
    indicator = next((k for k in ("rsi", "macd", "bollinger", "atr", "stochastic", "sma", "ema", "adx")
                      if k in lowered), None)
    if indicator:
        params["indicator"] = indicator
    method = next((k for k, v in {"max_sharpe": ("sharpe",), "min_variance": ("minimum variance", "min variance"),
                                  "risk_parity": ("risk parity",), "hrp": ("hierarchical",)}.items()
                   if any(x in lowered for x in v)), None)
    if method:
        params["method"] = method
    numbers = _extract_numbers(text)
    if numbers:
        params["numbers"] = numbers
    metric = next((k for k in ("sharpe", "sortino", "beta", "alpha", "drawdown", "return", "volatility",
                               "var", "correlation", "npv", "irr", "cagr") if k in lowered), None)
    if intent is QueryIntent.DEFINITION:
        term = re.sub(r"^(what is|what are|define|explain|meaning of|how does)\s+(an?\s+|the\s+)?", "",
                      text.strip().lower()).strip(" ?.")
        params["term"] = term
    return ParsedQuery(text=text.strip(), intent=intent, symbols=symbols, period_days=extract_period(text),
                       metric=metric, parameters=params, confidence=float(max(confidence, 0.1)))


FINANCIAL_GLOSSARY: dict[str, str] = {
    "sharpe ratio": "Excess return over the risk-free rate per unit of total volatility; higher means better "
                    "risk-adjusted performance.",
    "sortino ratio": "Like the Sharpe ratio but only penalises downside volatility below a target return.",
    "beta": "Sensitivity of an asset's returns to market returns; 1.0 moves with the market, above 1 amplifies it.",
    "alpha": "Return earned beyond what the asset's market exposure (beta) explains.",
    "value at risk": "The loss that is not expected to be exceeded over a horizon at a given confidence level.",
    "var": "Value at Risk: the loss threshold that should only be exceeded with a small probability, e.g. 5%.",
    "expected shortfall": "The average loss in the worst cases beyond the VaR threshold (also called CVaR).",
    "maximum drawdown": "The largest peak-to-trough decline in value before a new high is reached.",
    "volatility": "The annualised standard deviation of returns, the most common measure of risk.",
    "dcf": "Discounted cash flow valuation: the present value of expected future free cash flows.",
    "wacc": "Weighted average cost of capital: the blended required return of debt and equity holders.",
    "ebitda": "Earnings before interest, taxes, depreciation and amortisation, a proxy for operating cash profit.",
    "rsi": "Relative Strength Index: a 0-100 momentum oscillator; above 70 is overbought, below 30 oversold.",
    "macd": "Moving Average Convergence Divergence: the gap between a 12- and 26-period EMA and its signal line.",
    "bollinger bands": "A moving average with bands two standard deviations above and below it.",
    "efficient frontier": "The set of portfolios with the highest expected return for each level of risk.",
    "risk parity": "An allocation in which every asset contributes the same amount of portfolio risk.",
    "p/e ratio": "Share price divided by earnings per share; how much investors pay for one unit of earnings.",
    "roe": "Return on equity: net income divided by shareholders' equity.",
    "duration": "The sensitivity of a bond's price to changes in interest rates, measured in years.",
    "free cash flow": "Operating cash flow minus capital expenditure: cash available to capital providers.",
    "dupont analysis": "A decomposition of ROE into margin, asset turnover and financial leverage.",
    "cagr": "Compound annual growth rate: the constant yearly rate that links a start and end value.",
    "black-scholes": "A closed-form model for European option prices based on lognormal stock prices.",
    "garch": "A model in which today's variance depends on yesterday's shock and variance (volatility clustering).",
    "arima": "AutoRegressive Integrated Moving Average: a linear model for forecasting time series.",
    "monte carlo simulation": "Estimating outcomes by simulating many random scenarios of the underlying variables.",
    "black-litterman": "A portfolio model that blends market-implied returns with an investor's own views.",
    "information ratio": "Active return relative to a benchmark divided by tracking error.",
    "tracking error": "The volatility of the difference between portfolio and benchmark returns.",
}


def define_term(term: str) -> Optional[str]:
    """Look up a glossary definition with fuzzy matching."""
    key = term.strip().lower().rstrip("?. ")
    if key in FINANCIAL_GLOSSARY:
        return FINANCIAL_GLOSSARY[key]
    import difflib

    match = difflib.get_close_matches(key, list(FINANCIAL_GLOSSARY), n=1, cutoff=0.6)
    if match:
        return FINANCIAL_GLOSSARY[match[0]]
    for k, v in FINANCIAL_GLOSSARY.items():
        if k in key or key in k:
            return v
    return None


@dataclass
class QueryAnswer(ResultBase):
    query: ParsedQuery
    answer: str
    data: dict[str, Any]
    follow_ups: list[str]


class FinancialQueryEngine:
    """Answers natural language questions using the analytics engines.

    Answers are produced deterministically from computed results so every
    number in the response is traceable to a calculation.
    """

    def __init__(self, provider: Optional[MarketDataProvider] = None, risk_free: float = DEFAULT_RISK_FREE_RATE) -> None:
        self.provider = provider or get_market_data_provider()
        self.risk_free = risk_free

    def _closes(self, symbol: str, days: Optional[int]) -> np.ndarray:
        hist = self.provider.get_history(symbol)
        closes = hist["close"].to_numpy(float)
        if days:
            closes = closes[-(days + 1):]
        require(len(closes) >= 3, f"not enough data for {symbol}")
        return closes

    def answer(self, text: str) -> QueryAnswer:
        q = parse_financial_query(text)
        handler = getattr(self, f"_handle_{q.intent.value}", self._handle_unknown)
        try:
            answer, data, follow = handler(q)
        except (NotFoundError, InsufficientDataError, ValidationError) as exc:
            answer, data, follow = f"I could not complete that analysis: {exc.message}", {"error": exc.to_dict()}, []
        return QueryAnswer(query=q, answer=answer, data=data, follow_ups=follow)

    def _need_symbol(self, q: ParsedQuery, n: int = 1) -> list[str]:
        if len(q.symbols) < n:
            raise ValidationError(f"please mention at least {n} ticker symbol(s) or company name(s)")
        return q.symbols

    def _handle_price(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        sym = self._need_symbol(q)[0]
        quote = self.provider.get_quote(sym)
        return (f"{sym} last closed at {quote['price']:,.2f}, {quote['change_pct']:+.2%} on the day.",
                quote, [f"How volatile has {sym} been over the last 3 months?", f"What is the RSI of {sym}?"])

    def _handle_performance(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        sym = self._need_symbol(q)[0]
        days = q.period_days or 252
        c = self._closes(sym, days)
        r = simple_returns(c)
        total = float(c[-1] / c[0] - 1)
        sr = sharpe_ratio(r, self.risk_free) if len(r) > 2 else float("nan")
        mdd = max_drawdown(r)["max_drawdown"]
        data = {"symbol": sym, "period_days": days, "total_return": total, "sharpe_ratio": sr, "max_drawdown": mdd,
                "annualized_volatility": annualized_volatility(r) if len(r) > 2 else float("nan")}
        return (f"Over the last {days} trading days {sym} returned {total:+.2%} with a Sharpe ratio of {sr:.2f} "
                f"and a maximum drawdown of {mdd:.2%}.", data,
                [f"Compare {sym} with SPY", f"What is the 95% VaR of {sym}?"])

    def _handle_volatility(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        sym = self._need_symbol(q)[0]
        c = self._closes(sym, q.period_days or 252)
        r = log_returns(c)
        vol = float(r.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
        regime = volatility_regime(r, min(21, len(r) - 1), len(r))
        return (f"{sym}'s annualised volatility is {vol:.1%}; recent volatility is {regime['regime']} "
                f"({regime['ratio']:.2f}x the longer-run level).", {"symbol": sym, "volatility": vol, **regime},
                [f"Fit a GARCH model to {sym}", f"What is the maximum drawdown of {sym}?"])

    def _handle_risk(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        sym = self._need_symbol(q)[0]
        conf = float(q.parameters.get("confidence", 0.95))
        c = self._closes(sym, q.period_days or 504)
        r = simple_returns(c)
        h = historical_var(r, conf)
        p = parametric_var(r, conf)
        dd = max_drawdown(r)
        data = {"symbol": sym, "confidence": conf, "historical_var": h.var, "parametric_var": p.var,
                "expected_shortfall": h.expected_shortfall, "max_drawdown": dd["max_drawdown"]}
        return (f"At {conf:.0%} confidence the 1-day historical VaR of {sym} is {h.var:.2%} "
                f"(parametric {p.var:.2%}) with expected shortfall of {h.expected_shortfall:.2%}. "
                f"Its maximum drawdown in the window was {dd['max_drawdown']:.2%}.", data,
                [f"Stress test a portfolio holding {sym}", f"Backtest the VaR model for {sym}"])

    def _handle_technical(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        sym = self._need_symbol(q)[0]
        hist = self.provider.get_history(sym)
        snap = analyze_equity(sym, hist)
        ind = q.parameters.get("indicator", "rsi")
        c = hist["close"].to_numpy(float)
        detail: dict[str, Any] = {"trend": snap.trend, "rsi_14": snap.rsi_14, "signals": snap.signals}
        if ind == "macd":
            m = macd(c)
            detail.update({"macd": float(m["macd"][-1]), "signal": float(m["signal"][-1])})
        elif ind == "bollinger":
            b = bollinger_bands(c)
            detail.update({"upper": float(b["upper"][-1]), "lower": float(b["lower"][-1]), "percent_b": float(b["percent_b"][-1])})
        elif ind == "atr":
            detail["atr"] = float(atr(hist["high"], hist["low"], hist["close"])[-1])
        text = f"{sym} is in a {snap.trend} with RSI at {snap.rsi_14:.1f}."
        if snap.signals:
            text += " Signals: " + "; ".join(snap.signals[:3]) + "."
        return text, detail, [f"Find support and resistance for {sym}", f"Backtest a moving average strategy on {sym}"]

    def _handle_compare(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        syms = self._need_symbol(q, 2)[:5]
        days = q.period_days or 252
        rows = []
        for s in syms:
            c = self._closes(s, days)
            r = simple_returns(c)
            rows.append({"symbol": s, "return": float(c[-1] / c[0] - 1), "volatility": annualized_volatility(r),
                         "sharpe_ratio": sharpe_ratio(r, self.risk_free),
                         "max_drawdown": max_drawdown(r)["max_drawdown"]})
        best = max(rows, key=lambda r: r["sharpe_ratio"])
        text = "; ".join(f"{r['symbol']} {r['return']:+.1%} (Sharpe {r['sharpe_ratio']:.2f})" for r in rows)
        return (f"Over {days} trading days: {text}. {best['symbol']} had the best risk-adjusted return.",
                {"comparison": rows}, [f"What is the correlation between {syms[0]} and {syms[1]}?"])

    def _handle_correlation(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        syms = self._need_symbol(q, 2)[:8]
        closes = self.provider.get_closes(syms).iloc[-((q.period_days or 252) + 1):]
        corr = closes.pct_change().dropna().corr()
        pair = float(corr.iloc[0, 1])
        strength = "strong" if abs(pair) > 0.7 else "moderate" if abs(pair) > 0.4 else "weak"
        return (f"The correlation of daily returns between {syms[0]} and {syms[1]} is {pair:.2f} ({strength}).",
                {"matrix": {k: {kk: float(vv) for kk, vv in row.items()} for k, row in corr.to_dict().items()}},
                [f"Optimize a portfolio of {', '.join(syms)}"])

    def _handle_optimize(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        syms = self._need_symbol(q, 2)[:15]
        closes = self.provider.get_closes(syms)
        mu, cov = estimate_inputs(closes.pct_change().dropna(), cov_method="ledoit_wolf")
        method = q.parameters.get("method", "max_sharpe")
        method_map = {"max_sharpe": "maximum_sharpe", "min_variance": "minimum_variance", "risk_parity": "risk_parity",
                      "hrp": "hrp"}
        res = construct_portfolio(method_map.get(method, "maximum_sharpe"), mu, cov, names=list(closes.columns),
                                  risk_free=self.risk_free)
        alloc = ", ".join(f"{k} {v:.0%}" for k, v in sorted(res.weights.items(), key=lambda kv: -kv[1]) if v > 0.005)
        return (f"The {res.method.replace('_', ' ')} portfolio allocates {alloc}, with an expected return of "
                f"{res.expected_return:.1%} and volatility of {res.volatility:.1%} (Sharpe {res.sharpe_ratio:.2f}).",
                res.to_dict(), ["Show the efficient frontier for these assets"])

    def _handle_valuation(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        nums = q.parameters.get("numbers", [])
        if len(nums) >= 3:
            dividend, rate, growth = nums[:3]
            if rate > 1:
                rate /= 100
            if growth > 1:
                growth /= 100
            value = gordon_growth_value(dividend, rate, growth)
            return (f"With a dividend of {dividend:.2f}, required return {rate:.1%} and growth {growth:.1%}, the "
                    f"Gordon growth value is {value:,.2f}.", {"value": value}, [])
        return ("Valuation needs company financial statements. Upload statements in the Financial Analysis module "
                "to run DCF, DDM and comparable company valuations.", {}, ["Explain DCF valuation"])

    def _handle_forecast(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        sym = self._need_symbol(q)[0]
        c = self._closes(sym, 504)
        r = log_returns(c)
        horizon = min(q.period_days or 21, 63)
        g = fit_garch(r, forecast_horizon=horizon)
        drift = float(r.mean())
        expected = float(c[-1] * math.exp(drift * horizon))
        vol_h = g.forecast_volatility[-1] / math.sqrt(TRADING_DAYS_PER_YEAR) * math.sqrt(horizon)
        lo, hi = expected * math.exp(-1.96 * vol_h), expected * math.exp(1.96 * vol_h)
        return (f"A drift-plus-GARCH model projects {sym} near {expected:,.2f} in {horizon} trading days with a 95% "
                f"range of {lo:,.2f} to {hi:,.2f}. Forecasts are statistical estimates, not investment advice.",
                {"expected_price": expected, "low_95": lo, "high_95": hi, "garch_persistence": g.persistence},
                [f"How volatile is {sym}?"])

    def _handle_definition(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        term = q.parameters.get("term", q.text)
        definition = define_term(term)
        if definition is None:
            return (f"I do not have a definition for '{term}' yet.", {"term": term},
                    ["What is the Sharpe ratio?", "What is Value at Risk?"])
        return definition, {"term": term}, []

    def _handle_calculation(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        lowered = q.text.lower()
        nums = q.parameters.get("numbers", [])
        if "cagr" in lowered and len(nums) >= 3:
            value = cagr(nums[0], nums[1], nums[2])
            return f"The CAGR from {nums[0]:,.2f} to {nums[1]:,.2f} over {nums[2]:g} years is {value:.2%}.", {"cagr": value}, []
        if ("loan" in lowered or "payment" in lowered or "mortgage" in lowered) and len(nums) >= 3:
            principal, rate, years = nums[0], nums[1], nums[2]
            rate = rate / 100 if rate > 1 else rate
            pmt = annuity_payment(principal, rate / 12, int(round(years * 12)))
            return (f"A {principal:,.0f} loan at {rate:.2%} over {years:g} years costs {pmt:,.2f} per month.",
                    {"monthly_payment": pmt}, [])
        if ("future value" in lowered or "grow" in lowered) and len(nums) >= 3:
            pv, rate, years = nums[0], nums[1], nums[2]
            rate = rate / 100 if rate > 1 else rate
            fv = future_value(pv, rate, years)
            return f"{pv:,.2f} growing at {rate:.2%} for {years:g} years becomes {fv:,.2f}.", {"future_value": fv}, []
        if ("present value" in lowered or "discount" in lowered) and len(nums) >= 3:
            fv, rate, years = nums[0], nums[1], nums[2]
            rate = rate / 100 if rate > 1 else rate
            pv = present_value(fv, rate, years)
            return f"The present value of {fv:,.2f} in {years:g} years at {rate:.2%} is {pv:,.2f}.", {"present_value": pv}, []
        return ("Tell me the numbers to use, for example: 'calculate the monthly payment on a 300000 loan at 6% "
                "for 30 years'.", {}, [])

    def _handle_backtest(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        sym = self._need_symbol(q)[0]
        prices = self.provider.get_history(sym)[["close"]].rename(columns={"close": sym})
        name = "ts_momentum" if "momentum" in q.text.lower() else "mean_reversion" if "reversion" in q.text.lower() else "ma_crossover"
        res = run_strategy_backtest(name, prices)["result"]
        bh = (prices[sym].iloc[-1] / prices[sym].iloc[0]) - 1
        return (f"The {name.replace('_', ' ')} strategy on {sym} returned {res.metrics['total_return']:+.1%} "
                f"(Sharpe {res.metrics['sharpe_ratio']:.2f}, max drawdown {res.metrics['max_drawdown']:.1%}) "
                f"versus {bh:+.1%} for buy and hold.", {"metrics": res.metrics, "buy_and_hold_return": float(bh)},
                [f"Run a walk-forward test on {sym}"])

    def _handle_unknown(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        return ("I can answer questions about prices, performance, volatility, risk (VaR), technical indicators, "
                "comparisons, correlations, portfolio optimisation, forecasts, valuation and financial terms.",
                {}, ["What is the Sharpe ratio?", "Compare AAPL and MSFT over 6 months", "What is the 99% VaR of SPY?"])


# =============================================================================
# SECTION 67. AUTOMATED RESEARCH REPORTS
# =============================================================================


@dataclass
class ReportSection(ResultBase):
    title: str
    body: str
    data: dict[str, Any] = field(default_factory=dict)
    charts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ResearchReport(ResultBase):
    title: str
    subject: str
    generated_at: str
    rating: Optional[str]
    summary: str
    sections: list[ReportSection]
    disclaimer: str = ("This report was generated automatically from quantitative models and the data provided. "
                       "It is for informational purposes only and is not investment advice.")

    def to_markdown(self) -> str:
        lines = [f"# {self.title}", "", f"*Generated {self.generated_at}*", ""]
        if self.rating:
            lines += [f"**Model rating:** {self.rating}", ""]
        lines += ["## Summary", "", self.summary, ""]
        for sec in self.sections:
            lines += [f"## {sec.title}", "", sec.body, ""]
            if sec.data:
                rows = [(k, v) for k, v in sec.data.items() if isinstance(v, (int, float, str)) and not isinstance(v, bool)]
                if rows:
                    lines += ["| Metric | Value |", "|---|---|"]
                    for k, v in rows:
                        shown = f"{v:,.4g}" if isinstance(v, float) else str(v)
                        lines.append(f"| {k.replace('_', ' ')} | {shown} |")
                    lines.append("")
        lines += ["---", "", f"_{self.disclaimer}_", ""]
        return "\n".join(lines)

    def to_html(self) -> str:
        import html as _html

        md = self.to_markdown()
        out = []
        in_table = False
        for line in md.splitlines():
            esc = _html.escape(line)
            if line.startswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if set("".join(cells)) <= set("-"):
                    continue
                if not in_table:
                    out.append("<table>")
                    in_table = True
                out.append("<tr>" + "".join(f"<td>{_html.escape(c)}</td>" for c in cells) + "</tr>")
                continue
            if in_table:
                out.append("</table>")
                in_table = False
            if line.startswith("# "):
                out.append(f"<h1>{_html.escape(line[2:])}</h1>")
            elif line.startswith("## "):
                out.append(f"<h2>{_html.escape(line[3:])}</h2>")
            elif line.strip() == "---":
                out.append("<hr/>")
            elif line.strip():
                esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)
                esc = re.sub(r"(?<!\*)\*(?!\*)(.+?)\*", r"<em>\1</em>", esc)
                esc = re.sub(r"_(.+?)_", r"<em>\1</em>", esc)
                out.append(f"<p>{esc}</p>")
        if in_table:
            out.append("</table>")
        return "<article class=\"finvestiq-report\">" + "\n".join(out) + "</article>"


def _rating_from_score(score: float) -> str:
    if score >= 75:
        return "Strong"
    if score >= 60:
        return "Favourable"
    if score >= 40:
        return "Neutral"
    if score >= 25:
        return "Cautious"
    return "Weak"


def company_research_report(company: CompanyFinancials, *, wacc_rate: Optional[float] = None,
                            terminal_growth: float = 0.025, peers: Optional[Sequence[CompanyProfile]] = None,
                            narrative_text: Optional[str] = None) -> ResearchReport:
    """Fundamental research report built from a company's statements."""
    latest = company.latest
    prev = company.previous
    ratios = {r.name: r.value for r in compute_ratios(latest, prev)}
    sections: list[ReportSection] = []
    score = 50.0
    inc = latest.income
    growth = pct_change(inc.revenue, prev.income.revenue) if prev else float("nan")
    body = (f"Revenue was {format_money(inc.revenue)} with a gross margin of {format_pct(ratios.get('gross_margin'))}, "
            f"an operating margin of {format_pct(ratios.get('operating_margin'))} and a net margin of "
            f"{format_pct(ratios.get('net_margin'))}.")
    if math.isfinite(growth):
        body += f" Revenue changed {growth:+.1%} versus the prior period."
        score += clamp(growth * 100, -15, 15)
    sections.append(ReportSection("Business Performance", body, {
        "revenue": inc.revenue, "revenue_growth": growth, "gross_margin": ratios.get("gross_margin"),
        "operating_margin": ratios.get("operating_margin"), "net_margin": ratios.get("net_margin")}))
    dupont = dupont_five_step(inc, latest.balance, prev.balance if prev else None)
    diagnosis = " ".join(roe_driver_diagnosis(dupont))
    sections.append(ReportSection("Returns and DuPont Analysis",
                                  f"Return on equity is {format_pct(dupont.roe)}. {diagnosis}", dupont.to_dict()))
    score += clamp((dupont.roe - 0.10) * 100, -10, 15) if math.isfinite(dupont.roe) else 0
    health = (f"The current ratio is {ratios.get('current_ratio', float('nan')):.2f}, debt to equity is "
              f"{ratios.get('debt_to_equity', float('nan')):.2f} and interest coverage is "
              f"{ratios.get('interest_coverage', float('nan')):.1f}x.")
    nd = ratios.get("net_debt_to_ebitda", float("nan"))
    if math.isfinite(nd):
        health += f" Net debt is {nd:.1f}x EBITDA."
        score += 5 if nd < 2 else -10 if nd > 4 else 0
    sections.append(ReportSection("Financial Health", health, {k: ratios.get(k) for k in (
        "current_ratio", "quick_ratio", "debt_to_equity", "interest_coverage", "net_debt_to_ebitda")}))
    cfa = analyze_cash_flows(latest, prev)
    sections.append(ReportSection("Cash Flow", f"Free cash flow was {format_money(cfa.free_cash_flow)} with cash "
                                  f"conversion of {cfa.cash_conversion:.2f}x. Pattern: {cfa.pattern}. "
                                  + " ".join(cfa.observations), {"fcff": cfa.fcff, "fcfe": cfa.fcfe,
                                                                 "free_cash_flow": cfa.free_cash_flow}))
    eq = earnings_quality(latest, prev)
    score += (eq.score - 50) * 0.3
    sections.append(ReportSection("Earnings Quality",
                                  f"Earnings quality grade {eq.grade} ({eq.score:.0f}/100). "
                                  + (" Red flags: " + " ".join(eq.red_flags) if eq.red_flags else " No major red flags."),
                                  {"score": eq.score, "grade": eq.grade, "sloan_accrual_ratio": eq.sloan_accrual_ratio}))
    if wacc_rate is not None and len(company.periods) >= 2:
        try:
            dcf = dcf_from_company(company, wacc_rate=wacc_rate, terminal_growth=terminal_growth)
            text = (f"A {len(dcf.projections)}-year DCF at a {wacc_rate:.1%} WACC and {terminal_growth:.1%} terminal "
                    f"growth gives an enterprise value of {format_money(dcf.enterprise_value)} and "
                    f"{dcf.value_per_share:,.2f} per share. The terminal value represents "
                    f"{dcf.terminal_value_share:.0%} of enterprise value.")
            data = {"enterprise_value": dcf.enterprise_value, "equity_value": dcf.equity_value,
                    "value_per_share": dcf.value_per_share}
            if latest.share_price:
                upside = dcf.value_per_share / latest.share_price - 1
                text += f" Against the share price of {latest.share_price:,.2f} that implies {upside:+.1%}."
                data["upside"] = upside
                score += clamp(upside * 50, -15, 15)
            sections.append(ReportSection("Valuation", text, data))
        except (ValidationError, ConvergenceError) as exc:
            sections.append(ReportSection("Valuation", f"DCF valuation was not possible: {exc.message}"))
    if peers:
        target = CompanyProfile.from_financials(company)
        comp = compare_companies([target, *peers])
        sections.append(ReportSection("Peer Comparison", " ".join(comparison_narrative(comp)),
                                      {"rank": comp["ranking"].index(target.ticker) + 1,
                                       "composite_score": comp["composite_scores"][target.ticker]}))
    if narrative_text:
        summ = summarize_earnings_report(narrative_text, company=company.name or company.ticker)
        sections.append(ReportSection("Management Commentary", " ".join(summ.key_points[:3]) +
                                      f" Overall tone: {summ.sentiment.label}.", {"tone": summ.sentiment.tone}))
    score = clamp(score, 0, 100)
    rating = _rating_from_score(score)
    summary = (f"{company.name or company.ticker} receives a model rating of {rating} ({score:.0f}/100) based on "
               f"growth, profitability, balance sheet strength, cash generation and earnings quality.")
    return ResearchReport(title=f"{company.name or company.ticker} ({company.ticker}) Fundamental Research",
                          subject=company.ticker, generated_at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                          rating=rating, summary=summary, sections=sections)


def market_research_report(symbol: str, provider: Optional[MarketDataProvider] = None,
                           benchmark: str = "SPY") -> ResearchReport:
    """Quantitative market report: price action, technicals, risk and forecast."""
    prov = provider or get_market_data_provider()
    hist = prov.get_history(symbol)
    bench = prov.get_history(benchmark)["close"].to_numpy(float)
    snap = analyze_equity(symbol, hist, market_close=bench, dates=list(hist.index))
    c = hist["close"].to_numpy(float)
    r = simple_returns(c)
    n = min(len(r), len(bench) - 1)
    perf = performance_report(r[-n:], benchmark_returns=simple_returns(bench)[-n:])
    var = historical_var(r, 0.99)
    sr = support_resistance_levels(hist["high"], hist["low"], hist["close"])
    sections = [
        ReportSection("Price Action", f"{symbol.upper()} closed at {snap.last_price:,.2f}, {snap.change_1m:+.1%} over one "
                      f"month and {snap.change_3m:+.1%} over three months. It trades {snap.distance_from_high:.1%} from its "
                      f"52-week high.", {"last_price": snap.last_price, "change_1m": snap.change_1m,
                                         "change_3m": snap.change_3m, "high_52w": snap.high_52w, "low_52w": snap.low_52w}),
        ReportSection("Technical Picture", f"The trend is {snap.trend} and RSI(14) is {snap.rsi_14:.1f}. "
                      + ("; ".join(snap.signals) + "." if snap.signals else ""),
                      {"nearest_support": sr["support"][0]["level"] if sr["support"] else None,
                       "nearest_resistance": sr["resistance"][0]["level"] if sr["resistance"] else None}),
        ReportSection("Risk and Performance", f"Annualised volatility is {perf.annual_volatility:.1%}, the Sharpe ratio is "
                      f"{perf.sharpe_ratio:.2f} and the maximum drawdown is {perf.max_drawdown:.1%}. Beta to {benchmark} "
                      f"is {perf.beta:.2f}. One-day 99% VaR is {var.var:.2%}.",
                      {"annual_return": perf.annual_return, "volatility": perf.annual_volatility,
                       "sharpe_ratio": perf.sharpe_ratio, "beta": perf.beta, "var_99": var.var}),
    ]
    trend_score = detect_trend(c).score
    score = clamp(50 + trend_score * 0.3 + perf.sharpe_ratio * 8, 0, 100)
    return ResearchReport(title=f"{symbol.upper()} Market Intelligence Report", subject=symbol.upper(),
                          generated_at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                          rating=_rating_from_score(score),
                          summary=f"{symbol.upper()} is in a {snap.trend} with {snap.regime} conditions; "
                                  f"risk-adjusted performance versus {benchmark} gives a model score of {score:.0f}/100.",
                          sections=sections)


def portfolio_research_report(portfolio: Portfolio, provider: Optional[MarketDataProvider] = None) -> ResearchReport:
    """Portfolio review combining risk report, optimisation suggestion and diversification."""
    prov = provider or get_market_data_provider()
    closes = prov.get_closes(portfolio.symbols)
    rets = closes.pct_change().dropna()
    risk = build_risk_report(portfolio, rets)
    mu, cov = estimate_inputs(rets, cov_method="ledoit_wolf")
    current = portfolio.weight_vector(list(closes.columns))
    cur_stats = portfolio_statistics(current, mu, cov)
    opt = maximum_sharpe_portfolio(mu, cov, names=list(closes.columns),
                                   constraints=OptimizationConstraints(max_weight=0.4))
    sections = [
        ReportSection("Risk Profile", " ".join(risk.commentary), risk_dashboard_payload(risk)["headline"]),
        ReportSection("Diversification", f"The portfolio has {len(portfolio.holdings)} holdings, an effective number of "
                      f"{risk.concentration['effective_holdings']:.1f} positions and a diversification ratio of "
                      f"{cur_stats['diversification_ratio']:.2f}.", {"hhi": risk.concentration["hhi"]}),
        ReportSection("Optimisation Opportunity", f"Historical estimates suggest a maximum-Sharpe allocation (40% cap) "
                      f"with Sharpe {opt.sharpe_ratio:.2f} versus {cur_stats['sharpe_ratio']:.2f} today. Estimates of "
                      f"expected returns are noisy; treat this as a starting point for review.",
                      {"current_sharpe": cur_stats["sharpe_ratio"], "optimized_sharpe": opt.sharpe_ratio}),
    ]
    return ResearchReport(title=f"Portfolio Review: {portfolio.name}", subject=portfolio.name,
                          generated_at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                          rating=risk.risk_rating.title() + " risk", summary=risk.commentary[0], sections=sections)


# =============================================================================
# SECTION 68. ANALYTICAL EXPLANATIONS
# =============================================================================


def explain_ratio(name: str, value: float, benchmark: Optional[float] = None) -> str:
    """One-paragraph explanation of a ratio value."""
    meta = _RATIO_META.get(name)
    formula = meta[1] if meta else name
    hib = meta[2] if meta else None
    if not math.isfinite(value):
        return f"{name.replace('_', ' ').title()} could not be calculated because an input is zero or missing."
    pct_style = name.endswith(("margin", "yield")) or name in {"roe", "roa", "roic", "payout_ratio"}
    shown = f"{value:.1%}" if pct_style else f"{value:,.2f}"
    text = f"{name.replace('_', ' ').title()} is {shown}, calculated as {formula}."
    if benchmark is not None and hib is not None:
        better = value >= benchmark if hib else value <= benchmark
        ref = f"{benchmark:.1%}" if pct_style else f"{benchmark:,.2f}"
        text += f" This is {'better' if better else 'worse'} than the reference level of {ref}."
    return text


def explain_var(result: VaRResult) -> str:
    """Plain-language explanation of a VaR result."""
    amount = f" ({result.var_amount:,.0f})" if result.var_amount else ""
    es_amount = f" ({result.es_amount:,.0f})" if result.es_amount else ""
    return (f"Using the {result.method.replace('_', ' ')} method, there is a {1 - result.confidence:.0%} chance of "
            f"losing more than {result.var:.2%}{amount} over {result.horizon_days} day(s). When such a loss does occur, "
            f"the average loss is expected to be {result.expected_shortfall:.2%}{es_amount}.")


def explain_optimization(result: OptimizationResult) -> str:
    """Narrative for an optimisation result."""
    top = sorted(result.weights.items(), key=lambda kv: -abs(kv[1]))[:3]
    holdings = ", ".join(f"{k} ({v:.0%})" for k, v in top)
    risk_top = max(result.risk_contributions.items(), key=lambda kv: kv[1]) if result.risk_contributions else None
    text = (f"The {result.method.replace('_', ' ')} portfolio's largest positions are {holdings}. It targets an "
            f"expected return of {result.expected_return:.1%} with {result.volatility:.1%} volatility, a Sharpe ratio "
            f"of {result.sharpe_ratio:.2f}.")
    if risk_top:
        text += f" {risk_top[0]} contributes the largest share of risk ({risk_top[1]:.0%})."
    if not result.success:
        text += f" Note: the optimiser reported '{result.message}'."
    return text


def explain_dcf(result: DCFResult, share_price: Optional[float] = None) -> str:
    """Narrative for a DCF valuation."""
    text = (f"The forecast cash flows are worth {format_money(result.pv_forecast)} today and the terminal value adds "
            f"{format_money(result.pv_terminal_value)}, giving an enterprise value of {format_money(result.enterprise_value)} "
            f"and {result.value_per_share:,.2f} per share. {result.terminal_value_share:.0%} of the value comes from "
            f"beyond the forecast horizon")
    text += ", so the result is sensitive to the terminal assumptions." if result.terminal_value_share > 0.75 else "."
    if share_price:
        gap = result.value_per_share / share_price - 1
        text += f" Relative to the market price of {share_price:,.2f} this suggests {gap:+.1%}."
    return text


def explain_performance(report: PerformanceReport) -> str:
    """Narrative for a performance report."""
    text = (f"The strategy earned {report.annual_return:.1%} a year with {report.annual_volatility:.1%} volatility, "
            f"a Sharpe ratio of {report.sharpe_ratio:.2f} and a Sortino ratio of {report.sortino_ratio:.2f}. The worst "
            f"peak-to-trough loss was {report.max_drawdown:.1%}.")
    if report.beta is not None and report.jensens_alpha is not None:
        text += (f" Against its benchmark, beta is {report.beta:.2f} and Jensen's alpha is {report.jensens_alpha:.2%} "
                 f"a year with an information ratio of {report.information_ratio:.2f}.")
    if report.skewness < -0.5:
        text += " Returns are negatively skewed, so large losses are more common than large gains."
    if report.excess_kurtosis > 3:
        text += " Fat tails mean normal-distribution risk estimates understate extreme moves."
    return text


def explain_test(result: TestResult) -> str:
    """Explain a hypothesis test outcome for a non-statistician."""
    return (f"The {result.test} returned a statistic of {result.statistic:.3f} with a p-value of {result.p_value:.4f}. "
            f"Because the p-value is {'below' if result.reject_null else 'above'} {result.alpha:.0%}, we "
            f"{'reject' if result.reject_null else 'cannot reject'} the null hypothesis that {result.null_hypothesis}: "
            f"{result.conclusion}.")


def explain_garch(result: GarchResult) -> str:
    """Narrative for a fitted GARCH model."""
    return (f"The {result.model.upper()} model finds a volatility persistence of {result.persistence:.3f}; shocks to "
            f"volatility decay with a half-life of about {result.half_life:.0f} periods. Long-run volatility is "
            f"{result.long_run_volatility:.1%} and the next-period forecast is {result.forecast_volatility[0]:.1%}"
            + (" with a negative-return leverage effect." if result.gamma > 0.01 and result.model != "egarch" else "."))


def explain(obj: Any, **kwargs: Any) -> str:
    """Dispatch to the right explanation for a result object."""
    if isinstance(obj, VaRResult):
        return explain_var(obj)
    if isinstance(obj, OptimizationResult):
        return explain_optimization(obj)
    if isinstance(obj, DCFResult):
        return explain_dcf(obj, kwargs.get("share_price"))
    if isinstance(obj, PerformanceReport):
        return explain_performance(obj)
    if isinstance(obj, TestResult):
        return explain_test(obj)
    if isinstance(obj, GarchResult):
        return explain_garch(obj)
    if isinstance(obj, RatioValue):
        return explain_ratio(obj.name, obj.value, obj.benchmark)
    raise ValidationError(f"no explanation available for {type(obj).__name__}")
