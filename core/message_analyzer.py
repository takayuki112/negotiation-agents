"""
NLP-based message analysis for incoming counterparty communications.

Uses TextBlob for sentiment analysis and custom pattern matching for
negotiation-specific signal extraction (threats, deadlines, concessions,
acceptance/rejection, numerical offers).
"""

from __future__ import annotations

import re
from typing import Any

from textblob import TextBlob

from app.models.counterparty import MessageAnalysisResult
from config import settings


def analyze_message(
    message_text: str,
    issue_names: list[str] | None = None,
    previous_values: dict[str, float] | None = None,
) -> MessageAnalysisResult:
    """
    Perform full NLP analysis on a counterparty's message.

    Extracts:
    - Sentiment and subjectivity
    - Threats, deadlines, acceptance/rejection signals
    - Numerical values that may represent offers
    - Concession indicators
    - Primary intent classification
    """
    text_lower = message_text.lower()
    cfg = settings.message_analysis

    # ── Sentiment analysis via TextBlob ──
    blob = TextBlob(message_text)
    sentiment_score = blob.sentiment.polarity  # -1 to 1
    subjectivity = blob.sentiment.subjectivity  # 0 to 1

    # ── Keyword matching ──
    matched_threats = [kw for kw in cfg.threat_keywords if kw in text_lower]
    matched_urgency = [kw for kw in cfg.urgency_keywords if kw in text_lower]
    matched_positive = [kw for kw in cfg.positive_signals if kw in text_lower]
    matched_concession = [kw for kw in cfg.concession_indicators if kw in text_lower]

    # ── Threat detection ──
    contains_threat = len(matched_threats) > 0
    threat_severity = min(1.0, len(matched_threats) * 0.25)
    # Boost severity for strong language
    strong_threats = {"final offer", "take it or leave it", "non-negotiable", "terminate", "legal"}
    if any(t in text_lower for t in strong_threats):
        threat_severity = min(1.0, threat_severity + 0.3)

    # ── Deadline detection ──
    contains_deadline = len(matched_urgency) > 0
    deadline_urgency = min(1.0, len(matched_urgency) * 0.3)
    # Look for specific date/time mentions
    date_patterns = [
        r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+\d{1,2}\b",
        r"\bby (?:end of |close of )?(?:day|week|month|quarter|year)\b",
        r"\bwithin \d+ (?:day|hour|week)s?\b",
    ]
    for pattern in date_patterns:
        if re.search(pattern, text_lower):
            deadline_urgency = min(1.0, deadline_urgency + 0.2)
            contains_deadline = True

    # ── Concession detection ──
    contains_concession = len(matched_concession) > 0
    concession_magnitude = 0.0

    # ── Acceptance detection ──
    acceptance_phrases = [
        r"\bwe accept\b",
        r"\bagreed\b",
        r"\bdeal\b",
        r"\blet'?s proceed\b",
        r"\bwe'?ll take it\b",
        r"\bsounds good\b",
        r"\bworks for (?:us|me)\b",
        r"\bwe can agree\b",
        r"\baccept (?:your|the|this) (?:offer|proposal|terms)\b",
    ]
    contains_acceptance = any(re.search(p, text_lower) for p in acceptance_phrases)

    # ── Rejection detection ──
    rejection_phrases = [
        r"\bwe (?:can'?t|cannot|won'?t|will not) accept\b",
        r"\bunacceptable\b",
        r"\bno deal\b",
        r"\bnot acceptable\b",
        r"\breject\b",
        r"\binsufficient\b",
        r"\btoo (?:high|low|much|little)\b",
        r"\bfar from\b",
        r"\bnot (?:even )?close\b",
    ]
    contains_rejection = any(re.search(p, text_lower) for p in rejection_phrases)

    # ── Alternative / BATNA mentions ──
    alternative_patterns = [
        r"\balternative\b",
        r"\bcompetitor\b",
        r"\bother (?:vendor|provider|option|supplier)s?\b",
        r"\blooking (?:at|into) other\b",
        r"\belsewhere\b",
        r"\bwe have (?:other )?options\b",
    ]
    mentions_alternatives = any(re.search(p, text_lower) for p in alternative_patterns)

    # ── Authority mentions ──
    authority_patterns = [
        r"\bcheck with (?:my |our )?(?:manager|boss|team|leadership|cfo|ceo)\b",
        r"\bneed (?:internal )?approval\b",
        r"\bescalate (?:this )?internally\b",
        r"\bdecision maker\b",
        r"\bget back to you\b",
        r"\bneed to (?:discuss|review)\b",
    ]
    mentions_authority = any(re.search(p, text_lower) for p in authority_patterns)

    # ── Number extraction ──
    detected_numbers = _extract_numbers(message_text)

    # ── Offer value extraction ──
    extracted_values = {}
    has_explicit_offer = False

    if issue_names:
        extracted_values, has_explicit_offer = _extract_offer_values(
            message_text, text_lower, issue_names, detected_numbers
        )

    # Estimate concession magnitude from previous values
    if has_explicit_offer and previous_values:
        concession_magnitude = _estimate_concession_magnitude(
            extracted_values, previous_values
        )
        if concession_magnitude > 0.01:
            contains_concession = True

    # ── Key phrase extraction ──
    key_phrases = _extract_key_phrases(blob)

    # ── Intent classification ──
    primary_intent = _classify_intent(
        contains_acceptance=contains_acceptance,
        contains_rejection=contains_rejection,
        has_explicit_offer=has_explicit_offer,
        contains_concession=contains_concession,
        contains_threat=contains_threat,
        contains_deadline=contains_deadline,
        mentions_authority=mentions_authority,
    )

    return MessageAnalysisResult(
        extracted_values=extracted_values,
        has_explicit_offer=has_explicit_offer,
        sentiment_score=sentiment_score,
        subjectivity=subjectivity,
        contains_threat=contains_threat,
        threat_severity=threat_severity,
        contains_deadline=contains_deadline,
        deadline_urgency=deadline_urgency,
        contains_concession=contains_concession,
        concession_magnitude=concession_magnitude,
        contains_acceptance=contains_acceptance,
        contains_rejection=contains_rejection,
        mentions_alternatives=mentions_alternatives,
        mentions_authority=mentions_authority,
        primary_intent=primary_intent,
        matched_threat_keywords=matched_threats,
        matched_urgency_keywords=matched_urgency,
        matched_positive_keywords=matched_positive,
        matched_concession_keywords=matched_concession,
        key_phrases=key_phrases,
        detected_numbers=detected_numbers,
    )


def _extract_numbers(text: str) -> list[float]:
    """Extract all numerical values from text, handling currency and percentage formats."""
    numbers = []

    # Currency patterns: $50,000 or $50K or 50,000 USD
    currency_pattern = r"\$\s?([\d,]+(?:\.\d+)?)\s*[kKmMbB]?"
    for match in re.finditer(currency_pattern, text):
        num_str = match.group(1).replace(",", "")
        multiplier = 1.0
        full_match = match.group(0).upper()
        if "K" in full_match:
            multiplier = 1_000
        elif "M" in full_match:
            multiplier = 1_000_000
        elif "B" in full_match:
            multiplier = 1_000_000_000
        try:
            numbers.append(float(num_str) * multiplier)
        except ValueError:
            pass

    # Plain numbers with optional commas
    plain_pattern = r"(?<!\$)\b([\d,]+(?:\.\d+)?)\b"
    for match in re.finditer(plain_pattern, text):
        num_str = match.group(1).replace(",", "")
        try:
            val = float(num_str)
            # Filter out things that are clearly not offer values
            # (years, small integers used for enumeration, etc.)
            if val not in numbers and val > 0:
                numbers.append(val)
        except ValueError:
            pass

    # Percentage patterns
    pct_pattern = r"(\d+(?:\.\d+)?)\s*%"
    for match in re.finditer(pct_pattern, text):
        try:
            numbers.append(float(match.group(1)))
        except ValueError:
            pass

    return numbers


def _extract_numbers_with_positions(text: str) -> list[tuple[float, int]]:
    """Extract numbers with their character positions in the text."""
    results: list[tuple[float, int]] = []

    # Currency patterns
    currency_pattern = r"\$\s?([\d,]+(?:\.\d+)?)\s*[kKmMbB]?"
    for match in re.finditer(currency_pattern, text):
        num_str = match.group(1).replace(",", "")
        multiplier = 1.0
        full_match = match.group(0).upper()
        if "K" in full_match:
            multiplier = 1_000
        elif "M" in full_match:
            multiplier = 1_000_000
        elif "B" in full_match:
            multiplier = 1_000_000_000
        try:
            results.append((float(num_str) * multiplier, match.start()))
        except ValueError:
            pass

    # Plain numbers (only if not already captured as currency)
    currency_positions = {r[1] for r in results}
    plain_pattern = r"(?<!\$)\b(\d[\d,]*(?:\.\d+)?)\b"
    for match in re.finditer(plain_pattern, text):
        if match.start() in currency_positions or match.start() - 1 in currency_positions:
            continue
        # Skip if this number is part of a currency match (i.e., preceded by $)
        before = text[max(0, match.start() - 2):match.start()].strip()
        if before.endswith("$"):
            continue
        num_str = match.group(1).replace(",", "")
        try:
            val = float(num_str)
            if val > 0:
                results.append((val, match.start()))
        except ValueError:
            pass

    return results


def _extract_offer_values(
    text: str,
    text_lower: str,
    issue_names: list[str],
    detected_numbers: list[float],
) -> tuple[dict[str, float], bool]:
    """
    Attempt to map detected numbers to negotiation issues.

    Uses proximity heuristics: finds the closest number to each issue keyword
    mention, considering character distance. Each number can only be assigned
    to one issue (closest match wins).
    """
    values: dict[str, float] = {}
    has_offer = False

    # Get all numbers with positions
    numbers_with_pos = _extract_numbers_with_positions(text)
    if not numbers_with_pos:
        return values, has_offer

    # Track which numbers have been claimed
    claimed_numbers: set[int] = set()

    # For each issue, find the closest number to any of its keyword variants
    issue_candidates: list[tuple[str, float, int]] = []  # (issue_name, number, distance)

    for issue_name in issue_names:
        variants = _issue_name_variants(issue_name)
        best_distance = float("inf")
        best_number = None
        best_num_idx = -1

        for variant in variants:
            # Find all occurrences of this variant
            start = 0
            while True:
                pos = text_lower.find(variant, start)
                if pos == -1:
                    break
                keyword_center = pos + len(variant) // 2

                # Find closest number to this keyword occurrence
                for idx, (num_val, num_pos) in enumerate(numbers_with_pos):
                    dist = abs(num_pos - keyword_center)
                    if dist < best_distance:
                        best_distance = dist
                        best_number = num_val
                        best_num_idx = idx

                start = pos + 1

        if best_number is not None:
            issue_candidates.append((issue_name, best_number, best_num_idx))

    # Sort by distance (closest first) and assign, preventing double-claims
    # Use a greedy approach: for each number index, assign to the closest issue
    # First, group by number index to handle conflicts
    from collections import defaultdict
    by_num_idx: dict[int, list[tuple[str, float]]] = defaultdict(list)
    issue_to_best: dict[str, tuple[float, int, float]] = {}  # issue -> (number, idx, dist)

    for issue_name, number, num_idx in issue_candidates:
        # Recompute actual distance for this assignment
        variants = _issue_name_variants(issue_name)
        min_dist = float("inf")
        for variant in variants:
            pos = text_lower.find(variant)
            if pos != -1:
                d = abs(numbers_with_pos[num_idx][1] - pos)
                min_dist = min(min_dist, d)

        if issue_name not in issue_to_best or min_dist < issue_to_best[issue_name][2]:
            issue_to_best[issue_name] = (number, num_idx, min_dist)

    # Resolve conflicts: if two issues want the same number, give it to the closer one
    assigned_indices: set[int] = set()
    # Sort issues by their best distance
    sorted_issues = sorted(issue_to_best.items(), key=lambda x: x[1][2])

    for issue_name, (number, num_idx, dist) in sorted_issues:
        if num_idx not in assigned_indices:
            values[issue_name] = number
            assigned_indices.add(num_idx)
            has_offer = True

    # For issues that didn't get a number (all nearby numbers were claimed),
    # try the next-closest unclaimed number
    for issue_name in issue_names:
        if issue_name in values:
            continue
        variants = _issue_name_variants(issue_name)
        best_dist = float("inf")
        best_num = None
        best_idx = -1
        for variant in variants:
            pos = text_lower.find(variant)
            if pos == -1:
                continue
            for idx, (num_val, num_pos) in enumerate(numbers_with_pos):
                if idx in assigned_indices:
                    continue
                d = abs(num_pos - pos)
                if d < best_dist:
                    best_dist = d
                    best_num = num_val
                    best_idx = idx
        if best_num is not None:
            values[issue_name] = best_num
            assigned_indices.add(best_idx)
            has_offer = True

    # Fallback for single-issue case
    if not values and len(issue_names) == 1 and detected_numbers:
        values[issue_names[0]] = max(detected_numbers)
        has_offer = True

    return values, has_offer


def _issue_name_variants(issue_name: str) -> list[str]:
    """Generate search variants for an issue name."""
    variants = [issue_name.lower()]

    # Convert snake_case to words
    words = issue_name.lower().replace("_", " ")
    variants.append(words)

    # Common abbreviations
    abbrev_map = {
        "price": ["cost", "rate", "fee", "amount", "pricing"],
        "term": ["length", "duration", "period", "contract"],
        "months": ["month", "mo"],
        "annual": ["yearly", "per year", "/year", "per annum"],
        "seats": ["licenses", "users", "seats"],
        "support": ["sla", "service level", "tier"],
        "discount": ["reduction", "off", "savings"],
    }
    for word in issue_name.lower().split("_"):
        if word in abbrev_map:
            variants.extend(abbrev_map[word])

    return variants


def _estimate_concession_magnitude(
    new_values: dict[str, float],
    previous_values: dict[str, float],
) -> float:
    """
    Estimate the magnitude of a concession by comparing new offer to previous.

    Returns a fraction in [0, 1] representing how much of the gap was closed.
    """
    if not new_values or not previous_values:
        return 0.0

    total_movement = 0.0
    total_gap = 0.0
    count = 0

    for key in new_values:
        if key in previous_values:
            movement = abs(new_values[key] - previous_values[key])
            gap = abs(previous_values[key])  # Use previous as reference
            total_movement += movement
            total_gap += max(gap, 1.0)  # Avoid division by zero
            count += 1

    if count == 0 or total_gap == 0:
        return 0.0

    return min(1.0, total_movement / total_gap)


def _extract_key_phrases(blob: TextBlob) -> list[str]:
    """Extract meaningful noun phrases from the text."""
    phrases = []
    try:
        for np in blob.noun_phrases:
            # Filter out very short or very common phrases
            if len(np) > 3 and np not in {"this", "that", "these", "those"}:
                phrases.append(np)
    except Exception:
        pass
    return phrases[:10]  # Limit to top 10


def _classify_intent(
    contains_acceptance: bool,
    contains_rejection: bool,
    has_explicit_offer: bool,
    contains_concession: bool,
    contains_threat: bool,
    contains_deadline: bool,
    mentions_authority: bool,
) -> str:
    """Classify the primary intent of the message."""
    if contains_acceptance:
        return "accept"
    if contains_rejection and not has_explicit_offer:
        return "reject"
    if has_explicit_offer and contains_concession:
        return "concede"
    if has_explicit_offer:
        return "counter"
    if contains_threat:
        return "threaten"
    if mentions_authority:
        return "delay"
    if contains_deadline:
        return "pressure"
    return "inquire"
