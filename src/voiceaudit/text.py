"""Text normalisation and matching primitives.

All rule evaluation runs against a *normalised* view of the transcript so that
ASR variation (case, accents, punctuation, contractions) cannot change a verdict.
The original text is kept for evidence so a human reviewer sees what was actually
said.

Normalisation contract (applied to agent and borrower speech only, never to
identifiers):
    * Unicode NFKD, combining marks dropped      ("café"  -> "cafe")
    * lower-cased                                ("OTP"   -> "otp")
    * apostrophes deleted                        ("don't" -> "dont")
    * every other non-alphanumeric -> space      ("4-5-3-2" -> "4 5 3 2")
    * whitespace collapsed and stripped

The apostrophe rule matters: "don't" and "dont" are the same negation cue, and a
lexicon written as "don't" would silently miss the ASR variant that drops the
apostrophe.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = [
    "normalise",
    "phrase_to_regex",
    "Lexicon",
    "digit_runs",
    "spoken_digit_runs",
    "candidate_numbers",
    "luhn_valid",
    "luhn_check_digit",
    "is_negated",
    "snippet",
]

_APOSTROPHES = str.maketrans({"'": None, "\u2019": None, "\u02bc": None})
_WORD = re.compile(r"[0-9a-z|]+")
_SPACES = re.compile(r"\s+")

#: Sentence terminals are replaced by a sentinel *before* punctuation is stripped.
#: If they were merely deleted, "never share your OTP. Now read out the OTP" would
#: normalise to one clause and the prohibition would silence the violation that
#: follows it -- a false negative that no amount of lexicon tuning can recover.
BOUNDARY = "|"
_SENTENCE_TERMINAL = re.compile(r"[.!?;:]+|\u2026")
_NON_ALNUM = re.compile(r"[^0-9a-z|]+")

SPOKEN_DIGITS = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

# Digits separated only by spaces, at least 6 of them: a card number read out
# slowly must be caught as surely as one read in a single breath.
_DIGIT_RUN = re.compile(r"\d(?: ?\d){5,}")

_NEGATION_CUES = (
    "not ",
    "never ",
    "dont ",
    "do not ",
    "no one ",
    "nobody ",
    "without ",
    "avoid ",
    "beware ",
    "cannot ",
    "cant ",
    "wont ",
    "will not ",
    "shouldnt ",
    "must not ",
    "is never ",
    "we will never ",
    "we do not ",
)

#: Clause boundaries.  Deliberately excludes the comma: "For your safety,
#: never share your OTP" must keep its negation, and a comma break would discard
#: it.  Conjunctions are included because "... but you can tell me" genuinely
#: starts a new assertion.
_CLAUSE_BREAKS = (BOUNDARY, " but ", " however ", " although ", " whereas ")

#: A negation cannot reach across a new grammatical subject.  In "if you do not
#: pay we will send people to your house", the "not" modifies *paying*, not the
#: threat -- so the threat is real and must be reported.  Without this rule the
#: conditional phrasing disarms every threat that follows it.
_SUBJECT_RESTARTS = (
    "we ",
    "i ",
    "you ",
    "he ",
    "she ",
    "they ",
    "it ",
    "will ",
    "shall ",
    "there ",
    "your ",
    "our ",
)


def normalise(text: str) -> str:
    """Canonical lowercase form used for every match decision."""
    if not text:
        return ""
    if text.isascii():
        # Fast path: NFKD + combining-mark filtering is a no-op for ASCII, and it
        # is the single most expensive step in normalisation (~40% of the cost of
        # a call).  ASR output is overwhelmingly ASCII.
        lowered = text.lower().translate(_APOSTROPHES)
    else:
        decomposed = unicodedata.normalize("NFKD", text)
        stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
        lowered = stripped.lower().translate(_APOSTROPHES)
    delimited = _SENTENCE_TERMINAL.sub(f" {BOUNDARY} ", lowered)
    spaced = _NON_ALNUM.sub(" ", delimited)
    collapsed = _SPACES.sub(" ", spaced).strip()
    if collapsed.startswith(BOUNDARY + " ") or collapsed.endswith(" " + BOUNDARY):
        tokens = collapsed.split()
        while tokens and tokens[0] == BOUNDARY:
            tokens.pop(0)
        while tokens and tokens[-1] == BOUNDARY:
            tokens.pop()
        collapsed = " ".join(tokens)
    if _SINGLE_LETTER_RUN.search(collapsed) is None:
        return collapsed
    return _collapse_spaced_letters(collapsed)


#: Cheap gate for the letter-collapsing pass: a run of two or more one-letter
#: tokens.  Almost every utterance has none, and the gate costs one regex scan
#: instead of a token list rebuild.
_SINGLE_LETTER_RUN = re.compile(r"(?:^| )[a-z](?: [a-z])+(?= |$)")


def _collapse_spaced_letters(text: str) -> str:
    """Rejoin letter-by-letter spellings: ``"o t p"`` -> ``"otp"``.

    ASR engines frequently render a spelled-out acronym as separate tokens.  A
    lexicon entry for ``otp`` would otherwise miss the most common obfuscation of
    exactly the secret the policy forbids requesting.
    """
    tokens = text.split()
    out: list[str] = []
    run: list[str] = []
    for token in tokens:
        if len(token) == 1 and token.isalpha():
            run.append(token)
            continue
        if run:
            out.append("".join(run) if len(run) >= 2 else run[0])
            run = []
        out.append(token)
    if run:
        out.append("".join(run) if len(run) >= 2 else run[0])
    return " ".join(out)


def phrase_to_regex(phrase: str) -> str:
    """Turn a human-written lexicon entry into a whitespace-tolerant regex.

    ``"share the otp"`` becomes ``share\\s+the\\s+otp`` so that extra filler from
    ASR does not break the match.  Entries prefixed with ``re:`` are treated as
    raw regular expressions for cases the phrase form cannot express.
    """
    phrase = phrase.strip()
    if phrase.startswith("re:"):
        return "(?:" + phrase[3:] + ")"
    tokens = _WORD.findall(normalise(phrase))
    if not tokens:
        raise ValueError(f"lexicon entry has no alphanumeric content: {phrase!r}")
    return r"\s+".join(re.escape(t) for t in tokens)


class Lexicon:
    """A named set of phrases compiled into one alternation.

    One compiled pattern per lexicon (rather than one per phrase) keeps the
    matcher at a single scan of the utterance regardless of how many phrases the
    policy carries -- the reason throughput does not degrade as the rule book
    grows.
    """

    __slots__ = ("name", "labels", "pattern", "anchors")

    def __init__(self, name: str, phrases: list[str]) -> None:
        if not phrases:
            raise ValueError(f"lexicon {name!r} is empty")
        self.name = name
        self.labels = tuple(phrases)
        alternatives = [f"(?P<g{i}>{phrase_to_regex(p)})" for i, p in enumerate(phrases)]
        self.pattern = re.compile("|".join(alternatives))
        self.anchors = self._compute_anchors(phrases)

    @staticmethod
    def _compute_anchors(phrases: list[str]) -> frozenset[str] | None:
        """Pick words that every phrase must contain at least one of.

        Used as an O(1) set-intersection gate before the expensive alternation is
        run: an utterance that shares no anchor word with a lexicon cannot match
        it.  Raw-regex entries get no gate, because extracting a sound anchor from
        an arbitrary pattern is not possible in general and a wrong anchor is a
        silent false negative -- far worse than a slow scan.
        """
        anchors: set[str] = set()
        for phrase in phrases:
            if phrase.strip().startswith("re:"):
                return None
            tokens = [t for t in re.split(r"[^0-9a-z]+", normalise(phrase)) if t]
            if not tokens:
                return None
            if not (set(tokens) & anchors):
                anchors.add(max(tokens, key=len))
        return frozenset(anchors)

    def search(
        self, text: str, tokens: frozenset[str] | None = None
    ) -> list[tuple[str, int, int]]:
        """Return ``[(matched_phrase, start, end), ...]`` in text order."""
        if not text:
            return []
        if tokens is not None and self.anchors is not None:
            if self.anchors.isdisjoint(tokens):
                return []
        hits: list[tuple[str, int, int]] = []
        for match in self.pattern.finditer(text):
            group = match.lastgroup
            index = int(group[1:]) if group else 0
            hits.append((self.labels[index], match.start(), match.end()))
        return hits

    def matches(self, text: str, tokens: frozenset[str] | None = None) -> bool:
        if not text:
            return False
        if tokens is not None and self.anchors is not None:
            if self.anchors.isdisjoint(tokens):
                return False
        return self.pattern.search(text) is not None


def digit_runs(text: str) -> list[str]:
    """Numeric runs of 6+ digits, whitespace separators collapsed."""
    return [m.group().replace(" ", "") for m in _DIGIT_RUN.finditer(text)]


_SPOKEN_DIGIT_WORD = re.compile(r"\b(?:" + "|".join(SPOKEN_DIGITS) + r")\b")


def spoken_digit_runs(text: str) -> list[str]:
    """Runs of 6+ spoken digit words, e.g. "four five three two one ...".

    Only used for card/SSN readback, where a caller spelling out digits is a
    deliberate obfuscation of exactly the data we must never transcribe.
    """
    if _SPOKEN_DIGIT_WORD.search(text) is None:
        return []  # cheap gate: the token walk is otherwise wasted on every line
    tokens = text.split()
    runs: list[str] = []
    current: list[str] = []
    for token in tokens:
        digit = SPOKEN_DIGITS.get(token)
        if digit is None:
            if len(current) >= 6:
                runs.append("".join(current))
            current = []
        else:
            current.append(digit)
    if len(current) >= 6:
        runs.append("".join(current))
    return runs


def candidate_numbers(text: str) -> list[str]:
    """Every digit sequence that could be a card/account number."""
    return digit_runs(text) + spoken_digit_runs(text)


def luhn_valid(digits: str) -> bool:
    """Luhn (mod-10) checksum: filters random numeric references out of card hits."""
    if not digits.isdigit() or not (12 <= len(digits) <= 19):
        return False
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = ord(char) - 48
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def luhn_check_digit(prefix: str) -> str:
    """Compute the check digit that makes ``prefix + digit`` Luhn-valid."""
    for digit in "0123456789":
        if luhn_valid(prefix + digit):
            return digit
    raise AssertionError("unreachable: some digit always satisfies Luhn")


def is_negated(text: str, start: int, window: int = 120) -> bool:
    """True when the match at ``start`` sits inside a negated/prohibitive clause.

    Two scope rules, both of which a naive proximity check gets wrong:

    1. **Clause scope.**  The scan stops at the previous sentence or clause
       boundary, so "Never share your OTP. Now read out the OTP" negates only the
       first hit.  Sentence terminals survive normalisation as :data:`BOUNDARY`,
       precisely so this works after punctuation stripping.
    2. **Subject scope.**  A negation does not reach across a new subject, so
       "if you do not pay we will send people to your house" is a threat, not a
       prohibition.

    Together these are what let the engine pass the ``never_share_otp`` hard
    negative *and* the ``threat`` scenario with one matcher.
    """
    lower_bound = max(0, start - window)
    prefix = text[lower_bound:start]
    for marker in _CLAUSE_BREAKS:
        position = prefix.rfind(marker)
        if position != -1:
            prefix = prefix[position + len(marker) :]

    padded = " " + prefix
    cue_end = -1
    for cue in _NEGATION_CUES:
        position = padded.rfind(cue)
        if position != -1:
            cue_end = max(cue_end, position + len(cue))
    if cue_end == -1:
        return False

    remainder = text[start : start + 14]
    return not remainder.startswith(_SUBJECT_RESTARTS)


def snippet(text: str, limit: int = 180) -> str:
    """Short, single-line evidence string."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "\u2026"
