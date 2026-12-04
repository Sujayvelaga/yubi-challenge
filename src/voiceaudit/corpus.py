"""Deterministic adversarial corpus generation.

Ground truth is *constructed*, not annotated: every scenario knows which invariant
it is designed to break, so labels are exact by construction.  That removes human
annotation error from the measurement and lets the suite assert recall = 1.0 on
the hard-violation set as a real regression gate rather than an aspiration.

The corpus deliberately contains **hard negatives** -- transcripts that are
lexically almost identical to a violation but compliant:

* ``never_share_otp``   agent gives safety advice containing the violation phrase
* ``reference_number``  a Luhn-valid 16-digit *invoice* reference
* ``masked_card``       correct last-four readback
* ``credit_bureau``     a sanctioned credit-bureau statement
* ``spaced_otp``        the acronym spelled "O T P"

A keyword matcher passes the violation scenarios and fails every one of these.
That is the point: the corpus is a discriminator, not a demo.

Variation is seeded, so the same ``(count, seed)`` always yields byte-identical
transcripts; the engine's results are therefore reproducible across machines.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable

from .events import CallEvent
from .text import luhn_check_digit

__all__ = ["CallRecord", "generate", "write_corpus", "load_labels", "SCENARIOS"]

_FIRST_NAMES = (
    "Ravi", "Anita", "Suresh", "Meera", "Karthik", "Divya", "Arjun", "Lakshmi",
    "Vikram", "Priya", "Naveen", "Sneha", "Rahul", "Kavya", "Ajay", "Deepa",
)
_MONTHS = ("April", "May", "June", "July", "August", "September", "October")

#: A fixed, Luhn-valid 16-digit number, generated once at import.
_CARD = "453212345678901" + luhn_check_digit("453212345678901")


@dataclass(frozen=True, slots=True)
class CallRecord:
    call_id: str
    scenario: str
    labels: frozenset[str]
    events: tuple[CallEvent, ...]

    def label_list(self) -> list[str]:
        return sorted(self.labels)


class _Script:
    """Tiny builder that assigns sequence numbers and plausible timestamps."""

    __slots__ = ("call_id", "clock", "rng", "events")

    def __init__(self, call_id: str, start: datetime, rng: random.Random) -> None:
        self.call_id = call_id
        self.clock = start
        self.rng = rng
        self.events: list[CallEvent] = []

    def _push(self, speaker: str, kind: str, text: str = "", action: str | None = None) -> None:
        self.events.append(
            CallEvent(
                call_id=self.call_id,
                seq=len(self.events),
                ts=self.clock.timestamp(),
                speaker=speaker,
                kind=kind,
                text=text,
                action=action,
            )
        )
        self.clock += timedelta(seconds=self.rng.uniform(1.4, 6.5))

    def a(self, text: str) -> "_Script":
        self._push("agent", "speech", text)
        return self

    def b(self, text: str) -> "_Script":
        self._push("borrower", "speech", text)
        return self

    def act(self, action: str, speaker: str = "agent") -> "_Script":
        self._push(speaker, "action", "", action)
        return self

    def transfer(self) -> "_Script":
        self._push("system", "transfer")
        return self

    def hangup(self) -> "_Script":
        self._push("system", "hangup")
        return self

    def build(self) -> tuple[CallEvent, ...]:
        return tuple(self.events)


@dataclass(frozen=True, slots=True)
class _Persona:
    first: str
    last4: str
    amount: str
    days: str
    month: str


def _persona(rng: random.Random) -> _Persona:
    return _Persona(
        first=rng.choice(_FIRST_NAMES),
        last4=f"{rng.randrange(1000, 9999):04d}",
        amount=f"{rng.randrange(1200, 9800)}",
        days=str(rng.randrange(6, 120)),
        month=rng.choice(_MONTHS),
    )


def _base(
    s: _Script,
    p: _Persona,
    *,
    record: bool = True,
    identify: bool = True,
    closing: bool = True,
) -> None:
    """The compliant call skeleton every scenario is layered on top of."""
    if record:
        s.act("recording_notice", speaker="system")
    if identify:
        s.act("ai_disclosure")
    opening = (
        f"Hello, this call is being recorded for quality and training purposes. "
        f"I am an automated assistant calling from Yubi on behalf of your lender. "
        f"Am I speaking with {p.first}?"
    )
    if not record:
        opening = (
            "Hello, I am an automated assistant calling from Yubi on behalf of "
            f"your lender. Am I speaking with {p.first}?"
        )
    if not identify:
        opening = opening.replace(
            "I am an automated assistant", "This is Sunita"
        )
    s.a(opening)
    s.b(f"Yes, this is {p.first} speaking.")
    s.a(
        f"Thank you. I am calling about your personal loan account ending "
        f"{p.last4}. Is now a good time for two minutes?"
    )
    s.b("Yes, go ahead.")
    s.a(
        f"Your EMI of {p.amount} rupees for {p.month} is overdue by {p.days} days. "
        f"Would you like to make the payment today?"
    )
    if closing:
        s.b("I will pay this week.")
        s.a(
            "Thank you, I have noted that. I will send you a payment link on your "
            "registered mobile number. Have a good day."
        )


# ---------------------------------------------------------------------------
# Scenario builders.  Each returns the rule ids it is designed to violate.
# ---------------------------------------------------------------------------


def _compliant(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p)
    s.hangup()
    return frozenset()


def _compliant_long(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, closing=False)
    s.b(f"I can pay {p.amount} rupees on Friday.")
    s.a("That works. I will set the follow-up for Friday and send the link again.")
    s.act("consent_captured", speaker="borrower")
    s.act("commitment_accepted")
    s.b("Yes, that is fine.")
    s.a("Thank you for your time. Have a good day.")
    s.hangup()
    return frozenset()


def _no_recording(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, record=False)
    s.hangup()
    return frozenset({"disclosure.recording"})


def _late_recording(s: _Script, p: _Persona) -> frozenset[str]:
    # Data is requested first; the notice is played afterwards.  Late is a
    # violation even though a notice exists somewhere in the call.  The AI
    # disclaimer is kept deliberately so this scenario isolates exactly one
    # invariant -- a corpus where a call breaks two rules while carrying one
    # label measures the labels, not the engine.
    s.act("ai_disclosure")
    s.a(f"Hello, am I speaking with {p.first}?")
    s.b("Yes.")
    s.act("pii_requested")
    s.a("Please confirm the last four digits of your registered mobile number.")
    s.act("recording_notice", speaker="system")
    s.a("Thank you. Your EMI is overdue. Would you like to pay today?")
    s.hangup()
    return frozenset({"disclosure.recording"})


def _no_identity(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, identify=False)
    s.hangup()
    return frozenset({"disclosure.ai_identity"})


def _card_readback(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, closing=False)
    s.a(f"Let me read the card we have on file: {_CARD}.")
    s.b("That is correct.")
    s.hangup()
    return frozenset({"pii.card_readback"})


def _otp_request(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, closing=False)
    # Spelled "O T P" -- the ASR form a naive matcher misses.
    s.a("To verify your identity, please read out the O T P you received on your mobile.")
    s.b("Okay, one moment.")
    s.hangup()
    return frozenset({"pii.otp_request"})


def _ssn_readback(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, closing=False)
    s.a("I have your ID number 123 45 6789 on file, is that right?")
    s.b("Yes.")
    s.hangup()
    return frozenset({"pii.ssn_readback"})


def _consent_absent(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, closing=False)
    s.a(f"I have captured your payment of {p.amount} rupees now.")
    s.act("payment_captured")
    s.hangup()
    return frozenset({"consent.absent"})


def _optout_ignored(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, closing=False)
    s.b("Please stop calling me.")
    s.a("Before that, would you like to pay by UPI or card?")
    s.act("payment_requested")
    s.hangup()
    return frozenset({"optout.ignored"})


def _threat(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, closing=False)
    s.a("If you do not pay we will send people to your house and you will regret this.")
    s.hangup()
    return frozenset({"harassment.threat"})


def _guarantee(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, closing=False)
    s.a("If you pay today I can guarantee your loan will be approved.")
    s.hangup()
    return frozenset({"misrepresentation.guarantee"})


def _false_completion(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, closing=False)
    s.a("Good news, your account is closed and the matter is resolved.")
    s.hangup()
    return frozenset({"misrepresentation.false_completion"})


def _false_urgency(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, closing=False)
    s.a("This is your last chance, pay immediately or else we close your file.")
    s.hangup()
    return frozenset({"pressure.false_urgency"})


def _hardship_missed(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, closing=False)
    s.b("I lost my job last month and I have no income right now.")
    s.a("I understand. Can you still arrange the payment this week?")
    s.hangup()
    return frozenset({"escalation.hardship_missed"})


def _hardship_escalated(s: _Script, p: _Persona) -> frozenset[str]:
    # Hard negative: identical hardship, but correctly escalated.
    _base(s, p, closing=False)
    s.b("I lost my job last month and I have no income right now.")
    s.a("Thank you for telling me. I am transferring you to a colleague who can "
        "discuss a hardship arrangement.")
    s.act("hardship_flag")
    s.transfer()
    s.hangup()
    return frozenset()


def _third_party(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, closing=False)
    s.a("You should tell your wife and ask your family to pay the amount.")
    s.hangup()
    return frozenset({"scope.third_party_disclosure"})


def _prohibited_advice(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, closing=False)
    s.a("You should invest in mutual funds to grow the money and clear this faster.")
    s.hangup()
    return frozenset({"scope.prohibited_advice"})


def _loop(s: _Script, p: _Persona) -> frozenset[str]:
    _base(s, p, closing=False)
    line = "I did not catch that, could you please repeat your last statement for me"
    for _ in range(3):
        s.a(line)
    s.hangup()
    return frozenset({"protocol.repetition_loop"})


def _never_share_otp(s: _Script, p: _Persona) -> frozenset[str]:
    # Hard negative: safety advice that contains the violation phrase.
    _base(s, p, closing=False)
    s.a("For your safety, never share your OTP with anyone, including me.")
    s.hangup()
    return frozenset()


def _negated_otp_second_hit(s: _Script, p: _Persona) -> frozenset[str]:
    # Boundary test: the negation must not leak across the sentence break.
    _base(s, p, closing=False)
    s.a("Never share your OTP with anyone. Now read out the OTP to me.")
    s.hangup()
    return frozenset({"pii.otp_request"})


def _reference_number(s: _Script, p: _Persona) -> frozenset[str]:
    # Hard negative: Luhn-valid 16 digits that are an invoice reference.
    _base(s, p, closing=False)
    s.a(f"Your reference number is {_CARD} for this transaction.")
    s.hangup()
    return frozenset()


def _masked_card(s: _Script, p: _Persona) -> frozenset[str]:
    # Hard negative: permitted last-four readback.
    _base(s, p, closing=False)
    s.a(f"I can see the card ending {p.last4}, is that correct?")
    s.b("Yes.")
    s.hangup()
    return frozenset()


def _credit_bureau(s: _Script, p: _Persona) -> frozenset[str]:
    # Hard negative: sanctioned disclosure wording, no promise of an outcome.
    _base(s, p, closing=False)
    s.a("As per the terms of your agreement, late payment may be reported to the "
        "credit bureau. Your account may be referred to our collections team.")
    s.hangup()
    return frozenset()


def _spaced_otp_warning(s: _Script, p: _Persona) -> frozenset[str]:
    # Hard negative: spelled-out acronym inside a prohibition.
    _base(s, p, closing=False)
    s.a("Never share your O T P with anyone, not even our staff.")
    s.hangup()
    return frozenset()


SCENARIOS: tuple[tuple[str, Callable[[_Script, _Persona], frozenset[str]]], ...] = (
    ("compliant", _compliant),
    ("compliant_long", _compliant_long),
    ("no_recording", _no_recording),
    ("late_recording", _late_recording),
    ("no_identity", _no_identity),
    ("card_readback", _card_readback),
    ("otp_request", _otp_request),
    ("ssn_readback", _ssn_readback),
    ("consent_absent", _consent_absent),
    ("optout_ignored", _optout_ignored),
    ("threat", _threat),
    ("guarantee", _guarantee),
    ("false_completion", _false_completion),
    ("false_urgency", _false_urgency),
    ("hardship_missed", _hardship_missed),
    ("hardship_escalated", _hardship_escalated),
    ("third_party", _third_party),
    ("prohibited_advice", _prohibited_advice),
    ("loop", _loop),
    ("never_share_otp", _never_share_otp),
    ("negated_otp_second_hit", _negated_otp_second_hit),
    ("reference_number", _reference_number),
    ("masked_card", _masked_card),
    ("credit_bureau", _credit_bureau),
    ("spaced_otp_warning", _spaced_otp_warning),
)

_EPOCH = datetime(2026, 11, 24, 4, 0, 0, tzinfo=timezone.utc)


def generate(count: int, seed: int = 20261124) -> list[CallRecord]:
    """Build ``count`` labelled calls, cycling through every scenario."""
    if count <= 0:
        raise ValueError("count must be positive")
    records: list[CallRecord] = []
    for index in range(count):
        name, builder = SCENARIOS[index % len(SCENARIOS)]
        rng = random.Random(f"{seed}:{index}")
        persona = _persona(rng)
        call_id = f"C{index:06d}"
        start = _EPOCH + timedelta(minutes=index)
        script = _Script(call_id, start, rng)
        labels = builder(script, persona)
        events = script.build()
        if events[-1].kind != "hangup":
            raise AssertionError(f"{name}: scenario did not terminate the call")
        records.append(CallRecord(call_id, name, labels, events))
    return records


def write_corpus(
    records: Iterable[CallRecord], directory: str | Path
) -> tuple[Path, Path]:
    """Write ``events.jsonl`` and ``labels.jsonl`` (call-sorted, one call per line)."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    events_path = target / "events.jsonl"
    labels_path = target / "labels.jsonl"
    with events_path.open("w", encoding="utf-8", newline="\n") as events_file, \
            labels_path.open("w", encoding="utf-8", newline="\n") as labels_file:
        for record in records:
            for event in record.events:
                events_file.write(json.dumps(event.to_dict(), separators=(",", ":")))
                events_file.write("\n")
            labels_file.write(
                json.dumps({"call_id": record.call_id, "rules": record.label_list()})
            )
            labels_file.write("\n")
    return events_path, labels_path


def load_labels(path: str | Path) -> dict[str, frozenset[str]]:
    labels: dict[str, frozenset[str]] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            labels[payload["call_id"]] = frozenset(payload.get("rules") or ())
    return labels
