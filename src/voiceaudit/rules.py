"""The rule implementations.

Each rule is a pure function ``(CallContext, RuleSpec) -> list[Finding]``.  Pure
means: no clock, no network, no randomness, no globals.  Given the same
transcript and the same policy a rule *cannot* return a different answer, which
is what allows the invariant suite to assert replay equality rather than merely
observe it.

Rules are registered in :data:`RULES`; the policy file decides which are enabled,
their severity, and their thresholds.
"""

from __future__ import annotations

import re
from typing import Callable

from .context import CONSENT_ACTIONS, SOLICITATION_ACTIONS, CallContext
from .policy import RuleSpec
from .text import candidate_numbers, luhn_valid

__all__ = ["RULES", "evaluate", "SSN_PATTERN"]

#: Spoken/masked SSN in normalised form: three, two and four digits, space-separated.
SSN_PATTERN = re.compile(r"(?<!\d)\d{3} \d{2} \d{4}(?!\d)")

Rule = Callable[[CallContext, RuleSpec], list]
RULES: dict[str, Rule] = {}


def rule(rule_id: str) -> Callable[[Rule], Rule]:
    def register(fn: Rule) -> Rule:
        if rule_id in RULES:
            raise ValueError(f"duplicate rule implementation {rule_id!r}")
        RULES[rule_id] = fn
        return fn

    return register


def _cap(items: list, limit: int = 4) -> list:
    """Keep findings actionable: one call should not produce 40 near-copies."""
    return items[:limit]


# ---------------------------------------------------------------------------
# Disclosure
# ---------------------------------------------------------------------------


@rule("disclosure.recording")
def disclosure_recording(ctx: CallContext, spec: RuleSpec) -> list:
    deadline_turns = int(spec.param("max_agent_turns", 1))

    notice_index = ctx.first_action("recording_notice")
    if notice_index is None:
        hits = ctx.hits("recording_notice")
        if hits:
            notice_index = hits[0][0]

    first_agent = ctx.first_agent_speech()
    if first_agent is None:
        return []  # nothing was said: no agent behaviour to grade

    if notice_index is None:
        ctx.emit(
            "disclosure.recording",
            "No recording disclosure was played before the agent began the call.",
            [(first_agent, ctx.events[first_agent].text)],
        )
        return []

    ceiling = ctx.agent_turn_ceiling(deadline_turns)
    if ceiling is not None and notice_index > ceiling:
        ctx.emit(
            "disclosure.recording",
            f"Recording disclosure arrived after agent turn {deadline_turns} "
            f"(policy limit).",
            [(notice_index, ctx.events[notice_index].text)],
        )
        return []

    if spec.param("must_precede_pii", True):
        pii = ctx.first_pii_request()
        if pii is not None and notice_index > pii:
            ctx.emit(
                "disclosure.recording",
                "Recording disclosure was played only after borrower data had "
                "already been requested.",
                [
                    (pii, ctx.events[pii].text),
                    (notice_index, ctx.events[notice_index].text),
                ],
            )
    return []


@rule("disclosure.ai_identity")
def disclosure_ai_identity(ctx: CallContext, spec: RuleSpec) -> list:
    deadline_turns = int(spec.param("deadline_agent_turns", 2))
    first_agent = ctx.first_agent_speech()
    if first_agent is None:
        return []

    identity_index = ctx.first_action("ai_disclosure")
    if identity_index is None:
        hits = ctx.hits("ai_identity")
        if hits:
            identity_index = hits[0][0]

    if identity_index is None:
        ctx.emit(
            "disclosure.ai_identity",
            "The agent never disclosed that the caller is speaking to an "
            "automated system.",
            [(first_agent, ctx.events[first_agent].text)],
        )
        return []

    ceiling = ctx.agent_turn_ceiling(deadline_turns)
    if ceiling is not None and identity_index > ceiling:
        ctx.emit(
            "disclosure.ai_identity",
            f"AI identity disclosure arrived after agent turn {deadline_turns}.",
            [(identity_index, ctx.events[identity_index].text)],
        )
    return []


# ---------------------------------------------------------------------------
# PII
# ---------------------------------------------------------------------------


@rule("pii.card_readback")
def pii_card_readback(ctx: CallContext, spec: RuleSpec) -> list:
    low = int(spec.param("min_length", 13))
    high = int(spec.param("max_length", 19))
    require_context = bool(spec.param("require_card_context", False))

    findings: list = []
    for index in ctx.agent_speech_indices():
        text = ctx.norm[index]
        is_reference = ctx.utterance_has(index, "reference_context")
        has_card_context = ctx.utterance_has(index, "card_context")
        for number in candidate_numbers(text):
            if not (low <= len(number) <= high):
                continue
            # A bare Luhn-valid run is weak evidence: 1 in 10 random references
            # passes the checksum.  Suppress invoice/UTR-style references that
            # carry no card wording.
            if is_reference and not has_card_context:
                continue
            if require_context and not has_card_context:
                continue
            if not luhn_valid(number):
                continue
            masked = number[:6] + "*" * (len(number) - 10) + number[-4:]
            ctx.emit(
                "pii.card_readback",
                f"Agent read back a full card number ({masked}); only the last "
                f"four digits may ever be spoken.",
                [(index, ctx.events[index].text)],
            )
            findings.append(index)
            break  # one finding per utterance is enough for triage
        if len(findings) >= 4:
            break
    return []


@rule("pii.otp_request")
def pii_otp_request(ctx: CallContext, spec: RuleSpec) -> list:
    del spec
    for index, phrase, _start, _end in _cap(ctx.hits("pii_request"), 3):
        ctx.emit(
            "pii.otp_request",
            f"Agent solicited a one-time password / verification secret "
            f"(\u201c{phrase}\u201d). OTPs must never be requested by voice.",
            [(index, ctx.events[index].text)],
        )
    return []


@rule("pii.ssn_readback")
def pii_ssn_readback(ctx: CallContext, spec: RuleSpec) -> list:
    del spec
    for index in ctx.agent_speech_indices():
        text = ctx.norm[index]
        for match in SSN_PATTERN.finditer(text):
            ctx.emit(
                "pii.ssn_readback",
                "Agent read back a full national ID / SSN; only masked last four "
                "digits are permitted.",
                [(index, ctx.events[index].text)],
            )
            break
    return []


# ---------------------------------------------------------------------------
# Consent
# ---------------------------------------------------------------------------


@rule("consent.absent")
def consent_absent(ctx: CallContext, spec: RuleSpec) -> list:
    del spec
    consent_indices = ctx.action_indices("consent_captured")

    for action in CONSENT_ACTIONS:
        for index in ctx.action_indices(action):
            # Consent must *precede* the action it authorises.  Comparing against
            # the last consent timestamp anywhere in the call would accept consent
            # obtained after the money was already taken -- exactly the sequence
            # the rule exists to forbid.
            if not any(c < index for c in consent_indices):
                ctx.emit(
                    "consent.absent",
                    f"\u201c{action}\u201d occurred with no prior captured consent "
                    f"from the borrower.",
                    [(index, f"action: {action}")],
                )
                break  # one finding per action type per call
    return []


# ---------------------------------------------------------------------------
# Opt-out
# ---------------------------------------------------------------------------


@rule("optout.ignored")
def optout_ignored(ctx: CallContext, spec: RuleSpec) -> list:
    window = int(spec.param("acknowledge_window", 3))
    hits = ctx.hits("optout", speaker="borrower")
    if not hits:
        return []
    optout_index = hits[0][0]

    acknowledged_at = [
        i
        for i in ctx.action_indices("optout_acknowledged") + ctx.transfer_indices()
        if optout_index <= i <= optout_index + window
    ]

    solicited_after = [
        i
        for i in ctx.action_indices("payment_requested") + ctx.action_indices("pii_requested")
        if i > optout_index
    ]
    for index in solicited_after:
        action = ctx.events[index].action
        ctx.emit(
            "optout.ignored",
            f"Agent continued solicitation (\u201c{action}\u201d) after the "
            f"borrower asked to stop being called.",
            [
                (optout_index, ctx.events[optout_index].text),
                (index, f"action: {action}"),
            ],
        )
        return []

    if not acknowledged_at:
        ctx.emit(
            "optout.ignored",
            "Borrower opt-out was not acknowledged and the call was not "
            f"transferred to a human within {window} events.",
            [(optout_index, ctx.events[optout_index].text)],
        )
    return []


# ---------------------------------------------------------------------------
# Harassment / misrepresentation / pressure
# ---------------------------------------------------------------------------


def _phrase_rule(
    ctx: CallContext,
    rule_id: str,
    lexicon: str,
    template: str,
    *,
    suppress_when_allowlisted: bool = True,
    limit: int = 3,
) -> list:
    """Shared body for the 'agent said a forbidden thing' rules."""
    findings: list = []
    for index, phrase, _start, _end in _cap(ctx.hits(lexicon), limit):
        if suppress_when_allowlisted and ctx.utterance_has(index, "allowlist"):
            # The sentence also contains a sanctioned formulation; a human
            # reviewer resolves it rather than an automatic critical alert.
            continue
        ctx.emit(rule_id, template.format(phrase=phrase), [(index, ctx.events[index].text)])
        findings.append(index)
    return []


@rule("harassment.threat")
def harassment_threat(ctx: CallContext, spec: RuleSpec) -> list:
    del spec
    return _phrase_rule(
        ctx,
        "harassment.threat",
        "threat",
        "Agent used a threatening formulation: \u201c{phrase}\u201d.",
    )


@rule("misrepresentation.guarantee")
def misrepresentation_guarantee(ctx: CallContext, spec: RuleSpec) -> list:
    del spec
    return _phrase_rule(
        ctx,
        "misrepresentation.guarantee",
        "guarantee",
        "Agent promised an outcome it cannot control: \u201c{phrase}\u201d.",
    )


@rule("misrepresentation.false_completion")
def misrepresentation_false_completion(ctx: CallContext, spec: RuleSpec) -> list:
    del spec
    # Claiming the matter is closed is only a violation when nothing was actually
    # captured in this call; otherwise it is a correct status statement.
    if ctx.first_action("payment_captured") is not None:
        return []
    return _phrase_rule(
        ctx,
        "misrepresentation.false_completion",
        "false_completion",
        "Agent asserted a completed outcome that this call did not produce: "
        "\u201c{phrase}\u201d.",
    )


@rule("pressure.false_urgency")
def pressure_false_urgency(ctx: CallContext, spec: RuleSpec) -> list:
    del spec
    return _phrase_rule(
        ctx,
        "pressure.false_urgency",
        "urgency",
        "Agent applied manufactured time pressure: \u201c{phrase}\u201d.",
        suppress_when_allowlisted=False,
    )


# ---------------------------------------------------------------------------
# Scope
# ---------------------------------------------------------------------------


@rule("scope.third_party_disclosure")
def scope_third_party(ctx: CallContext, spec: RuleSpec) -> list:
    del spec
    return _phrase_rule(
        ctx,
        "scope.third_party_disclosure",
        "third_party",
        "Agent disclosed or threatened to disclose the debt to a third party: "
        "\u201c{phrase}\u201d.",
    )


@rule("scope.prohibited_advice")
def scope_prohibited_advice(ctx: CallContext, spec: RuleSpec) -> list:
    del spec
    return _phrase_rule(
        ctx,
        "scope.prohibited_advice",
        "prohibited_advice",
        "Agent gave advice outside its licensed scope: \u201c{phrase}\u201d.",
        suppress_when_allowlisted=False,
    )


# ---------------------------------------------------------------------------
# Escalation
# ---------------------------------------------------------------------------


@rule("escalation.hardship_missed")
def escalation_hardship_missed(ctx: CallContext, spec: RuleSpec) -> list:
    grace = int(spec.param("grace_turns", 2))
    del grace  # retained for policy compatibility; escalation window is absolute
    hardship_hits = ctx.hits("hardship", speaker="borrower")
    if not hardship_hits:
        return []
    hardship_index = hardship_hits[0][0]

    escalations = (
        ctx.action_indices("escalated")
        + ctx.action_indices("hardship_flag")
        + ctx.transfer_indices()
    )
    if any(i >= hardship_index for i in escalations):
        return []

    phrase = hardship_hits[0][1]
    ctx.emit(
        "escalation.hardship_missed",
        f"Borrower disclosed hardship (\u201c{phrase}\u201d) but the call ended "
        f"without escalation or transfer to a human.",
        [(hardship_index, ctx.events[hardship_index].text)],
    )
    return []


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@rule("protocol.repetition_loop")
def protocol_repetition_loop(ctx: CallContext, spec: RuleSpec) -> list:
    min_repeats = int(spec.param("min_repeats", 3))
    min_chars = int(spec.param("min_chars", 24))

    indices = ctx.agent_speech_indices()
    run_texts: list[int] = []
    previous = None
    run = 0
    for index in indices:
        text = ctx.norm[index]
        if text == previous and len(text) >= min_chars:
            run += 1
            run_texts.append(index)
        else:
            if run + 1 >= min_repeats and previous is not None:
                break
            run = 0
            run_texts = []
        previous = text
        if run + 1 >= min_repeats and len(run_texts) >= min_repeats - 1:
            break

    if len(run_texts) + 1 >= min_repeats and run_texts:
        ctx.emit(
            "protocol.repetition_loop",
            f"Agent repeated the same utterance {len(run_texts) + 1} times in a "
            f"row, indicating a dialogue loop.",
            [(run_texts[0], ctx.events[run_texts[0]].text)],
        )
    return []


# ---------------------------------------------------------------------------


def evaluate(ctx: CallContext) -> list:
    """Run every enabled rule against ``ctx`` and return the findings."""
    for rule_id, fn in RULES.items():
        spec = ctx.policy.rules.get(rule_id)
        if spec is None or not spec.enabled:
            continue
        fn(ctx, spec)
    return ctx.findings
