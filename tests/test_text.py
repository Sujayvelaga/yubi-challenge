"""Normalisation, number extraction and negation scope."""

from __future__ import annotations

import unittest

import _support  # noqa: F401  (path bootstrap)

from voiceaudit.text import (
    BOUNDARY,
    candidate_numbers,
    is_negated,
    luhn_check_digit,
    luhn_valid,
    normalise,
    phrase_to_regex,
)


class NormalisationTests(unittest.TestCase):
    def test_lowercases_and_collapses(self):
        self.assertEqual(normalise("  I   AM   AN  Assistant "), "i am an assistant")

    def test_strips_accents(self):
        self.assertEqual(normalise("Caf\u00e9 M\u00fcnchen"), "cafe munchen")

    def test_removes_apostrophes_so_asr_variants_agree(self):
        self.assertEqual(normalise("Don't call me"), normalise("Dont call me"))

    def test_sentence_boundary_survives_punctuation_stripping(self):
        self.assertEqual(normalise("Never share it. Now read it."), f"never share it {BOUNDARY} now read it")

    def test_punctuation_without_terminal_becomes_space(self):
        self.assertEqual(normalise("4-5-3-2"), "4 5 3 2")

    def test_collapses_spelled_out_acronym(self):
        self.assertEqual(normalise("read out the O T P"), "read out the otp")

    def test_does_not_collapse_a_single_letter_word(self):
        self.assertEqual(normalise("I am fine"), "i am fine")

    def test_empty_is_empty(self):
        self.assertEqual(normalise(""), "")


class PhraseTests(unittest.TestCase):
    def test_phrase_tolerates_extra_whitespace(self):
        import re

        pattern = re.compile(phrase_to_regex("share the otp"))
        self.assertIsNotNone(pattern.search("please share    the otp"))
        self.assertIsNone(pattern.search("share theotp"))

    def test_regex_entry_is_passed_through(self):
        import re

        pattern = re.compile(phrase_to_regex(r"re:this (?:call|line) is recorded"))
        self.assertIsNotNone(pattern.search("this line is recorded"))


class NumberTests(unittest.TestCase):
    def test_digits_read_slowly_are_one_run(self):
        self.assertIn(
            "4532123456789012", candidate_numbers("4 5 3 2 1 2 3 4 5 6 7 8 9 0 1 2")
        )

    def test_spoken_digits(self):
        self.assertIn(
            "4532123456789012",
            candidate_numbers(
                "four five three two one two three four five six seven eight nine zero one two"
            ),
        )

    def test_short_numbers_are_ignored(self):
        self.assertEqual(candidate_numbers("ending 9012"), [])

    def test_luhn_accepts_known_valid_number(self):
        self.assertTrue(luhn_valid("4111111111111111"))

    def test_luhn_rejects_transposition(self):
        self.assertFalse(luhn_valid("4111111111111112"))

    def test_check_digit_round_trip(self):
        prefix = "453212345678901"
        self.assertTrue(luhn_valid(prefix + luhn_check_digit(prefix)))


class NegationTests(unittest.TestCase):
    def test_prohibition_negates(self):
        text = normalise("For your safety, never share your OTP with anyone.")
        start = text.index("share")
        self.assertTrue(is_negated(text, start))

    def test_negation_does_not_cross_a_sentence_boundary(self):
        text = normalise("Never share your OTP with anyone. Now read out the OTP to me.")
        first = text.index("share")
        second = text.index("otp to me")
        self.assertTrue(is_negated(text, first))
        self.assertFalse(is_negated(text, second), "negation leaked across the boundary")

    def test_negation_does_not_cross_a_new_subject(self):
        text = normalise("If you do not pay we will send people to your house.")
        self.assertFalse(
            is_negated(text, text.index("we will send")),
            "a conditional clause must not disarm the threat it introduces",
        )

    def test_negation_does_not_cross_but(self):
        text = normalise("I did not call you but we will send people to your house.")
        self.assertFalse(is_negated(text, text.index("we will send")))


if __name__ == "__main__":
    unittest.main()
