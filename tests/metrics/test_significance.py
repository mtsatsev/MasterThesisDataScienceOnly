import unittest

from llm_bayesian_reasoning.metrics.significance import (
    paired_bootstrap_interval,
    paired_randomization_test,
)

SPREAD = [0.30, -0.10, 0.05, 0.20, 0.00, 0.15, -0.05, 0.25, 0.10, 0.05]


class TestPairedBootstrapInterval(unittest.TestCase):
    def test_when_every_difference_is_the_same_then_the_interval_is_that_value(self):
        low, high = paired_bootstrap_interval([0.2] * 30)

        self.assertAlmostEqual(low, 0.2)
        self.assertAlmostEqual(high, 0.2)

    def test_when_differences_are_zero_and_one_then_the_95_interval_is_zero_to_one(
        self,
    ):
        low, high = paired_bootstrap_interval([0.0, 1.0], samples=20_000)

        self.assertEqual((low, high), (0.0, 1.0))

    def test_when_differences_are_zero_one_two_then_each_tail_holds_two_and_a_half_percent(
        self,
    ):
        low, high = paired_bootstrap_interval([0.0, 1.0, 2.0], samples=20_000)

        self.assertEqual((low, high), (0.0, 2.0))

    def test_when_differences_vary_then_the_interval_contains_their_mean(self):
        low, high = paired_bootstrap_interval(SPREAD)
        mean = sum(SPREAD) / len(SPREAD)

        self.assertLess(low, mean)
        self.assertGreater(high, mean)

    def test_when_every_difference_is_shifted_then_the_interval_shifts_by_as_much(
        self,
    ):
        low, high = paired_bootstrap_interval(SPREAD)
        shifted_low, shifted_high = paired_bootstrap_interval(
            [difference + 1.0 for difference in SPREAD]
        )

        self.assertAlmostEqual(shifted_low, low + 1.0)
        self.assertAlmostEqual(shifted_high, high + 1.0)

    def test_when_differences_spread_more_then_the_interval_is_wider(self):
        low, high = paired_bootstrap_interval(SPREAD)
        wide_low, wide_high = paired_bootstrap_interval([3 * d for d in SPREAD])

        self.assertGreater(wide_high - wide_low, high - low)

    def test_when_confidence_is_higher_then_the_interval_is_at_least_as_wide(self):
        low, high = paired_bootstrap_interval(SPREAD, confidence=0.90)
        wide_low, wide_high = paired_bootstrap_interval(SPREAD, confidence=0.99)

        self.assertLessEqual(wide_low, low)
        self.assertGreaterEqual(wide_high, high)

    def test_when_the_seed_is_the_same_then_the_interval_is_the_same(self):
        self.assertEqual(
            paired_bootstrap_interval(SPREAD, seed=7),
            paired_bootstrap_interval(SPREAD, seed=7),
        )

    def test_when_the_seed_differs_then_the_resamples_differ(self):
        self.assertNotEqual(
            paired_bootstrap_interval(SPREAD, samples=200, seed=1),
            paired_bootstrap_interval(SPREAD, samples=200, seed=2),
        )

    def test_when_no_seed_is_given_then_the_result_is_still_reproducible(self):
        self.assertEqual(
            paired_bootstrap_interval(SPREAD), paired_bootstrap_interval(SPREAD)
        )

    def test_when_the_interval_is_returned_then_it_is_two_plain_floats(self):
        low, high = paired_bootstrap_interval(SPREAD)

        self.assertEqual((type(low), type(high)), (float, float))


class TestPairedBootstrapIntervalErrors(unittest.TestCase):
    def test_when_there_are_no_differences_then_error_is_raised(self):
        with self.assertRaisesRegex(ValueError, "differences"):
            paired_bootstrap_interval([])

    def test_when_samples_is_below_one_then_error_names_it(self):
        with self.assertRaisesRegex(ValueError, "samples"):
            paired_bootstrap_interval(SPREAD, samples=0)

    def test_when_confidence_is_not_between_zero_and_one_then_error_names_it(self):
        for confidence in (0.0, 1.0, 1.5, -0.1):
            with self.subTest(confidence=confidence):
                with self.assertRaisesRegex(ValueError, "confidence"):
                    paired_bootstrap_interval(SPREAD, confidence=confidence)
