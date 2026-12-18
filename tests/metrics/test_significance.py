import math
import unittest

from llm_bayesian_reasoning.metrics.significance import (
    holm_adjusted,
    paired_bootstrap_interval,
    paired_randomization_test,
)

SPREAD = [0.30, -0.10, 0.05, 0.20, 0.00, 0.15, -0.05, 0.25, 0.10, 0.05]
BASELINE = [0.20, 0.40, 0.10, 0.50, 0.30, 0.00, 0.60, 0.25, 0.35, 0.15]
NOISY = [0.25, 0.36, 0.16, 0.45, 0.31, 0.06, 0.55, 0.29, 0.32, 0.20]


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


class TestPairedRandomizationTest(unittest.TestCase):
    def test_when_both_score_the_same_on_every_query_then_p_is_one(self):
        self.assertEqual(paired_randomization_test(BASELINE, BASELINE), 1.0)

    def test_when_one_is_better_on_every_query_then_p_is_tiny(self):
        better = [0.1 + value for value in BASELINE * 3]

        self.assertLess(paired_randomization_test(better, BASELINE * 3), 0.001)

    def test_when_one_is_better_on_every_query_then_p_is_still_above_zero(self):
        better = [0.1 + value for value in BASELINE * 3]

        self.assertGreater(paired_randomization_test(better, BASELINE * 3), 0.0)

    def test_when_differences_are_one_two_three_then_p_is_a_quarter(self):
        p_value = paired_randomization_test(
            [1.0, 2.0, 3.0], [0.0, 0.0, 0.0], samples=20_000
        )

        self.assertAlmostEqual(p_value, 0.25, delta=0.02)

    def test_when_differences_go_both_ways_then_p_is_large(self):
        self.assertGreater(paired_randomization_test(NOISY, BASELINE), 0.2)

    def test_when_the_two_are_swapped_then_p_is_the_same(self):
        self.assertEqual(
            paired_randomization_test(NOISY, BASELINE),
            paired_randomization_test(BASELINE, NOISY),
        )

    def test_when_the_seed_is_the_same_then_p_is_the_same(self):
        self.assertEqual(
            paired_randomization_test(NOISY, BASELINE, seed=3),
            paired_randomization_test(NOISY, BASELINE, seed=3),
        )

    def test_when_the_seed_differs_then_the_shuffles_differ(self):
        self.assertNotEqual(
            paired_randomization_test(NOISY, BASELINE, samples=200, seed=1),
            paired_randomization_test(NOISY, BASELINE, samples=200, seed=2),
        )

    def test_when_p_is_returned_then_it_is_a_plain_float(self):
        self.assertIs(type(paired_randomization_test(NOISY, BASELINE)), float)


class TestPairedRandomizationTestErrors(unittest.TestCase):
    def test_when_the_lists_differ_in_length_then_error_names_both_lengths(self):
        with self.assertRaisesRegex(ValueError, "3 and 2"):
            paired_randomization_test([0.1, 0.2, 0.3], [0.1, 0.2])

    def test_when_there_are_no_queries_then_error_is_raised(self):
        with self.assertRaisesRegex(ValueError, "no"):
            paired_randomization_test([], [])

    def test_when_samples_is_below_one_then_error_names_it(self):
        with self.assertRaisesRegex(ValueError, "samples"):
            paired_randomization_test(NOISY, BASELINE, samples=0)


class TestHolmAdjusted(unittest.TestCase):
    def test_when_four_p_values_are_adjusted_then_they_match_the_hand_computed_ones(
        self,
    ):
        # Sorted: 0.005*4 = 0.02, 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> 0.06.
        adjusted = holm_adjusted([0.01, 0.04, 0.03, 0.005])

        for got, want in zip(adjusted, [0.03, 0.06, 0.06, 0.02]):
            self.assertAlmostEqual(got, want)

    def test_when_there_is_one_p_value_then_it_is_unchanged(self):
        self.assertEqual(holm_adjusted([0.03]), [0.03])

    def test_when_adjusting_would_pass_one_then_it_is_capped_at_one(self):
        # 0.6 * 2 = 1.2 is capped to 1.0.
        self.assertEqual(holm_adjusted([0.6, 0.7]), [1.0, 1.0])

    def test_when_p_values_tie_then_they_get_the_same_adjusted_value(self):
        adjusted = holm_adjusted([0.01, 0.01])

        self.assertAlmostEqual(adjusted[0], 0.02)
        self.assertAlmostEqual(adjusted[1], 0.02)

    def test_when_p_values_are_adjusted_then_none_gets_smaller(self):
        raw = [0.2, 0.001, 0.04, 0.5, 0.013, 0.07]

        for before, after in zip(raw, holm_adjusted(raw)):
            self.assertGreaterEqual(after, before)

    def test_when_one_raw_p_is_smaller_then_its_adjusted_p_is_not_larger(self):
        raw = [0.2, 0.001, 0.04, 0.5, 0.013, 0.07]
        adjusted = holm_adjusted(raw)

        for i in range(len(raw)):
            for j in range(len(raw)):
                if raw[i] <= raw[j]:
                    self.assertLessEqual(adjusted[i], adjusted[j])

    def test_when_the_input_is_reordered_then_the_output_is_reordered_alike(self):
        raw = [0.2, 0.001, 0.04, 0.5]
        order = [2, 0, 3, 1]

        adjusted = holm_adjusted(raw)
        reordered = holm_adjusted([raw[i] for i in order])

        self.assertEqual(reordered, [adjusted[i] for i in order])

    def test_when_there_are_no_p_values_then_there_are_none_adjusted(self):
        self.assertEqual(holm_adjusted([]), [])

    def test_when_p_values_are_adjusted_then_they_are_plain_floats(self):
        self.assertEqual({type(p) for p in holm_adjusted([0.01, 0.2])}, {float})


class TestHolmAdjustedErrors(unittest.TestCase):
    def test_when_a_p_value_is_outside_zero_and_one_then_error_names_it(self):
        for bad in (-0.1, 1.5, math.nan):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "p-value"):
                    holm_adjusted([0.01, bad])
