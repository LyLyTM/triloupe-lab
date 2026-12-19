import unittest

import numpy as np

from triloupe_lab.core import (GateParams, Hierarchy, auc, evaluate,
                               evolve_harness, fuse, make_queries,
                               make_world, predict_always, predict_climbing,
                               predict_flat, predict_gates, species_scores,
                               tune_threshold)


def small_world(seed=0, **kw):
    rng = np.random.default_rng(seed)
    w = make_world(rng, n_fam=4, gen_per_fam=3, sp_per_gen=4, **kw)
    q = make_queries(rng, w, 200, 200)
    return rng, w, q


class TestWorld(unittest.TestCase):
    def test_withheld_species_exist_and_truth_ends_at_genus(self):
        _, w, _ = small_world()
        self.assertTrue((~w.known).any())
        for sp in np.where(~w.known)[0]:
            truth = w.truth_path(int(sp))
            self.assertIn(len(truth), (1, 2))
            self.assertEqual(truth[0], w.fam_of_sp[sp])

    def test_known_truth_ends_at_species(self):
        _, w, _ = small_world()
        for sp in np.where(w.known)[0][:20]:
            self.assertEqual(w.truth_path(int(sp))[2], sp)

    def test_withheld_genus_truth_ends_at_family(self):
        rng = np.random.default_rng(3)
        w = make_world(rng, withhold_frac=0.0, withhold_genera=2)
        disc = np.where(~w.known)[0]
        self.assertTrue(len(disc) > 0)
        for sp in disc:
            self.assertEqual(len(w.truth_path(int(sp))), 1)

    def test_queries_split(self):
        _, w, q = small_world()
        self.assertEqual(q.is_seen.sum(), 200)
        self.assertEqual((~q.is_seen).sum(), 200)
        self.assertTrue(w.known[q.sp[q.is_seen]].all())
        self.assertFalse(w.known[q.sp[~q.is_seen]].any())


class TestMetrics(unittest.TestCase):
    def test_oracle_paths_score_one(self):
        _, w, q = small_world()
        paths = [w.truth_path(int(sp)) for sp in q.sp]
        m = evaluate(w, q, paths)
        self.assertAlmostEqual(m["seen_acc"], 1.0)
        self.assertAlmostEqual(m["da"], 1.0)
        self.assertAlmostEqual(m["eh"], 1.0)
        self.assertAlmostEqual(m["ds"], 1.0)
        self.assertAlmostEqual(m["j"], 1.0)

    def test_reject_all_has_zero_j(self):
        _, w, q = small_world()
        m = evaluate(w, q, [()] * len(q.sp))
        self.assertEqual(m["da"], 1.0)
        self.assertEqual(m["seen_acc"], 0.0)
        self.assertEqual(m["j"], 0.0)

    def test_accept_all_has_zero_ds(self):
        _, w, q = small_world()
        s = species_scores(w, q, "img")
        m = evaluate(w, q, predict_always(w, s, 3))
        self.assertEqual(m["da"], 0.0)
        self.assertEqual(m["ds"], 0.0)
        self.assertEqual(m["j"], 0.0)

    def test_j_is_harmonic_mean(self):
        _, w, q = small_world()
        s = species_scores(w, q, "dna")
        m = evaluate(w, q, predict_gates(w, Hierarchy(w), s, GateParams()))
        expect = 2 * m["seen_acc"] * m["ds"] / (m["seen_acc"] + m["ds"])
        self.assertAlmostEqual(m["j"], expect)

    def test_auc_extremes(self):
        self.assertAlmostEqual(auc(np.array([0., 1, 2, 3]),
                                   np.array([0, 0, 1, 1])), 1.0)
        self.assertAlmostEqual(auc(np.array([3., 2, 1, 0]),
                                   np.array([0, 0, 1, 1])), 0.0)


class TestPolicies(unittest.TestCase):
    def test_flat_abstention_has_no_placement(self):
        _, w, q = small_world()
        s = species_scores(w, q, "img")
        paths = predict_flat(w, s, tau=1e9)
        self.assertTrue(all(p == () for p in paths))

    def test_gates_always_place_at_least_family(self):
        _, w, q = small_world()
        s = species_scores(w, q, "img")
        paths = predict_gates(w, Hierarchy(w), s, GateParams())
        self.assertTrue(all(len(p) >= 1 for p in paths))

    def test_strict_species_gate_never_answers_species(self):
        _, w, q = small_world()
        s = species_scores(w, q, "dna")
        p = GateParams(tau_abs=1e9)
        paths = predict_gates(w, Hierarchy(w), s, p)
        self.assertTrue(all(len(p) <= 2 for p in paths))

    def test_climbing_tau_zero_reaches_species(self):
        _, w, q = small_world()
        s = species_scores(w, q, "dna")
        paths = predict_climbing(w, Hierarchy(w), s, tau=0.0)
        self.assertTrue(all(len(p) == 3 for p in paths))

    def test_dna_beats_image_seen_accuracy(self):
        rng = np.random.default_rng(1)
        w = make_world(rng)
        q = make_queries(rng, w, 500, 500)
        acc = {}
        for mod in ("img", "dna"):
            s = species_scores(w, q, mod)
            acc[mod] = evaluate(w, q, predict_always(w, s, 3))["seen_acc"]
        self.assertGreater(acc["dna"], acc["img"])

    def test_fused_beats_single_modality_novelty_auc(self):
        rng = np.random.default_rng(1)
        w = make_world(rng)
        q = make_queries(rng, w, 500, 500)
        si, sd = species_scores(w, q, "img"), species_scores(w, q, "dna")
        a_img = auc(si.max(1), q.is_seen)
        a_both = auc(fuse(si, sd, .5, .5).max(1), q.is_seen)
        self.assertGreater(a_both, a_img)

    def test_mean_aggregation_beats_single_reference(self):
        rng = np.random.default_rng(2)
        w = make_world(rng)
        q = make_queries(rng, w, 500, 500)
        acc = {}
        for agg in ("mean", "max"):
            s = species_scores(w, q, "img", aggregate=agg)
            acc[agg] = evaluate(w, q, predict_always(w, s, 3))["seen_acc"]
        self.assertGreater(acc["mean"], acc["max"])


class TestEvolution(unittest.TestCase):
    def test_history_keeps_every_round_and_best_is_argmax(self):
        rng, w, q = small_world(seed=5)
        si, sd = species_scores(w, q, "img"), species_scores(w, q, "dna")
        best, hist = evolve_harness(w, Hierarchy(w), si, sd, q,
                                    GateParams(), rounds=8, rng=rng)
        self.assertEqual(len(hist), 9)
        self.assertEqual(best, hist[int(np.argmax(
            [h.j_evo for h in hist]))].params)

    def test_evolution_improves_evolution_j(self):
        rng = np.random.default_rng(1)
        w = make_world(rng)
        qe = make_queries(rng, w, 99, 99)
        si, sd = species_scores(w, qe, "img"), species_scores(w, qe, "dna")
        _, hist = evolve_harness(w, Hierarchy(w), si, sd, qe,
                                 GateParams(), rounds=24, rng=rng)
        self.assertGreater(max(h.j_evo for h in hist), hist[0].j_evo)

    def test_tuned_flat_threshold_beats_extremes(self):
        _, w, q = small_world(seed=7)
        s = species_scores(w, q, "dna")
        _, best_j = tune_threshold(w, Hierarchy(w), s, q, kind="flat")
        for tau in (-40.0, 0.0):
            j = evaluate(w, q, predict_flat(w, s, tau))["j"]
            self.assertGreaterEqual(best_j, j)


if __name__ == "__main__":
    unittest.main()
