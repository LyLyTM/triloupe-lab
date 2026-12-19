"""Benchmark: 15 tables for the TriLoupe-style taxonomic toy.

Run: python3 benchmarks/bench_triloupe.py
All numbers are synthetic (Gaussian prototypes); they probe mechanisms
(per-rank gates, modality fusion, progressive acquisition, harness
evolution on a small evolution set, joint-score gaming), not BIOSCAN data.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np

from triloupe_lab.core import (GateParams, Hierarchy, auc, evaluate,
                               evolve_harness, fuse, make_queries,
                               make_world, predict_always, predict_climbing,
                               predict_flat, predict_gates, species_scores,
                               tune_threshold)

SEEDS = (1, 2, 3)


def avg(rows):
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def fmt(m):
    return (f"Seen={m['seen_acc']:.3f} DA={m['da']:.3f} EH={m['eh']:.3f} "
            f"HPAg={m['hpa_gen']:.3f} DS={m['ds']:.3f} J={m['j']:.3f}")


def setup(seed, **world_kw):
    rng = np.random.default_rng(seed)
    w = make_world(rng, **world_kw)
    q = make_queries(rng, w, 500, 500)
    si, sd = species_scores(w, q, "img"), species_scores(w, q, "dna")
    return rng, w, q, si, sd


def table1_main():
    print("\n== 1. Main policies x query modality (paper Table 2 analogue) ==")
    for query in ("img", "dna", "both"):
        for name, fn in [
            ("flat tau=-12", lambda w, h, s, q: predict_flat(w, s, -12)),
            ("climbing tau=0.5", lambda w, h, s, q: predict_climbing(w, h, s, 0.5)),
            ("climbing tau=0.9", lambda w, h, s, q: predict_climbing(w, h, s, 0.9)),
            ("gates init", lambda w, h, s, q: predict_gates(w, h, s, GateParams())),
            ("gates tau_abs=-11", lambda w, h, s, q: predict_gates(
                w, h, s, GateParams(tau_abs=-11))),
        ]:
            rows = []
            for seed in SEEDS:
                rng, w, q, si, sd = setup(seed)
                s = fuse(si, sd, .5, .5, query)
                rows.append(evaluate(w, q, fn(w, Hierarchy(w), s, q)))
            print(f"  {query:4s} {name:20s} {fmt(avg(rows))}")


def table2_threshold():
    print("\n== 2. Flat threshold sweep (both modalities): Seen vs DA ==")
    for tau in (-8, -10, -11, -12, -13, -14, -16, -20):
        rows = []
        for seed in SEEDS:
            rng, w, q, si, sd = setup(seed)
            rows.append(evaluate(w, q, predict_flat(
                w, fuse(si, sd, .5, .5), tau)))
        print(f"  tau={tau:5.1f} {fmt(avg(rows))}")


def table3_fusion_weight():
    print("\n== 3. Fusion weight w_img (w_dna=1-w), gates tau_abs=-11 ==")
    for w_img in (0.0, 0.25, 0.5, 0.75, 1.0):
        rows, aucs = [], []
        for seed in SEEDS:
            rng, w, q, si, sd = setup(seed)
            s = fuse(si, sd, w_img, 1 - w_img)
            rows.append(evaluate(w, q, predict_gates(
                w, Hierarchy(w), s, GateParams(tau_abs=-11))))
            aucs.append(auc(s.max(1), q.is_seen))
        print(f"  w_img={w_img:.2f} noveltyAUC={np.mean(aucs):.3f} "
              f"{fmt(avg(rows))}")


def table4_withhold():
    print("\n== 4. Withheld fraction (discovery difficulty), gates -11 both ==")
    for frac in (0.05, 0.2, 0.4, 0.6):
        rows = []
        for seed in SEEDS:
            rng, w, q, si, sd = setup(seed, withhold_frac=frac)
            rows.append(evaluate(w, q, predict_gates(
                w, Hierarchy(w), fuse(si, sd, .5, .5),
                GateParams(tau_abs=-11))))
        print(f"  withhold={frac:.2f} {fmt(avg(rows))}")


def table5_withheld_genera():
    print("\n== 5. Whole genera withheld (truth ends at family) ==")
    for ng in (0, 4, 12, 24):
        rows = []
        for seed in SEEDS:
            rng, w, q, si, sd = setup(seed, withhold_frac=0.0,
                                       withhold_genera=ng)
            if ng == 0:
                continue
            rows.append(evaluate(w, q, predict_gates(
                w, Hierarchy(w), fuse(si, sd, .5, .5),
                GateParams(tau_abs=-11))))
        if rows:
            print(f"  genera withheld={ng:2d} {fmt(avg(rows))}")


def table6_progressive():
    print("\n== 6. Progressive acquisition: image first, buy DNA if top "
          "image score in band ==")
    for band in (None, (-13, -9), (-14, -8), (-16, -6), (-1e9, 1e9)):
        rows, bought = [], []
        for seed in SEEDS:
            rng, w, q, si, sd = setup(seed)
            h = Hierarchy(w)
            if band is None:
                paths = predict_gates(w, h, si, GateParams(tau_abs=-11))
                bought.append(0.0)
            else:
                top = si.max(1)
                buy = (top > band[0]) & (top < band[1])
                s = si.copy()
                s[buy] = fuse(si, sd, .5, .5)[buy]
                paths = predict_gates(w, h, s, GateParams(tau_abs=-11))
                bought.append(buy.mean())
            rows.append(evaluate(w, q, paths))
        label = "image only" if band is None else f"band {band}"
        print(f"  {label:18s} DNA bought={np.mean(bought):.3f} "
              f"{fmt(avg(rows))}")


def table7_evolution():
    print("\n== 7. Harness evolution: rounds x evolution-set size ==")
    for n_evo in (33, 99, 495):
        for rounds in (0, 8, 24):
            rows, gaps = [], []
            for seed in SEEDS:
                rng, w, q, si, sd = setup(seed)
                h = Hierarchy(w)
                qe = make_queries(rng, w, n_evo, n_evo)
                sei = species_scores(w, qe, "img")
                sed = species_scores(w, qe, "dna")
                best, hist = evolve_harness(w, h, sei, sed, qe,
                                            GateParams(), rounds=rounds,
                                            rng=rng)
                m = evaluate(w, q, predict_gates(
                    w, h, fuse(si, sd, best.w_img, best.w_dna), best))
                rows.append(m)
                gaps.append(max(x.j_evo for x in hist) - m["j"])
            print(f"  evo={2*n_evo:4d} rounds={rounds:2d} "
                  f"evo-test gap={np.mean(gaps):+.3f} {fmt(avg(rows))}")


def table8_parent_rule():
    print("\n== 8. Evolution parent rule: history-best vs greedy-last ==")
    for rule in ("best", "last"):
        rows = []
        for seed in SEEDS:
            rng, w, q, si, sd = setup(seed)
            h = Hierarchy(w)
            qe = make_queries(rng, w, 99, 99)
            sei, sed = species_scores(w, qe, "img"), species_scores(w, qe, "dna")
            best, _ = evolve_harness(w, h, sei, sed, qe, GateParams(),
                                     rounds=24, rng=rng, parent_rule=rule)
            rows.append(evaluate(w, q, predict_gates(
                w, h, fuse(si, sd, best.w_img, best.w_dna), best)))
        print(f"  parent={rule:5s} {fmt(avg(rows))}")


def table9_missing_modality():
    print("\n== 9. Missing reference modality at test (paper Table 4) ==")
    for query in ("both", "img", "dna"):
        rows = []
        for seed in SEEDS:
            rng, w, q, si, sd = setup(seed)
            s = fuse(si, sd, .5, .5, query)
            rows.append(evaluate(w, q, predict_gates(
                w, Hierarchy(w), s, GateParams(tau_abs=-11))))
        print(f"  evidence={query:4s} {fmt(avg(rows))}")


def table10_aggregation_refs():
    print("\n== 10. Multi-reference aggregation x refs per species (img) ==")
    for refs in (1, 3, 5, 15):
        for agg in ("mean", "max", "mean2"):
            if refs == 1 and agg != "mean":
                continue
            rows = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                w = make_world(rng, refs=refs)
                q = make_queries(rng, w, 500, 500)
                s = species_scores(w, q, "img", aggregate=agg)
                rows.append(evaluate(w, q, predict_gates(
                    w, Hierarchy(w), s, GateParams(tau_abs=-11))))
            print(f"  refs={refs:2d} agg={agg:5s} {fmt(avg(rows))}")


def table11_noise_crossover():
    print("\n== 11. Noise crossover: sigma_img x sigma_dna (Seen, always-sp) ==")
    for s_img in (0.3, 0.45, 0.65):
        line = []
        for s_dna in (0.3, 0.48, 0.7):
            acc = {"img": [], "dna": [], "both": []}
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                w = make_world(rng, sigma_img=s_img, sigma_dna=s_dna)
                q = make_queries(rng, w, 500, 500)
                si = species_scores(w, q, "img")
                sd = species_scores(w, q, "dna")
                for name, s in (("img", si), ("dna", sd),
                                ("both", fuse(si, sd, .5, .5))):
                    acc[name].append(evaluate(
                        w, q, predict_always(w, s, 3))["seen_acc"])
            line.append(f"s_dna={s_dna}: I={np.mean(acc['img']):.3f} "
                        f"D={np.mean(acc['dna']):.3f} "
                        f"I+D={np.mean(acc['both']):.3f}")
        print(f"  s_img={s_img}: " + " | ".join(line))


def table12_text_ablation():
    print("\n== 12. Taxonomic-text (tree) ablation: true vs shuffled tree ==")
    for shuffle in (False, True):
        rows = []
        for seed in SEEDS:
            rng, w, q, si, sd = setup(seed)
            h = Hierarchy(w, shuffle_tree=shuffle, rng=rng)
            rows.append(evaluate(w, q, predict_gates(
                w, h, fuse(si, sd, .5, .5), GateParams(tau_abs=-11))))
        print(f"  shuffled={shuffle} {fmt(avg(rows))}")


def table13_novelty_scores():
    print("\n== 13. Novelty score AUC (known vs withheld), both modalities ==")
    for name, fn in [
        ("top score", lambda s: s.max(1)),
        ("margin top1-top2", lambda s: np.sort(s, axis=1)[:, -1]
         - np.sort(s, axis=1)[:, -2]),
        ("softmax max prob", lambda s: np.exp(
            s - s.max(1, keepdims=True)).max(1)
         / np.exp(s - s.max(1, keepdims=True)).sum(1)),
        ("logsumexp (energy)", lambda s: s.max(1) + np.log(
            np.exp(s - s.max(1, keepdims=True)).sum(1))),
    ]:
        aucs = []
        for seed in SEEDS:
            rng, w, q, si, sd = setup(seed)
            aucs.append(auc(fn(fuse(si, sd, .5, .5)), q.is_seen))
        print(f"  {name:22s} AUC={np.mean(aucs):.3f}")


def table14_cryptic_barcode():
    print("\n== 14. Cryptic species (image-blind) / shared barcodes ==")
    for kw, label in [({}, "baseline"),
                      ({"cryptic_frac": 0.5}, "50% cryptic (img offset~0)"),
                      ({"barcode_share_frac": 0.5}, "50% shared barcode"),
                      ({"cryptic_frac": 0.5, "barcode_share_frac": 0.5},
                       "both 50%")]:
        for query in ("img", "dna", "both"):
            rows = []
            for seed in SEEDS:
                rng, w, q, si, sd = setup(seed, **kw)
                s = fuse(si, sd, .5, .5, query)
                rows.append(evaluate(w, q, predict_gates(
                    w, Hierarchy(w), s, GateParams(tau_abs=-11))))
            print(f"  {label:26s} {query:4s} {fmt(avg(rows))}")


def table15_gaming_and_oracles():
    print("\n== 15. Joint-score gaming + oracle bounds ==")
    for name, fn in [
        ("reject all", lambda w, h, s, q: predict_always(w, s, 0)),
        ("always family", lambda w, h, s, q: predict_always(w, s, 1)),
        ("always genus", lambda w, h, s, q: predict_always(w, s, 2)),
        ("always species", lambda w, h, s, q: predict_always(w, s, 3)),
        ("oracle truth path", lambda w, h, s, q: [w.truth_path(int(sp))
                                                  for sp in q.sp]),
    ]:
        rows = []
        for seed in SEEDS:
            rng, w, q, si, sd = setup(seed)
            rows.append(evaluate(w, q, fn(w, Hierarchy(w),
                                          fuse(si, sd, .5, .5), q)))
        m = avg(rows)
        arith = (m["seen_acc"] + m["ds"]) / 2
        print(f"  {name:20s} arith={arith:.3f} {fmt(m)}")
    # oracle threshold tuned on test itself (upper bound for flat/climbing)
    for kind in ("flat", "climbing"):
        js = []
        for seed in SEEDS:
            rng, w, q, si, sd = setup(seed)
            _, j = tune_threshold(w, Hierarchy(w), fuse(si, sd, .5, .5),
                                  q, kind=kind)
            js.append(j)
        print(f"  oracle-tuned {kind} threshold on test: J={np.mean(js):.3f}")


if __name__ == "__main__":
    t0 = time.time()
    for fn in (table1_main, table2_threshold, table3_fusion_weight,
               table4_withhold, table5_withheld_genera, table6_progressive,
               table7_evolution, table8_parent_rule, table9_missing_modality,
               table10_aggregation_refs, table11_noise_crossover,
               table12_text_ablation, table13_novelty_scores,
               table14_cryptic_barcode, table15_gaming_and_oracles):
        fn()
    print(f"\nTotal {time.time() - t0:.1f}s")
