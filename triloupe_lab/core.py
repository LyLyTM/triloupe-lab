"""Toy simulation of hierarchical taxonomic identification and discovery.

Inspired by TriLoupe (arXiv:2612.29210): a specimen query (image, DNA, or
both) must be placed on a taxonomic path family -> genus -> species, ending
at the most specific rank the evidence supports.  Known species end at the
species; undescribed (withheld) species end at their closest known ancestor.

World model (all synthetic, Gaussian):
  species prototype = family centre + genus offset + species offset,
  separately per modality.  Image species offsets are small (lookalike
  siblings), DNA species offsets are large (barcodes separate species).
  A query is its species prototype plus noise.  The reference library holds
  R specimens per known species; species scores are Gaussian log-likelihoods
  against the reference mean (multi-reference aggregation) or the nearest
  single reference.  Genus/family scores aggregate children by logsumexp
  (the taxonomic-text / tree-structure evidence).

Policies: flat threshold rejection (MSP/kNN style), hierarchical climbing
(HSC style), conservative energy rejection (E-HND style), per-rank gates
with fused modality weights (the evolved-tool style of the paper),
progressive evidence acquisition (image first, buy DNA only when
uncertain), and harness self-improvement: coordinate/random revisions of
(weights, thresholds) scored on a small evolution set, keeping the full
history graph and selecting the best joint score J.

Metrics follow the paper, adapted to three ranks:
  Seen Acc = species accuracy on known-species queries
  DA       = fraction of discovery queries assigned no species
  EH Acc   = fraction of discovery queries whose path equals ground truth
  HPA_r    = fraction of discovery queries whose truth reaches rank r,
             assigned no species and placed correctly down to r
  DS       = (DA + EH + HPA_family + HPA_genus) / 4
  J        = harmonic mean of Seen Acc and DS
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

RANKS = ("family", "genus", "species")


# --------------------------------------------------------------------------
# World generation
# --------------------------------------------------------------------------
@dataclass
class World:
    n_fam: int
    gen_per_fam: int
    sp_per_gen: int
    # species index arrays
    fam_of_sp: np.ndarray      # (S,)
    gen_of_sp: np.ndarray      # (S,) global genus id
    known: np.ndarray          # (S,) bool: species in reference library
    proto_img: np.ndarray      # (S, d)
    proto_dna: np.ndarray      # (S, d)
    ref_img: np.ndarray        # (S_known, R, d)
    ref_dna: np.ndarray
    known_ids: np.ndarray      # species ids in library, order of ref rows
    sigma_img: float
    sigma_dna: float

    @property
    def n_sp(self) -> int:
        return len(self.fam_of_sp)

    @property
    def n_gen(self) -> int:
        return self.n_fam * self.gen_per_fam

    def truth_path(self, sp: int) -> tuple[int, ...]:
        """Ground-truth path (family, genus[, species]) for a query species.

        Known species end at species.  Withheld species end at the closest
        known ancestor: genus if some sibling is known, else family if some
        species of the family is known, else just family (family itself is
        still the placement target in this toy).
        """
        fam, gen = int(self.fam_of_sp[sp]), int(self.gen_of_sp[sp])
        if self.known[sp]:
            return (fam, gen, int(sp))
        if self.known[self.gen_of_sp == gen].any():
            return (fam, gen)
        return (fam,)


def make_world(rng: np.random.Generator, n_fam=8, gen_per_fam=6, sp_per_gen=8,
               withhold_frac=0.2, withhold_genera=0, refs=5, d=16,
               fam_sd=1.0, gen_sd=0.7, sp_sd_img=0.38, sp_sd_dna=0.5,
               sigma_img=0.45, sigma_dna=0.48,
               cryptic_frac=0.0, barcode_share_frac=0.0) -> World:
    """Build a synthetic taxonomy.

    cryptic_frac: fraction of species whose image offset is ~0 (image cannot
    separate them from siblings).  barcode_share_frac: fraction whose DNA
    offset is ~0 (shared/conserved barcode).
    """
    n_gen = n_fam * gen_per_fam
    S = n_gen * sp_per_gen
    fam_of_sp = np.repeat(np.arange(n_fam), gen_per_fam * sp_per_gen)
    gen_of_sp = np.repeat(np.arange(n_gen), sp_per_gen)

    def prototypes(sp_sd, zero_frac):
        fam_c = rng.normal(0, fam_sd, (n_fam, d))
        gen_c = fam_c[np.repeat(np.arange(n_fam), gen_per_fam)] \
            + rng.normal(0, gen_sd, (n_gen, d))
        sp_off = rng.normal(0, sp_sd, (S, d))
        if zero_frac > 0:
            mask = rng.random(S) < zero_frac
            sp_off[mask] *= 0.02
        return gen_c[gen_of_sp] + sp_off

    proto_img = prototypes(sp_sd_img, cryptic_frac)
    proto_dna = prototypes(sp_sd_dna, barcode_share_frac)

    known = np.ones(S, bool)
    if withhold_genera > 0:
        gens = rng.choice(n_gen, size=min(withhold_genera, n_gen),
                          replace=False)
        known[np.isin(gen_of_sp, gens)] = False
    n_with = int(round(withhold_frac * S))
    if n_with > 0:
        cand = np.where(known)[0]
        # keep at least one known species per genus when possible so most
        # discovery truths end at genus (as in the paper's grouping)
        chosen = []
        order = rng.permutation(cand)
        gen_known_count = {g: int(known[gen_of_sp == g].sum())
                           for g in range(n_gen)}
        for sp in order:
            if len(chosen) >= n_with:
                break
            g = gen_of_sp[sp]
            if gen_known_count[g] > 1:
                chosen.append(sp)
                gen_known_count[g] -= 1
        if len(chosen) < n_with:  # relax the genus constraint
            rest = [sp for sp in order if sp not in set(chosen)]
            chosen += rest[: n_with - len(chosen)]
        known[chosen] = False

    known_ids = np.where(known)[0]
    ref_img = proto_img[known_ids][:, None, :] \
        + rng.normal(0, sigma_img, (len(known_ids), refs, d))
    ref_dna = proto_dna[known_ids][:, None, :] \
        + rng.normal(0, sigma_dna, (len(known_ids), refs, d))
    return World(n_fam, gen_per_fam, sp_per_gen, fam_of_sp, gen_of_sp, known,
                 proto_img, proto_dna, ref_img, ref_dna, known_ids,
                 sigma_img, sigma_dna)


@dataclass
class Queries:
    sp: np.ndarray        # true species id per query
    img: np.ndarray       # (n, d)
    dna: np.ndarray
    is_seen: np.ndarray   # species known to library


def make_queries(rng, world: World, n_seen=500, n_disc=500,
                 sigma_img=None, sigma_dna=None) -> Queries:
    si = world.sigma_img if sigma_img is None else sigma_img
    sd = world.sigma_dna if sigma_dna is None else sigma_dna
    seen_pool = np.where(world.known)[0]
    disc_pool = np.where(~world.known)[0]
    sp_seen = rng.choice(seen_pool, size=n_seen, replace=True)
    sp_disc = rng.choice(disc_pool, size=n_disc, replace=True) \
        if len(disc_pool) else np.empty(0, int)
    sp = np.concatenate([sp_seen, sp_disc])
    d = world.proto_img.shape[1]
    img = world.proto_img[sp] + rng.normal(0, si, (len(sp), d))
    dna = world.proto_dna[sp] + rng.normal(0, sd, (len(sp), d))
    return Queries(sp, img, dna, world.known[sp])


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def species_scores(world: World, q: Queries, modality: str,
                   aggregate: str = "mean") -> np.ndarray:
    """Gaussian log-likelihood of each query under each library species.

    aggregate: 'mean' = score against reference mean (multi-reference tool),
    'max' = nearest single reference (kNN), 'topk' handled by caller via
    aggregate='mean2' (mean of two nearest references).
    Returns (n_query, n_known_species).
    """
    if modality == "img":
        refs, x, sigma = world.ref_img, q.img, world.sigma_img
    else:
        refs, x, sigma = world.ref_dna, q.dna, world.sigma_dna
    if aggregate == "mean":
        mu = refs.mean(axis=1)                       # (K, d)
        d2 = ((x[:, None, :] - mu[None]) ** 2).sum(-1)
        # query noise + reference-mean noise
        var = sigma ** 2 * (1.0 + 1.0 / refs.shape[1])
        return -0.5 * d2 / var
    # per-reference distances
    d2 = ((x[:, None, None, :] - refs[None]) ** 2).sum(-1)   # (n, K, R)
    if aggregate == "max":
        d2 = d2.min(axis=2)
    elif aggregate == "mean2":
        d2 = np.sort(d2, axis=2)[:, :, :2].mean(axis=2)
    else:
        raise ValueError(aggregate)
    return -0.5 * d2 / (2.0 * sigma ** 2)


def fuse(scores_img, scores_dna, w_img: float, w_dna: float,
         query: str = "both") -> np.ndarray:
    if query == "img":
        return scores_img
    if query == "dna":
        return scores_dna
    tot = w_img + w_dna
    return (w_img * scores_img + w_dna * scores_dna) / tot


def _logsumexp(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))) \
        .squeeze(axis)


class Hierarchy:
    """Genus/family aggregation of library-species scores (tree evidence)."""

    def __init__(self, world: World, shuffle_tree=False, rng=None):
        self.world = world
        self.gen_of_known = world.gen_of_sp[world.known_ids].copy()
        self.fam_of_known = world.fam_of_sp[world.known_ids].copy()
        if shuffle_tree:  # wrong taxonomic text: permute genus labels
            self.gen_of_known = rng.permutation(self.gen_of_known)
            self.fam_of_known = self.gen_of_known // world.gen_per_fam

    def aggregate(self, sp_scores: np.ndarray):
        """Return (genus_scores (n,G), family_scores (n,F)) via logsumexp
        minus log child count (mean-field prior over children)."""
        w = self.world
        n = sp_scores.shape[0]
        gen_scores = np.full((n, w.n_gen), -1e18)
        for g in range(w.n_gen):
            cols = self.gen_of_known == g
            if cols.any():
                gen_scores[:, g] = _logsumexp(sp_scores[:, cols], axis=1) \
                    - math.log(cols.sum())
        fam_scores = np.full((n, w.n_fam), -1e18)
        for f in range(w.n_fam):
            cols = self.fam_of_known == f
            if cols.any():
                fam_scores[:, f] = _logsumexp(sp_scores[:, cols], axis=1) \
                    - math.log(cols.sum())
        return gen_scores, fam_scores


# --------------------------------------------------------------------------
# Policies: each returns predicted paths, list of tuples
#   (family, genus[, species]) or () for flat abstention with no placement.
# --------------------------------------------------------------------------
@dataclass
class GateParams:
    w_img: float = 0.5
    w_dna: float = 0.5
    tau_abs: float = -14.0    # absolute top-species loglik gate (novelty)
    tau_sp: float = 0.5       # species posterior within genus gate
    tau_gen: float = 0.5      # genus posterior within family gate
    tau_fam_abs: float = -1e18  # family absolute gate (stop above family)


def _softmax_rows(a):
    m = a.max(axis=1, keepdims=True)
    e = np.exp(a - m)
    return e / e.sum(axis=1, keepdims=True)


def predict_gates(world, hier: Hierarchy, sp_scores, p: GateParams):
    """Per-rank gates (evolved-tool style): species gate combines absolute
    evidence (novelty) and within-genus posterior; genus gate likewise."""
    gen_scores, fam_scores = hier.aggregate(sp_scores)
    fam_post = _softmax_rows(fam_scores)
    fam_hat = fam_scores.argmax(axis=1)
    paths = []
    for i in range(sp_scores.shape[0]):
        f = int(fam_hat[i])
        if fam_scores[i, f] < p.tau_fam_abs:
            paths.append((f,))
            continue
        gen_cols = np.where(np.arange(world.n_gen)
                             // world.gen_per_fam == f)[0]
        g_local = gen_scores[i, gen_cols]
        g = int(gen_cols[g_local.argmax()])
        gen_post = _softmax_rows(g_local[None])[0].max()
        if gen_post < p.tau_gen:
            paths.append((f,))
            continue
        sp_cols = np.where(hier.gen_of_known == g)[0]
        if len(sp_cols) == 0:
            paths.append((f, g))
            continue
        s_local = sp_scores[i, sp_cols]
        k = int(sp_cols[s_local.argmax()])
        sp_post = _softmax_rows(s_local[None])[0].max()
        if sp_scores[i, k] < p.tau_abs or sp_post < p.tau_sp:
            paths.append((f, g))
        else:
            paths.append((f, g, int(world.known_ids[k])))
    return paths


def predict_flat(world, sp_scores, tau: float):
    """MSP/kNN style: accept top species if score > tau, else abstain with
    no placement at all (DA credit only)."""
    top = sp_scores.argmax(axis=1)
    paths = []
    for i in range(sp_scores.shape[0]):
        sp = int(world.known_ids[top[i]])
        if sp_scores[i, top[i]] > tau:
            paths.append((int(world.fam_of_sp[sp]),
                          int(world.gen_of_sp[sp]), sp))
        else:
            paths.append(())
    return paths


def predict_climbing(world, hier: Hierarchy, sp_scores, tau: float):
    """HSC style: climb while the best child's posterior exceeds tau."""
    gen_scores, fam_scores = hier.aggregate(sp_scores)
    paths = []
    for i in range(sp_scores.shape[0]):
        f = int(fam_scores[i].argmax())
        gen_cols = np.where(np.arange(world.n_gen)
                             // world.gen_per_fam == f)[0]
        g_post = _softmax_rows(gen_scores[i, gen_cols][None])[0]
        g = int(gen_cols[g_post.argmax()])
        if g_post.max() < tau:
            paths.append((f,))
            continue
        sp_cols = np.where(hier.gen_of_known == g)[0]
        if len(sp_cols) == 0:
            paths.append((f, g))
            continue
        s_post = _softmax_rows(sp_scores[i, sp_cols][None])[0]
        if s_post.max() < tau:
            paths.append((f, g))
        else:
            sp = int(world.known_ids[sp_cols[s_post.argmax()]])
            paths.append((f, g, sp))
    return paths


def predict_always(world, sp_scores, depth: int):
    """Gaming baselines: always answer at fixed depth (1=family, 2=genus,
    3=species) using the top species' lineage; depth 0 = reject all."""
    top = sp_scores.argmax(axis=1)
    paths = []
    for i in range(sp_scores.shape[0]):
        if depth == 0:
            paths.append(())
            continue
        sp = int(world.known_ids[top[i]])
        full = (int(world.fam_of_sp[sp]), int(world.gen_of_sp[sp]), sp)
        paths.append(full[:depth])
    return paths


# --------------------------------------------------------------------------
# Metrics (paper definitions, 3-rank adaptation)
# --------------------------------------------------------------------------
def evaluate(world: World, q: Queries, paths) -> dict:
    seen = q.is_seen
    disc = ~seen
    seen_acc = np.mean([len(paths[i]) == 3 and paths[i][2] == q.sp[i]
                        for i in np.where(seen)[0]]) if seen.any() else 0.0
    da = eh = 0.0
    hpa = {0: [], 1: []}   # family, genus
    depth_err = []
    if disc.any():
        da_list, eh_list = [], []
        for i in np.where(disc)[0]:
            truth = world.truth_path(int(q.sp[i]))
            pred = paths[i]
            no_species = len(pred) < 3
            da_list.append(no_species)
            eh_list.append(tuple(pred) == tuple(truth))
            for r in (0, 1):
                if len(truth) > r:
                    hpa[r].append(no_species and len(pred) > r
                                  and pred[r] == truth[r])
            depth_err.append(len(pred) - len(truth))
        da, eh = float(np.mean(da_list)), float(np.mean(eh_list))
    hpa_f = float(np.mean(hpa[0])) if hpa[0] else 0.0
    hpa_g = float(np.mean(hpa[1])) if hpa[1] else 0.0
    ds = (da + eh + hpa_f + hpa_g) / 4.0
    j = 0.0 if seen_acc + ds == 0 else 2 * seen_acc * ds / (seen_acc + ds)
    return dict(seen_acc=float(seen_acc), da=da, eh=eh, hpa_fam=hpa_f,
                hpa_gen=hpa_g, ds=ds, j=j,
                mean_depth_err=float(np.mean(depth_err)) if depth_err else 0.0)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank AUC of scores for positive labels."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores), float)
    ranks[order] = np.arange(len(scores))
    # average ranks for ties (rare with floats; keep simple)
    pos = labels.astype(bool)
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos - 1) / 2)
                 / (n_pos * n_neg))


# --------------------------------------------------------------------------
# Harness self-improvement (evolution over gate parameters)
# --------------------------------------------------------------------------
@dataclass
class HarnessNode:
    params: GateParams
    j_evo: float
    parent: int = -1


def _score_params(world, hier, s_img, s_dna, q, p: GateParams,
                  query="both") -> float:
    fused = fuse(s_img, s_dna, p.w_img, p.w_dna, query)
    return evaluate(world, q, predict_gates(world, hier, fused, p))["j"]


def evolve_harness(world, hier, s_img, s_dna, q_evo, init: GateParams,
                   rounds=8, rng=None, query="both",
                   parent_rule="best") -> tuple[GateParams, list[HarnessNode]]:
    """Each round proposes a revision of a parent chosen from the history
    graph ('best' = highest evolution J so far, 'last' = greedy chain),
    evaluates it on the evolution queries, and appends it whether or not it
    improves.  Returns the best-on-evolution harness and the history."""
    rng = rng or np.random.default_rng(0)
    history = [HarnessNode(init, _score_params(world, hier, s_img, s_dna,
                                               q_evo, init, query))]
    for _ in range(rounds):
        if parent_rule == "best":
            parent = int(np.argmax([h.j_evo for h in history]))
        else:
            parent = len(history) - 1
        base = history[parent].params
        cand = GateParams(
            w_img=float(np.clip(base.w_img + rng.normal(0, 0.25), 0.02, 2)),
            w_dna=float(np.clip(base.w_dna + rng.normal(0, 0.25), 0.02, 2)),
            tau_abs=float(base.tau_abs + rng.normal(0, 1.5)),
            tau_sp=float(np.clip(base.tau_sp + rng.normal(0, 0.12), 0, 0.99)),
            tau_gen=float(np.clip(base.tau_gen + rng.normal(0, 0.12), 0, 0.99)),
            tau_fam_abs=base.tau_fam_abs,
        )
        history.append(HarnessNode(
            cand, _score_params(world, hier, s_img, s_dna, q_evo, cand,
                                query), parent=parent))
    best = history[int(np.argmax([h.j_evo for h in history]))]
    return best.params, history


def tune_threshold(world, hier, sp_scores, q, kind="flat",
                   grid=None) -> tuple[float, float]:
    """Oracle-ish threshold tuning on the given queries (upper bound when
    the given queries are the test set)."""
    if grid is None:
        grid = np.linspace(-40, 0, 81) if kind == "flat" \
            else np.linspace(0.05, 0.99, 40)
    best_tau, best_j = None, -1.0
    for tau in grid:
        paths = predict_flat(world, sp_scores, tau) if kind == "flat" \
            else predict_climbing(world, hier, sp_scores, tau)
        j = evaluate(world, q, paths)["j"]
        if j > best_j:
            best_tau, best_j = float(tau), j
    return best_tau, best_j
