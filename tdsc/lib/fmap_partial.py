"""Locate-then-control under full-coordinate permutation (step 5).

New module.  Nothing here changes the behaviour of any existing lib entry point;
it reuses lib/fmap.py (conv_int, out_size, block_stride, the feature-map
quantiser), lib/lta_run.py (run_lta), lib/session.py (unapply_perm,
find_separating_anchor), lib/resnet20.py (IntResNet20) and lib/verify.py.

Why this module exists.  `REPORT_step4.md` Section 5 concludes that a permutation
of all C_out * H * W output coordinates breaks the sequential attack, because no
input map makes all C_out * H * W reply values distinct, so a recovered layer
cannot serve as a frame probe.  That measures whether the FULL frame can be
resolved.  The attack does not need the full frame: it needs enough located
coordinates to write the next round's query, and it may choose which ones.

The locate step.  The client sends a map that is zero except at a few pixels.  It
knows the layer's matrix in its own canonical row order, so it can predict the
whole true output vector up to that row relabelling; every coordinate whose
predicted value is unique in the predicted multiset is located, i.e. the client
learns which reply position holds it.  With a sparse map almost every coordinate
carries the bias, so only the few informative coordinates are candidates and the
birthday condition applies to `n = (informative coordinates)`, not to
`N = C_out * H * W`.

The control step.  sigma acts on the whole reply, so placing a value at a located
reply position puts it at exactly the intended true coordinate, and the unlocated
positions carry a constant (zero), whose placement is therefore irrelevant.

Frame algebra.  A round with input frame `g` receives the client-frame vector `x`
and forms the true-frame input `xt` with `xt[sigma_g[i]] = x[i]`; the reply of the
round that produced `g` is `y[i] = v[sigma_g[i]]`.  If canonical channel `c` of
that layer is true channel `Pchan[c]`, the canonical coordinate `(c, q)` is the
true coordinate `(Pchan[c], q)` -- the spatial index is not relabelled, only the
channels are, because the client's ambiguity is a row permutation of the matrix.
Hence `pred[c, q] = v_true[Pchan[c], q]` and matching a unique predicted value
against the reply gives `i = sigma_g^{-1}(Pchan[c], q)`, which is precisely the
reply position the client must write to put a value at canonical `(c, q)`.
"""
import time
from collections import Counter
import numpy as np

from .fmap import conv_int, out_size, block_stride
from .qat import certified_probe_max
from .session import unapply_perm


# --------------------------------------------------------------- geometry
def placements(H, W=None):
    """The placement lattice PL(H, W).

    Two properties make this set the right one to carry along a chain:

    * every p in PL is reachable from itself under a stride-1 3x3 convolution, so
      a single-pixel probe at p locates p again in the next layer's frame;
    * the stride-2 pullback of PL(H, W) is exactly PL(H/2, W/2), so the set
      survives the two stride-2 transitions of ResNet-20 without growing.

    It also contains, for a stride-1 3x3 kernel, one interior placement (1, 1)
    where all nine taps respond and the four corners, whose tap-membership
    patterns are pairwise distinct (see `tap_membership_patterns`), and, for a
    stride-2 kernel, pixels of all four parities, which is what covers the nine
    taps there.
    """
    W = H if W is None else W
    cand = [(0, 0), (0, 1), (1, 0), (1, 1), (0, W - 1), (1, W - 1),
            (H - 1, 0), (H - 1, 1), (H - 1, W - 1)]
    out = []
    for p in cand:
        if 0 <= p[0] < H and 0 <= p[1] < W and p not in out:
            out.append(p)
    return out


def reach(p, stride, k, Ho, Wo):
    """[(y, x, tap)] output positions, with the kernel tap, that input pixel p
    feeds under a stride-`stride` k x k convolution with `same` zero padding."""
    r, s = int(p[0]), int(p[1])
    rad = k // 2
    out = []
    for a in range(k):
        na = r + rad - a
        if na % stride:
            continue
        y = na // stride
        if not (0 <= y < Ho):
            continue
        for b in range(k):
            nb = s + rad - b
            if nb % stride:
                continue
            x = nb // stride
            if 0 <= x < Wo:
                out.append((y, x, a * k + b))
    return out


def taps_of(p, stride, k, Ho, Wo):
    return sorted(set(t for (_, _, t) in reach(p, stride, k, Ho, Wo)))


def tap_membership_patterns(H, W, stride, k, pls=None):
    """tap -> tuple of the placements in which it responds."""
    Ho, Wo = out_size(H, stride), out_size(W, stride)
    pls = placements(H, W) if pls is None else pls
    pat = {}
    for t in range(k * k):
        pat[t] = tuple(i for i, p in enumerate(pls)
                       if t in taps_of(p, stride, k, Ho, Wo))
    return pat


def sparse_map(C_in, H, W, pixels):
    """pixels: {(y, x): value vector of length C_in}."""
    x = np.zeros((C_in, H, W), dtype=np.int64)
    for (y, xx), v in pixels.items():
        x[:, int(y), int(xx)] = np.asarray(v, dtype=np.int64)
    return x


# --------------------------------------------------------------- locate
def locate(pred, reply):
    """Match the client's predicted canonical values against the ordered reply.

    Returns (loc, multiset_ok, n_unique) where loc[j] is the reply position of
    canonical coordinate j, or -1 when the predicted value of j is not unique in
    the predicted multiset.  The located coordinates are exactly those with a
    unique predicted value; for them the match is forced whenever the reply
    multiset equals the predicted multiset.
    """
    pred = np.asarray(pred, dtype=np.int64)
    reply = np.asarray(reply, dtype=np.int64)
    uniq, inv, cnt = np.unique(pred, return_inverse=True, return_counts=True)
    mask = cnt[inv] == 1
    order = np.argsort(reply, kind="stable")
    ys = reply[order]
    loc = np.full(pred.size, -1, dtype=np.int64)
    if mask.any():
        idx = np.searchsorted(ys, pred[mask])
        good = idx < ys.size
        idx2 = np.clip(idx, 0, max(0, ys.size - 1))
        good = good & (ys[idx2] == pred[mask])
        sel = np.nonzero(mask)[0][good]
        loc[sel] = order[idx2[good]]
    ok = bool(np.array_equal(np.sort(pred), ys))
    return loc, ok, int(mask.sum())


def multiset_counts(vals):
    u, c = np.unique(np.asarray(vals, dtype=np.int64), return_counts=True)
    return u, c


def subtract_multiset(y, bg_vals, bg_cnts):
    """Remove the multiset (bg_vals, bg_cnts) from y.  Returns (kept, leftover),
    leftover being the number of background entries that were not found."""
    y = np.asarray(y, dtype=np.int64)
    uy, cy = np.unique(y, return_counts=True)
    idx = np.searchsorted(uy, bg_vals)
    idx2 = np.clip(idx, 0, max(0, uy.size - 1))
    match = (idx < uy.size) & (uy[idx2] == bg_vals)
    take = np.zeros(uy.size, dtype=np.int64)
    np.add.at(take, idx2[match], bg_cnts[match])
    take = np.minimum(take, cy)
    leftover = int(bg_cnts.sum() - take.sum())
    kept = np.repeat(uy, cy - take)
    return kept, leftover


# --------------------------------------------------------------- round graph
class FRound:
    """One server round of the feature-map protocol.

    inputs[i]: {"kind": "new"/"ret", "W", "in_shape", "stride", "k",
                "frame": group id or -1, "src": (round, input index),
                "pool": bool}
    The reply is a permutation of the flattened C_out x Ho x Wo output (or of the
    10 logits for the final round), under one sigma per group per session.
    """

    def __init__(self, name, group, out_shape, b, inputs, unshuffled=False,
                 role=""):
        self.name = name
        self.group = int(group)
        self.out_shape = tuple(int(v) for v in out_shape)
        self.b = np.asarray(b, dtype=np.int64)
        self.inputs = inputs
        self.unshuffled = bool(unshuffled)
        self.role = role
        self.m = int(np.prod(self.out_shape))
        self.n_new = sum(1 for s in inputs if s["kind"] == "new")

    def bias_flat(self):
        if len(self.out_shape) == 1:
            return self.b.copy()
        return np.repeat(self.b, self.out_shape[1] * self.out_shape[2])


def apply_input(spec, xmap, out_shape):
    if spec.get("pool"):
        pooled = np.rint(np.asarray(xmap, dtype=np.float64).mean(axis=(1, 2)))
        return spec["W"] @ pooled.astype(np.int64)
    C_out = out_shape[0]
    return conv_int(xmap, spec["W"], np.zeros(C_out, dtype=np.int64),
                    spec["stride"], spec["k"]).reshape(-1)


def build_r3_rounds(net, H0=32):
    """The R3 round graph of a quantised ResNet-20 on the feature-map interface.

    R3 is the hardest residual mode of step 4: the server returns
    sigma(F(x) + S(x)) in one round and retains x from the block's first round.
    """
    rounds = []
    meta = []
    g = 0
    C = net.stem["W"].shape[0]
    rounds.append(FRound("conv1", g, (C, H0, H0), net.stem["b"],
                         [{"kind": "new", "W": net.stem["W"],
                           "in_shape": (net.stem["W"].shape[1] // 9, H0, H0),
                           "stride": 1, "k": 3, "frame": -1}], role="conv"))
    meta.append({"layer": "conv1", "round": 0, "group": g, "kind": "conv",
                 "eta": net.stem["eta"]})
    in_group, H = g, H0
    for blk in net.blocks:
        st = block_stride(blk["name"])
        Ho = out_size(H, st)
        g += 1
        g1 = g
        ra = len(rounds)
        rounds.append(FRound(blk["name"] + ".conv1", g1,
                             (blk["C_out"], Ho, Ho), blk["b1"],
                             [{"kind": "new", "W": blk["W1"],
                               "in_shape": (blk["C_in"], H, H),
                               "stride": st, "k": 3, "frame": in_group}],
                             role="conv"))
        meta.append({"layer": blk["name"] + ".conv1", "round": ra, "group": g1,
                     "kind": "conv", "eta": blk["eta1"]})
        g += 1
        g2 = g
        rb = len(rounds)
        rounds.append(FRound(blk["name"] + ".conv2+shortcut", g2,
                             (blk["C_out"], Ho, Ho), blk["b2"] + blk["bs"],
                             [{"kind": "new", "W": blk["W2"],
                               "in_shape": (blk["C_out"], Ho, Ho),
                               "stride": 1, "k": 3, "frame": g1},
                              {"kind": "ret", "W": blk["S"],
                               "in_shape": (blk["C_in"], H, H),
                               "stride": st, "k": 1, "src": (ra, 0)}],
                             role="sum"))
        meta.append({"layer": blk["name"] + ".shortcut", "round": rb,
                     "group": g2, "kind": "shortcut", "vary_round": ra,
                     "primary_round": rb})
        meta.append({"layer": blk["name"] + ".conv2", "round": rb, "group": g2,
                     "kind": "conv2", "retained_round": ra,
                     "eta": blk["eta"]})
        in_group, H = g2, Ho
    g += 1
    rf = len(rounds)
    rounds.append(FRound("fc", g, (net.fc["W"].shape[0],), net.fc["b"],
                         [{"kind": "new", "W": net.fc["W"],
                           "in_shape": (net.fc["W"].shape[1], H, H),
                           "stride": 1, "k": 1, "frame": in_group,
                           "pool": True}], unshuffled=True, role="fc"))
    meta.append({"layer": "fc", "round": rf, "group": g, "kind": "fc"})
    return rounds, meta


class PartialOracle:
    """Session oracle with a fresh uniform permutation of ALL output coordinates
    per group per session.  Replies are ordered; one query per round per session.

    The deterministic map (true-frame inputs) -> output is memoised on a digest of
    the inputs; the session randomness (the permutations and the noise) is drawn
    outside the cache, so the cache cannot change the distribution of any reply.
    Replies the client never reads are evaluated (and counted) but not permuted.
    """

    def __init__(self, rounds, A, noise_fn, rng, longdouble=True,
                 message_max=None):
        self.rounds = rounds
        self.A = int(A)
        self.message_max = self.A if message_max is None else int(message_max)
        if self.message_max < self.A:
            raise ValueError("message_max cannot be smaller than activation_max")
        self.noise_fn = noise_fn
        self.rng = rng
        self.R = len(rounds)
        self.longdouble = bool(longdouble)
        self.groups = sorted(set(r.group for r in rounds))
        self.group_m = {r.group: r.m for r in rounds}
        self.group_unshuffled = {}
        for r in rounds:
            self.group_unshuffled[r.group] = (
                self.group_unshuffled.get(r.group, True) and r.unshuffled)
        self.n_sessions = 0
        self.n_round_evaluations = 0
        self.n_replies_read = 0
        self.n_rounding_failures = 0
        self.inadmissible_entries = 0
        self.cache_hits = 0
        self._cache = [dict() for _ in range(self.R)]
        self._seen = [dict() for _ in range(self.R)]

    @property
    def rounding_exact(self):
        return self.n_rounding_failures == 0

    def _digest(self, true_maps):
        import hashlib
        h = hashlib.blake2b(digest_size=16)
        for v in true_maps:
            h.update(np.ascontiguousarray(v).tobytes())
            h.update(b"|")
        return h.digest()

    def eval_round(self, r, true_maps):
        key = self._digest(true_maps)
        hit = self._cache[r].get(key)
        if hit is not None:
            self.cache_hits += 1
            return hit
        spec = self.rounds[r]
        v = spec.bias_flat()
        for s, xm in zip(spec.inputs, true_maps):
            if not np.any(xm):
                continue
            v = v + apply_input(s, xm, spec.out_shape)
        seen = self._seen[r]
        if seen.pop(key, 0):
            self._cache[r][key] = v
        else:
            if len(seen) > 4096:
                seen.clear()
            seen[key] = 1
        return v

    def session(self):
        self.n_sessions += 1
        return PartialSession(self)


class PartialSession:
    def __init__(self, oracle):
        self.o = oracle
        self.sigmas = {}
        self.r = 0
        self.stored = {}

    def _sigma(self, g):
        s = self.sigmas.get(g)
        if s is None:
            m = self.o.group_m[g]
            s = (np.arange(m, dtype=np.int64) if self.o.group_unshuffled[g]
                 else self.o.rng.permutation(m))
            self.sigmas[g] = s
        return s

    def round(self, vectors, read=True):
        """vectors: one client-frame FLAT vector per "new" input."""
        o = self.o
        r = self.r
        if r >= o.R:
            raise RuntimeError("session already used all %d rounds" % o.R)
        spec = o.rounds[r]
        vectors = list(vectors)
        if len(vectors) != spec.n_new:
            raise ValueError("round %d expects %d new inputs, got %d"
                             % (r, spec.n_new, len(vectors)))
        true_maps = []
        k = 0
        for i, s in enumerate(spec.inputs):
            if s["kind"] == "new":
                x = np.asarray(vectors[k], dtype=np.int64).ravel()
                k += 1
                o.inadmissible_entries += int(
                    np.sum((x < 0) | (x > o.message_max)))
                gfr = s["frame"]
                xt = x if gfr < 0 else unapply_perm(self._sigma(gfr), x)
                xm = xt.reshape(s["in_shape"])
                self.stored[(r, i)] = xm
                true_maps.append(xm)
            else:
                true_maps.append(self.stored[s["src"]])
        v = o.eval_round(r, true_maps)
        o.n_round_evaluations += 1
        self.r += 1
        if not read:
            return None
        o.n_replies_read += 1
        permuted = v[self._sigma(spec.group)]
        dt = np.longdouble if o.longdouble else np.float64
        obs = permuted.astype(dt) + o.noise_fn(permuted.size).astype(dt)
        y = np.rint(obs).astype(np.int64)
        if not np.array_equal(y, permuted):
            o.n_rounding_failures += 1
        return y


# --------------------------------------------------------------- attack
class PartialAttack:
    """Frame-tracked attack with a PARTIAL frame.

    A probe installed at round r is a sparse client map together with the whole
    predicted canonical output vector.  In every session the probe's reply is
    matched against that prediction; the coordinates whose predicted value is
    unique are located, and a later round whose input lives in that group may
    write to those coordinates only.  Unlocated positions carry zero.
    """

    def __init__(self, oracle, A, rng):
        self.o = oracle
        self.A = int(A)
        self.rng = rng
        self.probes = {}
        self.probe_factories = {}
        self.probe_variants = {}
        self.probe_rounds = 0
        self.probe_multiset_failures = 0
        self.frame_unavailable = 0
        self.missing_coordinate_events = 0
        self.missing_coordinates = 0
        self.located_samples = []

    # -- writing a client-frame vector
    def _canonical_flat(self, spec, plan):
        d = int(np.prod(spec["in_shape"]))
        if plan[0] == "zero":
            return np.zeros(d, dtype=np.int64)
        if plan[0] == "const":
            return np.full(d, int(plan[1]), dtype=np.int64)
        if plan[0] == "pixels":
            return sparse_map(
                spec["in_shape"][0], spec["in_shape"][1],
                spec["in_shape"][2], plan[1]).reshape(-1)
        if plan[0] == "canonmap":
            return np.asarray(plan[1], dtype=np.int64).reshape(-1)
        raise ValueError("unknown plan %r" % (plan,))

    def _client_vector(self, spec, plan, loc, exchangeable_classes=None):
        d = int(np.prod(spec["in_shape"]))
        if plan[0] == "zero":
            return np.zeros(d, dtype=np.int64)
        if plan[0] == "const":
            return np.full(d, int(plan[1]), dtype=np.int64)
        if plan[0] == "pixels":
            cmap = sparse_map(spec["in_shape"][0], spec["in_shape"][1],
                              spec["in_shape"][2], plan[1])
        elif plan[0] == "canonmap":
            cmap = np.asarray(plan[1], dtype=np.int64).reshape(spec["in_shape"])
        else:
            raise ValueError("unknown plan %r" % (plan,))
        flat = cmap.reshape(-1)
        g = spec["frame"]
        if g < 0:
            return flat
        if loc is None or g not in loc:
            self.frame_unavailable += 1
            return np.zeros(d, dtype=np.int64)
        classes = (() if exchangeable_classes is None
                   else exchangeable_classes.get(g, ()))
        L = loc[g]
        checked = set()
        for members in classes:
            members = tuple(int(index) for index in members)
            if members in checked:
                continue
            checked.add(members)
            values = flat[np.asarray(members, dtype=np.int64)]
            if not bool(np.all(values == values[0])):
                raise RuntimeError(
                    "downstream write is not constant on an exchangeable class")
            if values[0] != 0 and np.any(
                    L[np.asarray(members, dtype=np.int64)] < 0):
                raise RuntimeError(
                    "exchangeable class is not isolated in the installed probe")
        out = np.zeros(d, dtype=np.int64)
        need = np.nonzero(flat != 0)[0]
        if need.size:
            pos = L[need]
            ok = pos >= 0
            out[pos[ok]] = flat[need[ok]]
            nb = int(np.sum(~ok))
            if nb:
                self.missing_coordinate_events += 1
                self.missing_coordinates += nb
        return out

    def run_session(self, plans, observe):
        """Execute one session with per-query probe variants on recovered frames."""
        session_plans = {int(round_index): list(value)
                         for round_index, value in plans.items()}
        selected_probes = {}
        for q in range(int(observe) - 1, -1, -1):
            output_group = self.o.rounds[q].group
            next_round = self.o.rounds[q + 1]
            next_plans = session_plans.get(q + 1)
            if next_plans is None:
                next_plans = [("zero",)] * next_round.n_new
            news = [spec for spec in next_round.inputs if spec["kind"] == "new"]
            needed = []
            for input_spec, plan in zip(news, next_plans):
                if input_spec["frame"] != output_group:
                    continue
                needed.extend(np.flatnonzero(
                    self._canonical_flat(input_spec, plan)).tolist())
            needed = tuple(sorted(set(int(index) for index in needed)))
            if not needed:
                continue
            default = self.probes.get(q)
            probe = default
            if (q in self.probe_factories and default is not None
                    and not bool(np.all(default["locatable"][list(needed)]))):
                key = (int(q), needed)
                probe = self.probe_variants.get(key)
                if probe is None:
                    probe = self.probe_factories[q](needed)
                    self.probe_variants[key] = probe
            if probe is None:
                continue
            if q not in session_plans:
                session_plans[q] = probe["plans"]
                selected_probes[q] = probe

        sess = self.o.session()
        loc = {}
        exchangeable_classes = {}
        out = None
        for q in range(self.o.R):
            spec = self.o.rounds[q]
            pl = session_plans.get(q)
            probe = selected_probes.get(q)
            use_probe = probe is not None
            if pl is None:
                if q in self.probes and q < observe:
                    probe = self.probes[q]
                    pl = probe["plans"]
                    use_probe = True
                else:
                    pl = [("zero",)] * spec.n_new
            news = [s for s in spec.inputs if s["kind"] == "new"]
            vecs = [self._client_vector(
                s, p, loc, exchangeable_classes) for s, p in zip(news, pl)]
            read = use_probe or (q == observe)
            y = sess.round(vecs, read=read)
            if q == observe:
                out = y
            if use_probe:
                self.probe_rounds += 1
                L, ok, _nuniq = locate(probe["pred"], y)
                if not ok:
                    self.probe_multiset_failures += 1
                classes = tuple(probe.get("exchangeable_classes", ()))
                for members in classes:
                    members = tuple(sorted(set(int(index) for index in members)))
                    if len(members) <= 1:
                        continue
                    value = int(probe["pred"][members[0]])
                    predicted_bucket = tuple(int(index) for index in
                                             np.flatnonzero(
                                                 probe["pred"] == value))
                    if predicted_bucket != members:
                        continue
                    reply_bucket = np.flatnonzero(y == value)
                    if reply_bucket.size != len(members):
                        continue
                    L[np.asarray(members, dtype=np.int64)] = np.sort(
                        reply_bucket)
                loc[spec.group] = L
                exchangeable_classes[spec.group] = classes
        return out

    def install_probe(self, r, plans, pred, exchangeable_classes=None):
        pred = np.asarray(pred, dtype=np.int64)
        uniq, inv, cnt = np.unique(pred, return_inverse=True,
                                  return_counts=True)
        mask = cnt[inv] == 1
        classes = []
        for members in exchangeable_classes or ():
            cls = tuple(sorted(set(int(index) for index in members)))
            if len(cls) > 1 and cls not in classes:
                classes.append(cls)
        self.probes[r] = {"plans": plans, "pred": pred, "locatable": mask,
                          "n_locatable": int(mask.sum()),
                          "exchangeable_classes": tuple(classes)}
        return self.probes[r]

    def register_probe_factory(self, r, factory):
        self.probe_factories[int(r)] = factory


class IsolatedChannel:
    """lib.lta.Channel-compatible adapter.

    One LTA query is one session in which input `vary_input` of round
    `vary_round` carries the client's canonical map built from the query vector,
    and round `observe`'s reply is reduced to the informative multiset by
    subtracting the predicted background multiset.
    """

    def __init__(self, W_stack, b_stack, A, attack, vary_round, vary_input,
                 observe, plans, embed, bg_vals, bg_cnts, n_expected):
        self.W = np.ascontiguousarray(W_stack, dtype=np.int64)
        self.b = np.ascontiguousarray(b_stack, dtype=np.int64)
        self.m, self.d = self.W.shape
        self.A = int(A)
        self.attack = attack
        self.vary_round = int(vary_round)
        self.vary_input = int(vary_input)
        self.observe = int(observe)
        self.plans = {k: list(v) for k, v in plans.items()}
        self.embed = embed
        self.bg_vals = bg_vals
        self.bg_cnts = bg_cnts
        self.n_expected = int(n_expected)
        self.n_queries = 0
        self.inadmissible_query_entries = 0
        self.isolation_failures = 0
        self.isolation_leftover = 0
        self.backend = None
        self.anchor_responses = []
        self._x0 = None
        self._base = None

    def exact(self, x):
        return self.W @ np.asarray(x, dtype=np.int64) + self.b

    def raw_query(self, x):
        x = np.asarray(x, dtype=np.int64)
        self.inadmissible_query_entries += int(np.sum((x < 0) | (x > self.A)))
        pl = {k: list(v) for k, v in self.plans.items()}
        row = list(pl[self.vary_round])
        row[self.vary_input] = self.embed(x)
        pl[self.vary_round] = row
        return self.attack.run_session(pl, self.observe)

    def query(self, x):
        self.n_queries += 1
        y = self.raw_query(x)
        kept, leftover = subtract_multiset(y, self.bg_vals, self.bg_cnts)
        if leftover or kept.size != self.n_expected:
            self.isolation_failures += 1
            self.isolation_leftover += int(leftover)
        if kept.size != self.n_expected:
            if kept.size > self.n_expected:
                kept = kept[:self.n_expected]
            else:
                kept = np.concatenate(
                    [kept, np.zeros(self.n_expected - kept.size, np.int64)])
        return kept

    def prepare_anchor(self, x0):
        self._x0 = np.asarray(x0, dtype=np.int64)
        self._base = self.exact(self._x0)

    def set_anchor(self, x0):
        self.prepare_anchor(x0)
        y = self.query(x0)
        self.anchor_responses.append((np.asarray(x0).copy(), y.copy()))
        return y

    def query_step(self, j, t):
        x = self._x0.copy()
        x[j] += t
        return self.query(x)

    @property
    def rounding_exact(self):
        return self.attack.o.rounding_exact

    @property
    def n_rounding_failures(self):
        return self.attack.o.n_rounding_failures


# --------------------------------------------------------------- helpers
def sequential_lta_channel_subsets(dimension, first_size=16, later_size=8):
    """Fixed low-bit column schedule; its maximum unknown support is bounded."""
    dimension = int(dimension)
    if dimension <= 0 or int(first_size) <= 0 or int(later_size) <= 0:
        raise ValueError("invalid sequential LTA subset schedule")
    first = min(dimension, int(first_size))
    subsets = [np.arange(0, first, dtype=np.int64)]
    subsets.extend(
        np.arange(start, min(start + int(later_size), dimension),
                  dtype=np.int64)
        for start in range(first, dimension, int(later_size)))
    return subsets


def sequential_lta_query_bound(subsets, line_steps):
    """Worst-case queries from the bounded anchor and linkage-pass loops."""
    return int(sum(26 + 6 * int(line_steps) * int(len(subset))
                   for subset in subsets))


def merge_certified_affine_subset(prefix_weights, prefix_biases,
                                  subset_weights, subset_identifiers,
                                  identifier_code):
    """Join one certified column subset to previously certified affine rows.

    ``identifier_code`` is accepted only when it separates every distinct
    certified prefix type.  Equal identifiers may therefore contain only
    tensor-identical prefixes, so pairing their new suffix rows in a stable
    lexicographic order cannot change the multiset of complete affine rows.
    """
    prefix_weights = np.asarray(prefix_weights, dtype=np.int64)
    prefix_biases = np.asarray(prefix_biases, dtype=np.int64)
    subset_weights = np.asarray(subset_weights, dtype=np.int64)
    subset_identifiers = np.asarray(subset_identifiers, dtype=np.int64)
    identifier_code = np.asarray(identifier_code, dtype=np.int64)
    if (prefix_weights.ndim != 2 or subset_weights.ndim != 2
            or prefix_weights.shape[0] != prefix_biases.size
            or subset_weights.shape[0] != subset_identifiers.size
            or prefix_weights.shape[1] != identifier_code.size):
        raise ValueError("incompatible sequential LTA subset shapes")
    if not affine_code_is_injective(
            list(prefix_weights), list(prefix_biases), identifier_code):
        raise RuntimeError("sequential LTA identifier is not injective")
    expected = prefix_biases + prefix_weights @ identifier_code
    expected_groups = {}
    observed_groups = {}
    for index, value in enumerate(expected):
        expected_groups.setdefault(int(value), []).append(int(index))
    for index, value in enumerate(subset_identifiers):
        observed_groups.setdefault(int(value), []).append(int(index))
    if {value: len(indices) for value, indices in expected_groups.items()} != {
            value: len(indices) for value, indices in observed_groups.items()}:
        raise RuntimeError("sequential LTA identifier multiplicities disagree")
    merged = np.zeros(
        (prefix_weights.shape[0],
         prefix_weights.shape[1] + subset_weights.shape[1]),
        dtype=np.int64)
    merged[:, :prefix_weights.shape[1]] = prefix_weights
    for value, target_indices in expected_groups.items():
        source_indices = observed_groups[value]
        source_indices = sorted(
            source_indices,
            key=lambda index: tuple(int(entry) for entry in
                                    subset_weights[index].tolist()))
        target_indices = sorted(target_indices)
        for target, source in zip(target_indices, source_indices):
            merged[target, prefix_weights.shape[1]:] = subset_weights[source]
    return merged, prefix_biases.copy()


def declared_lta_probe_range(activation_max, line_steps, accumulator_bits,
                             dimension, weight_bits, background_absmax,
                             coefficient_bound_available=True):
    """Return the predeclared E1 line-tracking probe range.

    Main-path integer coefficients are bounded by the public weight width.  When
    that bound does not cover a rescaled coefficient (notably a shortcut), the
    extractor retains the honest activation range unless another public bound is
    supplied.  The returned formula is identical for every layer and P value.
    """
    activation_max = int(activation_max)
    line_steps = int(line_steps)
    if not accumulator_bits or not coefficient_bound_available:
        return {
            "query_max": activation_max,
            "derived_query_max": None,
            "coefficient_bound": None,
            "background_absmax": int(background_absmax),
            "classification": "tag-range",
        }
    coefficient_bound = (1 << (int(weight_bits) - 1)) - 1
    derived = certified_probe_max(
        accumulator_bits, dimension, coefficient_bound, background_absmax)
    query_max = max(activation_max, int(derived))
    if query_max < 2 * line_steps:
        query_max = activation_max
    if query_max > activation_max:
        signed_limit = (1 << (int(accumulator_bits) - 1)) - 1
        if (int(background_absmax)
                + int(dimension) * coefficient_bound * query_max
                > signed_limit):
            raise AssertionError("declared probe range does not fit accumulator")
    return {
        "query_max": int(query_max),
        "derived_query_max": int(derived),
        "coefficient_bound": int(coefficient_bound),
        "background_absmax": int(background_absmax),
        "classification": (
            "extractor-change" if query_max > activation_max else "tag-range"),
    }


def frame_probe_permitted(probe_range_bits, assembly_info):
    """Whether a frame probe may be built from this assembly.

    Under a signed reply width the probe values are bounded by the assembled
    tensor.  An uncertified assembly may leave zero rows, so the bound would
    not hold for the true layer and the reply could overflow.
    """
    return (not probe_range_bits
            or bool(assembly_info.get("assignment_certified")))


def retry_redoes_layer(item, record, signed_replies=False):
    """Whether a probe retry must redo the whole layer, not only the probe.

    Under a signed reply width a block conv1 probe is retained by the next
    round's shortcut and must be drawn under the retained-shortcut bound
    ladder, which only the full handler applies.
    """
    return (item["kind"] != "conv"
            or bool(record.get("probe_skipped_uncertified_assembly"))
            or bool(signed_replies and str(item["layer"]).endswith(".conv1")))


def retry_budget(repair_attempts, record):
    """Retries allowed for a record.

    A record whose assembly was uncertified (no probe was sent) gets twice
    the ordinary budget: each attempt is a fresh membership search, and a
    held-out run would otherwise stop on a layer that a further search
    certifies.
    """
    budget = int(repair_attempts)
    if record.get("probe_skipped_uncertified_assembly"):
        budget *= 2
    return budget


TRAIL_KEYS = ("probe_verified", "probe_skipped_uncertified_assembly",
              "probe_located_needed", "probe_needed_coordinates",
              "rows_still_ambiguous", "exact_up_to_row_perm",
              "sessions_used", "isolation_failures")


def attempt_trail_entry(attempt, record):
    """Compact description of an attempt that a retry replaces."""
    entry = {"attempt": int(attempt)}
    for key in TRAIL_KEYS:
        value = record.get(key)
        if isinstance(value, (bool, int, float, str)) or value is None:
            if key in record:
                entry[key] = value
        elif hasattr(value, "item"):
            entry[key] = value.item()
    return entry


def merge_omission_edges(ledger, edges):
    """Add omitted-column edges to ``ledger`` (a dict keyed by edge id).

    A layer that is redone describes the same omitted columns again; an
    identical edge is kept once.  The same identifier with a different
    description means two attempts disagree about the frame, and is refused.
    """
    for edge in edges:
        edge_id = str(edge["edge_id"])
        previous = ledger.get(edge_id)
        if previous is not None and previous != edge:
            raise RuntimeError(
                "conflicting omission metadata for edge %s" % edge_id)
        ledger[edge_id] = edge
    return ledger


def retained_shortcut_bound_ladder(probe_range_bits, weight_bits, A,
                                   live_count, shortcut_W, shortcut_b,
                                   shortcut_stride, layer):
    """Retained-shortcut bounds to try for a block conv1 frame probe.

    The block input is retained by the shortcut of the next round.  Leave
    room for later conv2 line tracking and membership: identity blocks keep
    the single margin A, because their block-input probe also diversifies
    the residual output used to locate the next frame; projection (stride-2)
    blocks try margins 8A, 4A, 2A and finally A.  When the shortcut bias
    alone leaves no such margin, no bounded probe exists and the layer is
    refused before any probe is sent.
    """
    unit = int(A) * ((1 << (int(weight_bits) - 1)) - 1) * int(live_count)
    projection = bool(int(shortcut_stride) > 1)
    bias_max = int(np.abs(np.asarray(shortcut_b)).max())
    ladder = []
    for multiple in ((8, 4, 2, 1) if projection else (1,)):
        limit = ((1 << (int(probe_range_bits) - 1)) - 1 - multiple * unit)
        if bias_max <= limit:
            ladder.append((
                np.asarray(shortcut_W, dtype=np.int64),
                np.asarray(shortcut_b, dtype=np.int64),
                int(shortcut_stride), int(limit)))
    if not ladder:
        raise RuntimeError(
            "%s: the retained shortcut bias %d leaves no signed headroom "
            "for a bounded frame probe" % (layer, bias_max))
    return ladder


def _affine_type(intercept, slope):
    row = np.ascontiguousarray(slope, dtype=np.int64)
    return int(intercept), row.tobytes()


def affine_code_is_injective(slopes, intercepts, code):
    """Hash-test separation of distinct affine types in linear time."""
    code = np.asarray(code, dtype=np.int64)
    labels = {}
    for slope, intercept in zip(slopes, intercepts):
        key = _affine_type(intercept, slope)
        value = int(intercept) + int(np.dot(np.asarray(slope), code))
        previous = labels.setdefault(value, key)
        if previous != key:
            return False
    return True


def _distinct_affine_arrays(slopes, intercepts):
    values = {}
    for slope, intercept in zip(slopes, intercepts):
        key = _affine_type(intercept, slope)
        values[key] = (int(intercept), np.asarray(slope, dtype=np.int64))
    rows = list(values.values())
    return (np.asarray([row[0] for row in rows], dtype=np.int64),
            np.stack([row[1] for row in rows]))


def affine_code_search_bound(slopes, query_max, orders=8, restarts=4,
                             range_multipliers=5):
    """Closed-form pair-coordinate work bound for sequential avoidance."""
    n = len({_affine_type(0, slope) for slope in slopes})
    dimension = int(np.asarray(slopes[0]).size) if slopes else 0
    pairs = n * max(0, n - 1) // 2
    return int(orders * restarts * range_multipliers
               * max(1, pairs) * max(1, dimension))


def find_injective_affine_code_with_info(
        slopes, intercepts, query_max, seed=20261216, orders=8,
        restarts=4, multipliers=(1, 2, 4, 8, 16), reply_limit=32767,
        accept_code=None):
    """Construct a code by sequentially avoiding one forbidden value per pair."""
    intercept_array, slope_array = _distinct_affine_arrays(
        slopes, intercepts)
    n, dimension = slope_array.shape
    left, right = np.triu_indices(n, 1)
    differences = slope_array[left] - slope_array[right]
    intercept_differences = intercept_array[left] - intercept_array[right]
    nonzero = np.any(differences != 0, axis=1)
    differences = differences[nonzero]
    intercept_differences = intercept_differences[nonzero]
    pair_count = int(differences.shape[0])
    rng = np.random.default_rng(int(seed))
    coordinate_orders = [
        np.arange(dimension, dtype=np.int64),
        np.arange(dimension - 1, -1, -1, dtype=np.int64),
    ]
    while len(coordinate_orders) < int(orders):
        coordinate_orders.append(
            rng.permutation(dimension).astype(np.int64))
    attempts = 0
    examined_pairs = 0
    best = None
    unsatisfiable = 0
    for multiplier in multipliers:
        maximum = int(query_max) * int(multiplier)
        for order in coordinate_orders[:int(orders)]:
            positions = np.empty(dimension, dtype=np.int64)
            positions[order] = np.arange(dimension)
            if pair_count:
                pivots = np.max(np.where(
                    differences != 0, positions[None, :], -1), axis=1)
            else:
                pivots = np.zeros(0, dtype=np.int64)
            for _restart in range(int(restarts)):
                attempts += 1
                code = np.zeros(dimension, dtype=np.int64)
                failed = False
                for position, coordinate in enumerate(order):
                    selected = np.flatnonzero(pivots == position)
                    examined_pairs += int(selected.size)
                    forbidden = set()
                    if selected.size:
                        numerator = (intercept_differences[selected]
                                     + differences[selected] @ code)
                        coefficient = differences[selected, coordinate]
                        divisible = (numerator % coefficient) == 0
                        values = -numerator[divisible] // coefficient[divisible]
                        forbidden.update(int(value) for value in values
                                         if 0 <= int(value) <= maximum)
                    if len(forbidden) >= maximum + 1:
                        unsatisfiable = max(unsatisfiable, len(forbidden))
                        failed = True
                        break
                    value = int(rng.integers(0, maximum + 1))
                    while value in forbidden:
                        value = (value + 1) % (maximum + 1)
                    code[coordinate] = value
                if failed:
                    continue
                labels = intercept_array + slope_array @ code
                if np.unique(labels).size != n:
                    continue
                max_abs = int(np.abs(labels).max())
                accepted = max_abs <= int(reply_limit)
                if accepted and accept_code is not None:
                    accepted = bool(accept_code(code.copy(), max_abs))
                if accepted:
                    best = (code.copy(), maximum, max_abs)
                    break
            if best is not None and best[1] == maximum:
                break
    random_draws = 0
    if best is None and n > 1 and dimension:
        # Fallback when sequential pivots concentrate on one coordinate: draw
        # whole codes on growing ranges and keep the first injective code
        # whose labels fit the reply limit.  Injectivity and the limit are
        # checked exactly, as for the sequential construction.
        fallback_rng = np.random.default_rng([int(seed), 7])
        for scale in (1, 2, 4, 8, 16, 32, 64, 128):
            maximum = min(65535, int(query_max) * int(scale))
            for _batch in range(64):
                codes = fallback_rng.integers(
                    0, maximum + 1, size=(256, dimension), dtype=np.int64)
                labels = intercept_array[None, :] + codes @ slope_array.T
                random_draws += int(codes.shape[0])
                max_abs = np.abs(labels).max(axis=1)
                ordered = np.sort(labels, axis=1)
                distinct = np.all(np.diff(ordered, axis=1) != 0, axis=1)
                for index in np.flatnonzero(
                        distinct & (max_abs <= int(reply_limit))):
                    code = codes[index].copy()
                    if (accept_code is not None and not bool(accept_code(
                            code.copy(), int(max_abs[index])))):
                        continue
                    best = (code, maximum, int(max_abs[index]))
                    break
                if best is not None:
                    break
            if best is not None or maximum >= 65535:
                break
    info = {
        "random_fallback_draws": int(random_draws),
        "types": int(n), "dimension": int(dimension),
        "pair_count": int(pair_count), "attempts": int(attempts),
        "examined_pairs": int(examined_pairs),
        "work_bound": int(orders * restarts * len(tuple(multipliers))
                          * max(1, pair_count) * max(1, dimension)),
        "unsatisfiable_pairs": int(unsatisfiable),
        "public_query_max": int(query_max),
        "accepted_query_max": int(best[1]) if best else None,
        "max_abs_reply": int(best[2]) if best else None,
    }
    return (None if best is None else best[0]), attempts, info


def find_injective_affine_code(slopes, intercepts, query_max,
                               seed=20261216, random_candidates=4096):
    del random_candidates
    code, attempts, _info = find_injective_affine_code_with_info(
        slopes, intercepts, query_max, seed=seed)
    return code, attempts


def affine_pair_code_is_injective(slopes, intercepts, indices, first, second):
    """Hash-test each component code; exact pair evidence remains the final gate."""
    selected_slopes = [slopes[index] for index in indices]
    selected_intercepts = [intercepts[index] for index in indices]
    return bool(
        affine_code_is_injective(
            selected_slopes, selected_intercepts, first)
        and affine_code_is_injective(
            selected_slopes, selected_intercepts, second))


def find_injective_affine_pair_code(slopes, intercepts, indices, query_max,
                                    seed=20261217,
                                    random_candidates=4096):
    """Construct two bounded O(n)-certified component codes."""
    selected_slopes = [slopes[index] for index in indices]
    selected_intercepts = [intercepts[index] for index in indices]
    first, attempts_first = find_injective_affine_code(
        selected_slopes, selected_intercepts, query_max,
        seed=seed, random_candidates=random_candidates)
    second, attempts_second = find_injective_affine_code(
        selected_slopes, selected_intercepts, query_max,
        seed=seed + 1, random_candidates=random_candidates)
    if first is None or second is None:
        return None, None, int(attempts_first + attempts_second)
    return first, second, int(attempts_first + attempts_second)


def _code_family_label_sources(slopes, intercepts, codes):
    """For each affine type, the first code in which its label is unique."""
    groups = {}
    for i, (slope, intercept) in enumerate(zip(slopes, intercepts)):
        groups.setdefault(_affine_type(intercept, slope), []).append(i)
    label_rows = []
    for code in codes:
        code = np.asarray(code, dtype=np.int64)
        labels = {key: int(intercepts[idxs[0]])
                  + int(np.dot(np.asarray(slopes[idxs[0]]), code))
                  for key, idxs in groups.items()}
        counts = Counter(labels.values())
        label_rows.append((labels, counts))
    source = {}
    for key in groups:
        for code_index, (labels, counts) in enumerate(label_rows):
            if counts[labels[key]] == 1:
                source[key] = (code_index, labels[key])
                break
    return groups, source


def build_separating_code_family(slopes, intercepts, query_max, seed,
                                 accept_code=None, reply_limit=32767,
                                 max_codes=8, draws=256, scales=(1, 2, 4, 8)):
    """Greedy family of bounded codes giving every type a unique label once.

    Each code is the best of ``draws`` uniform draws that fit the reply limit
    and ``accept_code``; it maximizes the number of types not yet labelled
    uniquely.  Returns the codes, or None when some type stays uncovered.
    """
    groups = {}
    for i, (slope, intercept) in enumerate(zip(slopes, intercepts)):
        groups.setdefault(_affine_type(intercept, slope), []).append(i)
    keys = list(groups)
    W = np.asarray([np.asarray(slopes[groups[key][0]], dtype=np.int64)
                    for key in keys], dtype=np.int64)
    b = np.asarray([int(intercepts[groups[key][0]]) for key in keys],
                   dtype=np.int64)
    rng = np.random.default_rng([int(seed), len(keys), 31])
    uncovered = set(range(len(keys)))
    codes = []
    for _code in range(int(max_codes)):
        if not uncovered:
            break
        best = None
        for scale in scales:
            maximum = min(65535, max(1, int(query_max)) * int(scale))
            for _draw in range(int(draws)):
                code = rng.integers(0, maximum + 1,
                                    size=W.shape[1]).astype(np.int64)
                labels = b + W @ code
                max_abs = int(np.abs(labels).max())
                if max_abs > int(reply_limit):
                    continue
                if (accept_code is not None
                        and not bool(accept_code(code.copy(), max_abs))):
                    continue
                counts = Counter(int(value) for value in labels.tolist())
                gain = sum(1 for position in uncovered
                           if counts[int(labels[position])] == 1)
                if best is None or gain > best[0]:
                    best = (gain, code)
        if best is None or best[0] == 0:
            break
        labels = b + W @ best[1]
        counts = Counter(int(value) for value in labels.tolist())
        uncovered -= {position for position in uncovered
                      if counts[int(labels[position])] == 1}
        codes.append(best[1])
    return codes if not uncovered else None


def refine_candidates_with_affine_code(cands, slopes, intercepts, bgmap, pls,
                                       stride, k, Ho, Wo, code, do_query):
    """Locate every tap by exact affine-code multiplicity inversion.

    For each distinct ``(intercept, slope)`` type, its observed multiplicities at
    the nine boundary placements are ``M n``, where ``n[t]`` is the number of
    identical copies at tap ``t``.  The public membership matrix ``M`` is required
    to be unimodular.  Identical copies receive arbitrary internal row labels only
    after their tap multiplicities are fixed exactly.

    ``code`` is one injective code or a list of codes forming a separating
    family: every code is queried at every placement, and each type uses the
    observations of a code in which its label is unique.
    """
    family = isinstance(code, (list, tuple))
    codes = [np.asarray(item, dtype=np.int64)
             for item in (code if family else [code])]
    if not family and not affine_code_is_injective(slopes, intercepts, code):
        raise ValueError("affine membership code is not injective")
    groups, label_source = _code_family_label_sources(
        slopes, intercepts, codes)
    if len(label_source) != len(groups):
        raise ValueError("affine membership code family does not separate")
    kk = int(k) * int(k)
    evidence = []
    family_observations = [[] for _ in codes]
    queries = 0
    for pm in pls:
        rch = reach(pm, stride, k, Ho, Wo)
        taps_m = set(t for _, _, t in rch)
        if not taps_m:
            continue
        posof = {t: (y, x) for y, x, t in rch}
        for code_index, current in enumerate(codes):
            query_result = do_query(pm, sorted(taps_m), posof, current)
            if isinstance(query_result, tuple):
                kept = query_result[0]
                # Multiplicity inversion needs the full code at every placement.
                if len(query_result) == 3 and not np.array_equal(
                        np.asarray(query_result[2], dtype=np.int64),
                        np.asarray(current, dtype=np.int64)):
                    raise RuntimeError(
                        "affine membership placement is not fully writable")
            else:
                kept = query_result
            observed = Counter(int(v) for v in np.asarray(kept).ravel())
            family_observations[code_index].append((taps_m, observed))
            evidence.append({
                "terms": [{"posof": {int(t): (int(y), int(x))
                                         for t, (y, x) in posof.items()},
                           "u": np.asarray(current, dtype=np.int64).copy()}],
                "observed": observed,
            })
            queries += 1
    observations = family_observations[0]
    membership = np.asarray([
        [int(tap in taps_m) for tap in range(kk)]
        for taps_m, _observed in observations
    ], dtype=np.int64)
    if membership.shape == (kk, kk):
        determinant = int(round(np.linalg.det(membership.astype(np.float64))))
        if abs(determinant) != 1:
            raise RuntimeError(
                "affine-code membership matrix is not unimodular: det=%d" %
                determinant)
        inverse = np.rint(np.linalg.inv(
            membership.astype(np.float64))).astype(np.int64)
        if not np.array_equal(
                membership @ inverse, np.eye(kk, dtype=np.int64)):
            raise AssertionError("rounded membership inverse is not exact")
    else:
        inverse = None

    for type_key, idxs in groups.items():
        first = idxs[0]
        code_index, label = label_source[type_key]
        counts = np.asarray([
            int(observed.get(label, 0))
            for _taps, observed in family_observations[code_index]
        ], dtype=np.int64)
        if inverse is None:
            if len(idxs) != 1:
                continue
            valid_taps = [
                tap for tap in range(kk)
                if np.array_equal(membership[:, tap], counts)
            ]
            narrowed = [
                (ci, tap) for ci, tap in cands[first]
                if int(tap) in valid_taps
            ]
            if narrowed:
                cands[first] = narrowed
            continue
        tap_counts = inverse @ counts
        if (np.any(tap_counts < 0)
                or int(tap_counts.sum()) != len(idxs)
                or not np.array_equal(membership @ tap_counts, counts)):
            raise RuntimeError(
                "affine-code tap multiplicities are inconsistent for type %r" %
                (_affine_type(intercepts[first], slopes[first]),))
        assigned_taps = [
            tap for tap, count in enumerate(tap_counts.tolist())
            for _ in range(int(count))
        ]
        for i, tap in zip(sorted(idxs), assigned_taps):
            narrowed = [(ci, t) for ci, t in cands[i] if int(t) == int(tap)]
            if not narrowed:
                raise RuntimeError(
                    "affine-code tap assignment removed every candidate")
            cands[i] = narrowed
    return cands, queries, evidence


def conv_affine_signature(W, b, channel, y, x, H, Win, stride, k):
    """Sparse full-image affine row for one convolution output coordinate."""
    W = np.asarray(W, dtype=np.int64).reshape(W.shape[0], -1, k * k)
    channel, y, x = int(channel), int(y), int(x)
    rad = k // 2
    terms = []
    for a in range(k):
        py = y * int(stride) - rad + a
        if not 0 <= py < int(H):
            continue
        for d in range(k):
            px = x * int(stride) - rad + d
            if not 0 <= px < int(Win):
                continue
            tap = a * k + d
            for ci, coefficient in enumerate(W[channel, :, tap]):
                if int(coefficient):
                    coordinate = ci * int(H) * int(Win) + py * int(Win) + px
                    terms.append((int(coordinate), int(coefficient)))
    return int(np.asarray(b, dtype=np.int64)[channel]), tuple(terms)


def exchangeable_conv_coordinates(W, b, H, Win, stride, k, Ho, Wo, needed,
                                  variable_branches=None):
    """Classify coordinates equal as complete affine functions.

    ``W`` is the primary branch.  Each optional entry in ``variable_branches``
    supplies another independently client-controlled branch with keys ``W``,
    ``H``, ``Win``, ``stride``, and ``k``.  Branch indices namespace their input
    coordinates, so equality requires equal bias and equal Jacobian rows for
    every variable input branch.
    """
    branches = [{"W": W, "H": H, "Win": Win,
                 "stride": stride, "k": k}]
    branches.extend(list(variable_branches or []))
    signatures = {}
    flat_signature = []
    for channel in range(np.asarray(W).shape[0]):
        for y in range(int(Ho)):
            for x in range(int(Wo)):
                terms = []
                intercept = None
                for branch_index, branch in enumerate(branches):
                    branch_bias = (b if branch_index == 0 else
                                   np.zeros(np.asarray(branch["W"]).shape[0],
                                            dtype=np.int64))
                    branch_intercept, branch_terms = conv_affine_signature(
                        branch["W"], branch_bias, channel, y, x,
                        branch["H"], branch["Win"], branch["stride"],
                        branch["k"])
                    if intercept is None:
                        intercept = int(branch_intercept)
                    terms.extend((int(branch_index), int(coordinate),
                                  int(coefficient))
                                 for coordinate, coefficient in branch_terms)
                signature = (int(intercept), tuple(terms))
                flat_signature.append(signature)
                signatures.setdefault(signature, []).append(
                    channel * int(Ho) * int(Wo) + y * int(Wo) + x)
    exchangeable = {}
    for flat in np.asarray(needed, dtype=np.int64):
        members = signatures[flat_signature[int(flat)]]
        if len(members) > 1:
            exchangeable[int(flat)] = list(members)
    return exchangeable


def probe_writable_mask(probe, shape):
    """Coordinates safe for independent downstream writes under a probe."""
    mask = np.asarray(probe["locatable"], dtype=bool).reshape(shape).copy()
    flat = mask.reshape(-1)
    for members in probe.get("exchangeable_classes", ()):
        flat[np.asarray(tuple(int(index) for index in members),
                        dtype=np.int64)] = False
    return mask


def exchangeable_write_is_class_constant(values, exchangeable):
    """Return whether every downstream write is constant on each class."""
    values = np.asarray(values, dtype=np.int64).reshape(-1)
    seen = set()
    for members in exchangeable.values():
        cls = tuple(sorted(set(int(index) for index in members)))
        if len(cls) <= 1 or cls in seen:
            continue
        seen.add(cls)
        class_values = values[np.asarray(cls, dtype=np.int64)]
        if not bool(np.all(class_values == class_values[0])):
            return False
    return True


def receptive_field_support(output_positions, H, Win, stride, k):
    """Union of valid input pixels read by the listed output positions."""
    rad = k // 2
    support = set()
    for y, x in output_positions:
        for a in range(k):
            py = int(y) * int(stride) - rad + a
            if not 0 <= py < int(H):
                continue
            for d in range(k):
                px = int(x) * int(stride) - rad + d
                if 0 <= px < int(Win):
                    support.add((py, px))
    return sorted(support)


def probe_collision_distinguishers(W, H, Win, stride, k, Ho, Wo, pred,
                                   needed, installed, input_masks=None,
                                   default_input_mask=None):
    """Greedily cover collisions with effective receptive-field pixels.

    A coefficient difference counts only on channels that the installed input
    frame can write at that pixel.  This keeps selection consistent with the
    later draw, which zeros every masked channel.
    """
    W = np.asarray(W, dtype=np.int64).reshape(W.shape[0], -1, k * k)
    pred = np.asarray(pred, dtype=np.int64).reshape(-1)
    installed = {tuple(int(z) for z in p) for p in installed}
    input_masks = input_masks or {}
    if default_input_mask is None:
        default_input_mask = np.ones(W.shape[1], dtype=bool)
    default_input_mask = np.asarray(default_input_mask, dtype=bool)
    if default_input_mask.shape != (W.shape[1],):
        raise ValueError("default input mask has wrong shape")
    pairs = set()
    for flat in np.asarray(needed, dtype=np.int64):
        same = np.flatnonzero(pred == pred[int(flat)])
        for other in same:
            if int(other) != int(flat):
                pairs.add((int(flat), int(other)))
    if not pairs:
        return []

    def coefficient(flat, pixel):
        channel, spatial = divmod(int(flat), Ho * Wo)
        y, x = divmod(spatial, Wo)
        mask = np.asarray(
            input_masks.get(tuple(pixel), default_input_mask), dtype=bool)
        if mask.shape != (W.shape[1],):
            raise ValueError("input mask has wrong shape")
        for yy, xx, tap in reach(pixel, stride, k, Ho, Wo):
            if yy == y and xx == x:
                return W[channel, :, tap] * mask
        return np.zeros(W.shape[1], dtype=np.int64)

    candidates = {}
    for py in range(H):
        for px in range(Win):
            pixel = (py, px)
            if pixel in installed:
                continue
            covered = {
                pair for pair in pairs
                if not np.array_equal(coefficient(pair[0], pixel),
                                      coefficient(pair[1], pixel))
            }
            if covered:
                candidates[pixel] = covered
    chosen, remaining = [], set(pairs)
    while remaining:
        pixel = max(candidates, key=lambda p: len(candidates[p] & remaining),
                    default=None)
        if pixel is None or not (candidates[pixel] & remaining):
            break
        chosen.append(pixel)
        remaining -= candidates[pixel]
        candidates.pop(pixel)
    return chosen


def nonexchangeable_probe_targets(needed, exchangeable):
    """Remove coordinates certified as equal full-image affine functions."""
    exchangeable = set(int(index) for index in exchangeable)
    return np.asarray([
        int(index) for index in np.asarray(needed, dtype=np.int64)
        if int(index) not in exchangeable
    ], dtype=np.int64)


def g2_probe_augmentation_required(probe_range_bits, complete_required,
                                   locatable, needed, exchangeable):
    """Return whether an incomplete 8-bit frame has a separable blocker."""
    if probe_range_bits or not complete_required:
        return False
    locatable = np.asarray(locatable, dtype=bool)
    targets = nonexchangeable_probe_targets(needed, exchangeable)
    return any(not bool(locatable[int(index)]) for index in targets)


def augment_probe_collision_pixels(W, H, Win, stride, k, Ho, Wo,
                                   support, best, needed, draw_vector,
                                   score_values, tries, input_masks=None,
                                   default_input_mask=None):
    """Add only pixels that separate still-colliding required coordinates.

    ``best`` is the installed v1 candidate tuple ``(score, values, pred, mask,
    cmap)``.  The function is called only after that candidate fails to locate
    every required coordinate.  It preserves all installed values, appends one
    symmetric-difference pixel at a time, and redraws only the newly appended
    pixel.  Consequently an already-complete v1 probe neither calls this helper
    nor consumes any additional randomness.
    """
    support = [tuple(int(value) for value in pixel) for pixel in support]
    selected = probe_collision_distinguishers(
        W, H, Win, stride, k, Ho, Wo, best[2], needed, support,
        input_masks=input_masks, default_input_mask=default_input_mask)
    added = []
    draws = 0
    for pixel in selected:
        support.append(tuple(pixel))
        added.append(tuple(pixel))
        baseline_values = [value.copy() for value in best[1]]
        baseline_values.append(np.zeros_like(baseline_values[0]))
        scored = score_values(support, baseline_values, needed)
        best = (scored[0], baseline_values, *scored[1:])
        for _ in range(int(tries)):
            values = [value.copy() for value in best[1]]
            values[-1] = draw_vector(pixel)
            scored = score_values(support, values, needed)
            draws += 1
            if scored[0] > best[0]:
                best = (scored[0], values, *scored[1:])
            if best[0] == len(needed):
                break
        if best[0] == len(needed):
            break
    return support, best, added, int(draws)


def _unique_value_mask(values):
    values = np.asarray(values, dtype=np.int64).reshape(-1)
    _unique, inverse, counts = np.unique(
        values, return_inverse=True, return_counts=True)
    return counts[inverse] == 1


def deterministic_effective_primary_completion(
        W, H, Win, stride, k, Ho, Wo, support, best, needed, score_values,
        activation_max, input_masks=None, default_input_mask=None,
        max_steps=8):
    """Enumerate effective primary coordinates without drawing from an RNG."""
    tensor = np.asarray(W, dtype=np.int64).reshape(W.shape[0], -1, k * k)
    support = [tuple(int(value) for value in pixel) for pixel in support]
    values = [np.asarray(value, dtype=np.int64).copy() for value in best[1]]
    needed = np.asarray(needed, dtype=np.int64)
    input_masks = input_masks or {}
    if default_input_mask is None:
        default_input_mask = np.ones(tensor.shape[1], dtype=bool)
    default_input_mask = np.asarray(default_input_mask, dtype=bool)
    if default_input_mask.shape != (tensor.shape[1],):
        raise ValueError("default input mask has wrong shape")
    entries = []

    def coefficient(flat, channel, py, px):
        output_channel, spatial = divmod(int(flat), int(Ho) * int(Wo))
        oy, ox = divmod(spatial, int(Wo))
        ay = int(py) - oy * int(stride) + int(k) // 2
        ax = int(px) - ox * int(stride) + int(k) // 2
        if not (0 <= ay < int(k) and 0 <= ax < int(k)):
            return 0
        return int(tensor[output_channel, int(channel), ay * int(k) + ax])

    for _step in range(int(max_steps)):
        unresolved = [int(index) for index in needed
                      if not bool(best[3][int(index)])]
        if not unresolved:
            break
        collision_classes = {
            target: [int(other) for other in np.flatnonzero(
                np.asarray(best[2]) == int(best[2][target]))
                     if int(other) != target]
            for target in unresolved
        }
        candidates = []
        for py in range(int(H)):
            for px in range(int(Win)):
                mask = np.asarray(
                    input_masks.get((py, px), default_input_mask), dtype=bool)
                if mask.shape != (tensor.shape[1],):
                    raise ValueError("input mask has wrong shape")
                for channel in np.flatnonzero(mask):
                    coverage = sum(
                        bool(colliders) and all(
                            coefficient(target, channel, py, px)
                            != coefficient(other, channel, py, px)
                            for other in colliders)
                        for target, colliders in collision_classes.items())
                    if coverage:
                        candidates.append((-int(coverage), int(channel),
                                           int(py), int(px)))
        candidates.sort()
        selected = None
        for _neg_coverage, channel, py, px in candidates:
            pixel = (py, px)
            if pixel in support:
                pixel_index = support.index(pixel)
                base_vector = values[pixel_index]
            else:
                pixel_index = len(support)
                base_vector = np.zeros(tensor.shape[1], dtype=np.int64)
            original = int(base_vector[channel])
            local_best = None
            for value in range(int(activation_max) + 1):
                if value == original:
                    continue
                trial_support = list(support)
                trial_values = [item.copy() for item in values]
                trial_vector = base_vector.copy()
                trial_vector[channel] = int(value)
                if pixel_index == len(trial_support):
                    trial_support.append(pixel)
                    trial_values.append(trial_vector)
                else:
                    trial_values[pixel_index] = trial_vector
                scored = score_values(trial_support, trial_values, needed)
                candidate = (int(scored[0]), trial_support, trial_values,
                             scored, channel, py, px, value)
                if local_best is None or candidate[0] > local_best[0]:
                    local_best = candidate
                if candidate[0] == int(needed.size):
                    break
            if local_best is not None and local_best[0] > int(best[0]):
                selected = local_best
                break
        if selected is None or selected[0] <= int(best[0]):
            break
        support, values = selected[1], selected[2]
        scored = selected[3]
        best = (scored[0], values, *scored[1:])
        entries.append({
            "channel": int(selected[4]), "y": int(selected[5]),
            "x": int(selected[6]), "value": int(selected[7]),
            "located_after": int(selected[0]),
        })
    return support, best, entries


def deterministic_retained_marker_completion(
        W, b, H, Win, stride, k, Ho, Wo, best, needed,
        carrier_map, carrier_W, carrier_b, carrier_stride, carrier_k,
        shortcut_W, shortcut_H, shortcut_Win, shortcut_stride, shortcut_k,
        previous_locatable, activation_max, max_steps=8):
    """Search located retained coordinates and values deterministically.

    The search changes only coordinates absent from the installed retained
    carrier.  Each candidate recomputes the first-convolution frame, rejects a
    candidate that loses any existing primary write, and then recomputes the
    complete residual prediction.
    """
    shortcut_tensor = np.asarray(shortcut_W, dtype=np.int64).reshape(
        shortcut_W.shape[0], -1, shortcut_k * shortcut_k)
    needed = np.asarray(needed, dtype=np.int64)
    main_map = np.asarray(best[4], dtype=np.int64)
    if main_map.shape[1:] != (int(H), int(Win)):
        raise ValueError("primary probe map has wrong spatial shape")
    original_carrier = np.asarray(carrier_map, dtype=np.int64)
    current_carrier = original_carrier.copy()
    if current_carrier.shape[1:] != (int(shortcut_H), int(shortcut_Win)):
        raise ValueError("retained carrier has wrong spatial shape")
    previous_locatable = np.asarray(previous_locatable, dtype=bool)
    if previous_locatable.shape != original_carrier.shape:
        raise ValueError("preceding-frame location mask has wrong shape")
    written = main_map != 0
    entries = []
    carrier_pred = conv_int(
        current_carrier, carrier_W, carrier_b, carrier_stride, carrier_k)

    def shortcut_coefficient(flat, channel, py, px):
        output_channel, spatial = divmod(int(flat), int(Ho) * int(Wo))
        oy, ox = divmod(spatial, int(Wo))
        for yy, xx, tap in reach(
                (int(py), int(px)), shortcut_stride, shortcut_k, Ho, Wo):
            if yy == oy and xx == ox:
                return int(shortcut_tensor[
                    output_channel, int(channel), int(tap)])
        return 0

    used = set()
    for _step in range(int(max_steps)):
        current_mask = _unique_value_mask(best[2])
        unresolved = [int(index) for index in needed
                      if not bool(current_mask[int(index)])]
        if not unresolved:
            break
        collision_pairs = []
        for target in unresolved:
            collision_pairs.extend(
                (target, int(other)) for other in np.flatnonzero(
                    np.asarray(best[2]) == int(best[2][target]))
                if int(other) != target)
        candidates = []
        for channel, py, px in zip(*np.nonzero(
                previous_locatable & (original_carrier == 0))):
            coordinate = (int(channel), int(py), int(px))
            if coordinate in used:
                continue
            coverage = sum(
                shortcut_coefficient(left, channel, py, px)
                != shortcut_coefficient(right, channel, py, px)
                for left, right in collision_pairs)
            if coverage:
                candidates.append((-int(coverage), coordinate))
        candidates.sort()
        selected = None
        for _neg_coverage, coordinate in candidates:
            channel, py, px = coordinate
            for value in range(1, int(activation_max) + 1):
                trial_carrier = current_carrier.copy()
                trial_carrier[channel, py, px] = int(value)
                trial_carrier_pred = conv_int(
                    trial_carrier, carrier_W, carrier_b,
                    carrier_stride, carrier_k)
                trial_carrier_mask = _unique_value_mask(
                    trial_carrier_pred).reshape(trial_carrier_pred.shape)
                if written.any() and not bool(np.all(
                        trial_carrier_mask[written])):
                    continue
                trial_shortcut = conv_int(
                    trial_carrier, shortcut_W,
                    np.zeros(shortcut_W.shape[0], dtype=np.int64),
                    shortcut_stride, shortcut_k)
                trial_pred = (conv_int(
                    main_map, W, b, stride, k) + trial_shortcut).reshape(-1)
                trial_mask = _unique_value_mask(trial_pred)
                score = int(trial_mask[needed].sum())
                candidate = (score, coordinate, int(value), trial_carrier,
                             trial_carrier_pred, trial_pred, trial_mask)
                if selected is None or candidate[0] > selected[0]:
                    selected = candidate
                if score == int(needed.size):
                    break
            if selected is not None and selected[0] == int(needed.size):
                break
        if selected is None or selected[0] <= int(best[0]):
            break
        current_carrier = selected[3]
        carrier_pred = selected[4]
        best = (selected[0], best[1], selected[5], selected[6], main_map)
        used.add(selected[1])
        entries.append({
            "channel": int(selected[1][0]), "y": int(selected[1][1]),
            "x": int(selected[1][2]), "value": int(selected[2]),
            "located_after": int(selected[0]),
        })
    return (best, current_carrier,
            np.asarray(carrier_pred, dtype=np.int64).reshape(-1), entries)


def separating_values(predict, n_pix, C, A, rng, tries=60):
    """Client-side search (no oracle query) for pixel value vectors that make
    `predict(values)` as injective as possible on the coordinates it returns."""
    best, best_bad = None, None
    for _ in range(tries):
        vals = [rng.integers(0, A + 1, size=C).astype(np.int64)
                for _ in range(n_pix)]
        key = np.asarray(predict(vals), dtype=np.int64)
        bad = key.size - int(np.unique(key).size)
        if best_bad is None or bad < best_bad:
            best, best_bad = vals, bad
        if bad == 0:
            break
    return best, int(best_bad)


def required_placements(Ho, Wo, stride, k, pool=False):
    """The placements a consumer of this frame actually needs.

    A stride-1 3x3 consumer needs one interior placement, where all nine taps
    respond, and the four corners, whose tap-membership patterns already separate
    the nine taps; a stride-2 3x3 consumer needs all nine positions of PL, because
    there the taps split by the parity of the probe pixel; a 1x1 consumer needs
    one position.  Asking for less is what keeps the locate step's birthday
    condition small.
    """
    pl = placements(Ho, Wo)
    five = [p for p in [(1, 1), (0, 0), (0, Wo - 1), (Ho - 1, 0),
                        (Ho - 1, Wo - 1), (0, 1), (1, 0)] if p in pl]
    if pool:
        return five
    if k == 1:
        return [(0, 0)]
    if stride == 1:
        return five
    return pl


def retained_shortcut_positions(output_positions, stride, H, W, addressable):
    """Controllable retained-input pixels sampled by a 1x1 shortcut."""
    allowed = {tuple(int(z) for z in p) for p in addressable}
    out = []
    for y, x in output_positions:
        pm = (int(y) * int(stride), int(x) * int(stride))
        if (0 <= pm[0] < int(H) and 0 <= pm[1] < int(W)
                and pm in allowed and pm not in out):
            out.append(pm)
    return out


def linkage_pairs(p, p2, stride, k, Ho, Wo):
    """Output positions that BOTH input pixels feed, with the pair of kernel taps
    that meets there.  A reply value at such a position is
    slope_{t1} . u + slope_{t2} . v + b, so observing it certifies that the two
    recovered rows belong to the SAME output channel -- which is the only signal
    available when two channels share a bias."""
    r1 = {(y, x): t for (y, x, t) in reach(p, stride, k, Ho, Wo)}
    r2 = {(y, x): t for (y, x, t) in reach(p2, stride, k, Ho, Wo)}
    both = sorted(set(r1) & set(r2))
    return [(r1[q], r2[q]) for q in both], both, sorted(set(r1) | set(r2))


def linkage_plan(p, pls, stride, k, Ho, Wo):
    """Partner pixels whose tap pairings connect the taps of one channel."""
    kk = k * k
    parent = list(range(kk))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    seen = set(t for (_, _, t) in reach(p, stride, k, Ho, Wo))
    chosen = []
    for p2 in pls:
        if tuple(p2) == tuple(p):
            continue
        pairs, both, inf = linkage_pairs(p, p2, stride, k, Ho, Wo)
        gain = sum(1 for (t1, t2) in pairs if find(t1) != find(t2))
        if gain <= 0:
            continue
        for (t1, t2) in pairs:
            ra, rb = find(t1), find(t2)
            if ra != rb:
                parent[ra] = rb
        seen |= set(t for (_, _, t) in reach(p2, stride, k, Ho, Wo))
        chosen.append(tuple(p2))
    connected = bool(len(set(find(t) for t in seen)) == 1)
    return chosen, connected


def linkage_pair_plan(pls, stride, k, Ho, Wo):
    """Greedy placement pairs whose overlap graph connects all kernel taps."""
    kk = int(k) * int(k)
    parent = list(range(kk))

    def find(tap):
        while parent[tap] != tap:
            parent[tap] = parent[parent[tap]]
            tap = parent[tap]
        return tap

    candidates = []
    pls = [tuple(int(value) for value in placement) for placement in pls]
    for index, first in enumerate(pls):
        for second in pls[index + 1:]:
            pairs, _both, _affected = linkage_pairs(
                first, second, stride, k, Ho, Wo)
            if pairs:
                candidates.append((first, second, pairs))
    chosen = []
    while True:
        best = None
        for first, second, pairs in candidates:
            gain = sum(1 for left, right in pairs
                       if find(left) != find(right))
            if gain > 0 and (best is None or gain > best[0]):
                best = (gain, first, second, pairs)
        if best is None:
            break
        _gain, first, second, pairs = best
        for left, right in pairs:
            root_left, root_right = find(left), find(right)
            if root_left != root_right:
                parent[root_left] = root_right
        chosen.append((first, second))
    connected = len(set(find(tap) for tap in range(kk))) == 1
    return chosen, connected


def homogeneous_group_channel_choices(idxs, slopes, kk, channel_offset):
    """Return exchangeable channel choices for a tensor-identical bias group.

    A shared-bias group can contain several channels.  If every recovered row
    in that group has the same slope and the row count is a multiple of the
    kernel area, every affected channel has the same value at every tap.
    Partitioning the rows into channels is then unobservable but harmless: all
    partitions induce the same tensor.  Return all corresponding channel labels
    for every row so the global matcher certifies that tensor identity.  Return
    ``None`` when this argument does not apply.
    """
    idxs = [int(i) for i in idxs]
    kk = int(kk)
    if not idxs or kk <= 0 or len(idxs) % kk:
        return None
    first = np.asarray(slopes[idxs[0]], dtype=np.int64)
    if not all(np.array_equal(first, np.asarray(slopes[i], dtype=np.int64))
               for i in idxs[1:]):
        return None
    channels = list(range(int(channel_offset),
                          int(channel_offset) + len(idxs) // kk))
    return {i: list(channels) for i in idxs}, channels


def unresolved_group_channel_choices(idxs, kk, channel_offset):
    """Expose every channel label for a bias group not split by linkage.

    A group with ``q * kk`` recovered rows represents ``q`` channels sharing
    one bias.  Failure of the local linkage heuristic does not justify an
    arbitrary partition: that partition can exclude the true tensor before the
    exact assignment certifier sees the transcript.  Instead, give every row
    every one of the ``q`` channel labels and retain its already certified tap
    candidates.  The global perfect-matching/evidence search must then prove a
    unique tensor (or fail closed).
    """
    idxs = [int(i) for i in idxs]
    kk = int(kk)
    if not idxs or kk <= 0 or len(idxs) % kk:
        return None
    channels = list(range(int(channel_offset),
                          int(channel_offset) + len(idxs) // kk))
    return {i: list(channels) for i in idxs}, channels


def pullback_pixels(need, H, Win, stride, k, Ho, Wo, pls=None):
    """A smallest greedy set of input pixels of PL(H, Win) whose output reaches
    cover every needed output position."""
    pls = placements(H, Win) if pls is None else pls
    cov = {p: set((y, x) for (y, x, _) in reach(p, stride, k, Ho, Wo))
           for p in pls}
    out, done = [], set()
    for q in need:
        q = tuple(q)
        if q in done:
            continue
        for p in pls:
            if q in cov[p]:
                out.append(p)
                done |= cov[p]
                break
    return out


def membership_collisions(u, cands, slopes, bgmap, pls, stride, k, Ho, Wo):
    """Rows whose membership value at some placement coincides with another
    row's.  Soundness of the membership test needs this to be zero: a value that
    is present must belong to the row that predicted it.  Equal values INSIDE one
    row are harmless, they merely fail to narrow."""
    allt = set(range(k * k))
    bad = 0
    for pm in pls:
        rch = reach(pm, stride, k, Ho, Wo)
        taps_m = set(t for _, _, t in rch)
        if not taps_m or taps_m == allt:
            continue
        posof = {t: (y, x) for y, x, t in rch}
        buckets = {}
        for i in range(len(cands)):
            su = int(np.dot(slopes[i], u))
            for (ci, t) in cands[i]:
                if t not in taps_m:
                    continue
                y, x = posof[t]
                buckets.setdefault(su + int(bgmap[ci, y, x]), set()).add(i)
        bad += sum(len(v) - 1 for v in buckets.values() if len(v) > 1)
    return int(bad)


def best_membership_anchor(cands, slopes, bgmap, pls, stride, k, Ho, Wo, C, A,
                           rng, tries=40):
    best, best_bad = None, None
    for _ in range(tries):
        u = rng.integers(0, A + 1, size=C).astype(np.int64)
        bad = membership_collisions(u, cands, slopes, bgmap, pls, stride, k,
                                    Ho, Wo)
        if best_bad is None or bad < best_bad:
            best, best_bad = u, bad
        if bad == 0:
            break
    return best, int(best_bad)


def coverage_placements(H, W, stride, k, pls=None):
    """A smallest greedy subset of PL whose taps cover all k*k taps."""
    Ho, Wo = out_size(H, stride), out_size(W, stride)
    pls = placements(H, W) if pls is None else pls
    need = set(range(k * k))
    chosen = []
    while need:
        best, gain = None, -1
        for p in pls:
            ts = set(taps_of(p, stride, k, Ho, Wo))
            gn = len(ts & need)
            if gn > gain:
                best, gain = p, gn
        if gain <= 0:
            break
        chosen.append(best)
        need -= set(taps_of(best, stride, k, Ho, Wo))
    return chosen, sorted(need)


def _match_rows_to_taps(cand, n_taps):
    """Bipartite matching of rows (candidate tap sets) to taps; returns a list of
    tap indices or None."""
    n = len(cand)
    assign = [-1] * n
    used = {}

    def try_row(i, seen):
        for t in cand[i]:
            if t in seen:
                continue
            seen.add(t)
            if t not in used or try_row(used[t], seen):
                used[t] = i
                assign[i] = t
                return True
        return False

    order = sorted(range(n), key=lambda i: len(cand[i]))
    for i in order:
        if not try_row(i, set()):
            return None
    out = [-1] * n
    for t, i in used.items():
        out[i] = t
    return out


def _match_rows_to_slots(cands, n_slots):
    """Return a perfect row-to-slot matching, its inverse, or ``(None, None)``.

    The previous assembler selected the smallest candidate channel before doing
    per-channel tap matching.  That can manufacture an overload in one channel
    even when the full bipartite graph has a unique perfect matching.  Matching
    all ``(channel, tap)`` slots at once removes that order-dependent failure.
    """
    assign = [-1] * len(cands)
    owner = [-1] * n_slots

    def augment(i, seen):
        for slot in cands[i]:
            if slot in seen:
                continue
            seen.add(slot)
            prev = owner[slot]
            if prev < 0 or augment(prev, seen):
                owner[slot] = i
                assign[i] = slot
                return True
        return False

    for i in sorted(range(len(cands)), key=lambda r: len(cands[r])):
        if not cands[i] or not augment(i, set()):
            return None, None
    return assign, owner


def _alternating_sccs(cands, assign, owner):
    """SCCs of the alternating graph induced by one perfect matching.

    Every other perfect matching differs on alternating cycles.  Consequently,
    an SCC containing rows with different recovered slope vectors witnesses a
    different assembled tensor; an SCC whose rows all carry the same vector is
    a harmless exchange of indistinguishable rows.
    """
    n = len(cands)
    graph = [[] for _ in range(n)]
    rev = [[] for _ in range(n)]
    for i, slots in enumerate(cands):
        for slot in slots:
            j = owner[slot]
            if j >= 0 and j != i:
                graph[i].append(j)
                rev[j].append(i)

    seen, order = set(), []

    def visit(i):
        seen.add(i)
        for j in graph[i]:
            if j not in seen:
                visit(j)
        order.append(i)

    for i in range(n):
        if i not in seen:
            visit(i)
    seen.clear()
    comps = []

    def collect(i, out):
        seen.add(i)
        out.append(i)
        for j in rev[i]:
            if j not in seen:
                collect(j, out)

    for i in reversed(order):
        if i not in seen:
            comp = []
            collect(i, comp)
            comps.append(comp)
    return comps


def refine_candidates(cands, slopes, bgmap, pls, stride, k, Ho, Wo, us,
                      do_query):
    """Narrow (channel, tap) candidates by membership queries.

    For every placement whose tap set is a proper non-empty subset of the kernel,
    one query per probe value in `us`.  If an in-set candidate of a row predicts a
    value that is present in the isolated reply for EVERY probe value, the row
    responds at that placement, so its tap lies in that placement's tap set and
    among the surviving candidates; if no in-set candidate survives, the row does
    not respond and its tap lies outside.

    Per-row set membership is used only for sound negative pruning: an in-set
    candidate is removed when one of its exact predicted values is absent.  An
    out-of-set candidate is retained whenever another row could account for the
    observed value.  The complete reply multisets are returned as evidence for
    the exact assignment certifier below; no probabilistic collision argument is
    used to accept an assignment.
    """
    allt = set(range(k * k))
    nq = 0
    evidence = []
    us = [np.asarray(u, dtype=np.int64) for u in
          (us if isinstance(us, (list, tuple)) else [us])]
    for pm in pls:
        if all(len(c) <= 1 for c in cands):
            break
        rch = reach(pm, stride, k, Ho, Wo)
        taps_m = set(t for _, _, t in rch)
        if not taps_m or taps_m == allt:
            continue
        posof = {t: (y, x) for y, x, t in rch}
        obs = []
        for u in us:
            query_result = do_query(pm, sorted(taps_m), posof, u)
            query_bgmap = bgmap
            query_u = np.asarray(u, dtype=np.int64)
            if (isinstance(query_result, tuple)
                    and len(query_result) in (2, 3)):
                kept, query_bgmap = query_result[:2]
                query_bgmap = np.asarray(query_bgmap, dtype=np.int64)
                if len(query_result) == 3:
                    query_u = np.asarray(query_result[2], dtype=np.int64)
            else:
                kept = query_result
            nq += 1
            evidence.append({
                "terms": [{
                    "posof": {int(t): (int(y), int(x))
                              for t, (y, x) in posof.items()},
                    "u": query_u.copy(),
                }],
                "observed": Counter(int(v) for v in
                                    np.asarray(kept).ravel()),
                "bgmap": query_bgmap,
            })
            obs.append((query_u,
                        set(int(v) for v in np.asarray(kept).ravel()),
                        [int(np.dot(sl, query_u)) for sl in slopes],
                        query_bgmap))
        for i in range(len(cands)):
            if len(cands[i]) <= 1:
                continue
            inset = [(ci, t) for (ci, t) in cands[i] if t in taps_m]
            hit = []
            for (ci, t) in inset:
                y, x = posof[t]
                if all(su[i] + int(query_bgmap[ci, y, x]) in pres
                       for (_u, pres, su, query_bgmap) in obs):
                    hit.append((ci, t))
            rest = [(ci, t) for (ci, t) in cands[i] if t not in taps_m]
            survive = rest + hit
            if survive:
                cands[i] = survive
    return cands, nq, evidence


def refine_candidates_with_masked_affine_code(
        cands, slopes, intercepts, pls, masks, stride, k, Ho, Wo, code,
        do_query, accept_code=None, reply_limit=32767, extra_queries=8,
        seed=20261218):
    """Narrow taps using exact labels on partially located input channels.

    A type is narrowed only by a query in which its label is unique, so an
    injective code is not required.  When no injective code fits the reply
    limit, up to ``extra_queries`` bounded codes are drawn, each chosen to give
    unique labels to the largest number of types not yet labelled uniquely at
    this placement.
    """
    groups = {}
    for index, (slope, intercept) in enumerate(zip(slopes, intercepts)):
        groups.setdefault(_affine_type(intercept, slope), []).append(index)
    group_items = list(groups.items())
    slope_matrix = np.asarray([np.asarray(slopes[indices[0]], dtype=np.int64)
                               for _type, indices in group_items],
                              dtype=np.int64)
    intercept_vector = np.asarray([int(intercepts[indices[0]])
                                   for _type, indices in group_items],
                                  dtype=np.int64)
    rng = np.random.default_rng([int(seed), len(group_items)])
    evidence = []
    queries = 0

    def narrow_with(placement, effective, taps, posof):
        nonlocal queries
        query_result = do_query(placement, sorted(taps), posof, effective)
        query_effective = effective
        if isinstance(query_result, tuple):
            kept = query_result[0]
            if len(query_result) == 3:
                query_effective = np.asarray(
                    query_result[2], dtype=np.int64)
        else:
            kept = query_result
        observed = Counter(int(value) for value in np.asarray(kept).ravel())
        evidence.append({
            "terms": [{"posof": {int(tap): (int(y), int(x))
                                     for tap, (y, x) in posof.items()},
                       "u": query_effective.copy()}],
            "observed": observed,
        })
        queries += 1
        labels = intercept_vector + slope_matrix @ query_effective
        label_counts = Counter(int(value) for value in labels.tolist())
        unique_types = set()
        for position, (_full_type, indices) in enumerate(group_items):
            label = int(labels[position])
            if label_counts[label] != 1:
                continue
            unique_types.add(position)
            count = int(observed.get(label, 0))
            for index in indices:
                inside = [(channel, tap) for channel, tap in cands[index]
                          if tap in taps]
                outside = [(channel, tap) for channel, tap in cands[index]
                           if tap not in taps]
                if count == 0:
                    narrowed = outside
                elif count == len(indices):
                    narrowed = inside
                else:
                    narrowed = list(cands[index])
                if narrowed:
                    cands[index] = narrowed
        return unique_types

    for placement in pls:
        mask = np.asarray(masks[tuple(placement)], dtype=bool)
        masked_slopes = [
            np.asarray(slope, dtype=np.int64) * mask for slope in slopes]
        reached = reach(placement, stride, k, Ho, Wo)
        taps = set(tap for _y, _x, tap in reached)
        posof = {tap: (y, x) for y, x, tap in reached}
        effective, _attempts, _info = find_injective_affine_code_with_info(
            masked_slopes, intercepts, int(np.asarray(code).max()),
            accept_code=accept_code, reply_limit=reply_limit)
        if effective is not None:
            effective = np.asarray(effective, dtype=np.int64)
            effective[~mask] = 0
            narrow_with(placement, effective, taps, posof)
            continue
        # Separating family of bounded codes, chosen greedily by coverage.
        uncovered = set(range(len(group_items)))
        maximum = max(1, int(np.asarray(code).max()))
        for _query in range(int(extra_queries)):
            if not uncovered:
                break
            best = None
            for _draw in range(256):
                candidate = rng.integers(0, maximum + 1,
                                         size=mask.size).astype(np.int64)
                candidate[~mask] = 0
                labels = intercept_vector + slope_matrix @ candidate
                max_abs = int(np.abs(labels).max())
                if max_abs > int(reply_limit):
                    continue
                if (accept_code is not None
                        and not bool(accept_code(candidate.copy(), max_abs))):
                    continue
                counts = Counter(int(value) for value in labels.tolist())
                gain = sum(1 for position in uncovered
                           if counts[int(labels[position])] == 1)
                if best is None or gain > best[0]:
                    best = (gain, candidate)
            if best is None or best[0] == 0:
                break
            uncovered -= narrow_with(placement, best[1], taps, posof)
    return cands, queries, evidence


def assignment_query_counter(candidate, slopes, bgmap, k, terms,
                             channels=None):
    """Predict the isolated reply multiset for a sparse multi-pixel query.

    ``candidate[i]`` is the ``(channel,tap)`` slot occupied by recovered row
    ``i``.  A term contains one input pixel's tap-to-output-position map and its
    channel vector.  Contributions from different pixels are added when they
    meet at the same output coordinate, which is precisely the linkage signal
    unavailable to independent single-pixel membership tests.
    """
    kk = int(k) * int(k)
    norm_terms = []
    affected = set()
    for term in terms:
        posof = {int(t): (int(q[0]), int(q[1]))
                 for t, q in term["posof"].items()}
        u = np.asarray(term["u"], dtype=np.int64)
        norm_terms.append((posof, u))
        affected.update(posof.values())
    selected_channels = (set(range(bgmap.shape[0])) if channels is None
                         else {int(channel) for channel in channels})
    values = {(ci, y, x): int(bgmap[ci, y, x])
              for ci in selected_channels for (y, x) in affected}
    for i, slot in enumerate(candidate):
        ci, tap = divmod(int(slot), kk)
        if ci not in selected_channels:
            continue
        slope = np.asarray(slopes[i], dtype=np.int64)
        for posof, u in norm_terms:
            if tap in posof:
                y, x = posof[tap]
                values[(ci, y, x)] += int(np.dot(slope, u))
    return Counter(values.values())


def fix_exchangeable_identical_rows(cands, slopes, intercepts):
    """Fix taps of identical rows that share one channel and one tap set.

    When every row in a set has the same slope and intercept, the same single
    candidate channel, and the same candidate taps, and the set has exactly
    one row per tap, then every bijection between the rows and the taps
    yields the same channel kernel.  No other row may compete for those
    (channel, tap) slots.  Such a set is assigned in sorted order.
    Returns the updated candidates and the number of rows fixed.
    """
    groups = {}
    for index, candidate in enumerate(cands):
        channels = frozenset(int(channel) for channel, _tap in candidate)
        taps = frozenset(int(tap) for _channel, tap in candidate)
        if len(channels) != 1 or len(taps) <= 1:
            continue
        if set(candidate) != {(channel, tap) for channel in channels
                              for tap in taps}:
            continue
        key = (channels, taps, int(intercepts[index]),
               np.asarray(slopes[index], dtype=np.int64).tobytes())
        groups.setdefault(key, []).append(index)
    fixed = 0
    updated = [list(candidate) for candidate in cands]
    for (channels, taps, _intercept, _slope), rows in groups.items():
        if len(rows) != len(taps):
            continue
        channel = next(iter(channels))
        slots = {(channel, tap) for tap in taps}
        members = set(rows)
        if any(slots.intersection(candidate)
               for index, candidate in enumerate(cands)
               if index not in members):
            continue
        for row, tap in zip(sorted(rows), sorted(taps)):
            updated[row] = [(channel, tap)]
            fixed += 1
    return updated, fixed


def _canonical_layer_key(W, b):
    """Channel-order-free key of a recovered layer."""
    W = np.asarray(W, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    return tuple(sorted((int(b[channel]), W[channel].tobytes())
                        for channel in range(W.shape[0])))


def assemble_grouped_with_unfixed_rows(cands, slopes, intercepts, C_out,
                                       C_in, k, evidence, bgmap,
                                       combination_bound=4096,
                                       **grouped_kwargs):
    """Grouped assembly when a few identical rows keep several slots.

    Rows that still have more than one candidate (channel, tap) slot are
    grouped by affine type and candidate set.  Every placement of each group
    on distinct slots is enumerated, and each completed candidate list is
    certified by the grouped forward-checking assembly against the same
    evidence.  The layer is certified only when all certified placements give
    one channel-order-free tensor and no placement is itself ambiguous.
    """
    import itertools

    # Channel-ambiguous rows with a fixed tap are the grouped search's own
    # variables; only rows without a fixed tap are placed here.
    unresolved = [index for index, candidate in enumerate(cands)
                  if len(set(int(tap) for _channel, tap in candidate)) > 1]
    info = {"unfixed_rows": int(len(unresolved)),
            "unfixed_placements_checked": 0,
            "unfixed_placements_certified": 0,
            "unfixed_tensor_classes": 0,
            "unfixed_combination_bound": int(combination_bound)}
    if not unresolved:
        W, b, inner = assemble_grouped_with_forward_checking(
            cands, slopes, intercepts, C_out, C_in, k, evidence, bgmap,
            **grouped_kwargs)
        inner.update(info)
        return W, b, inner
    # Only taps are enumerated.  Channel labels inside a bias group are the
    # grouped search's own variables, so each placed row keeps its whole
    # candidate channel set; identical rows of a multi-channel group may share
    # a tap, those of a single channel may not.
    groups = {}
    for index in unresolved:
        channels = tuple(sorted(set(int(channel)
                                    for channel, _tap in cands[index])))
        taps = tuple(sorted(set(int(tap) for _channel, tap in cands[index])))
        key = (_affine_type(intercepts[index], slopes[index]), channels, taps)
        groups.setdefault(key, []).append(index)
    per_group = []
    total = 1
    for (_type, channels, taps), rows in groups.items():
        if len(channels) == 1:
            if len(rows) > len(taps):
                info["unfixed_reason"] = "more identical rows than slots"
                return None, None, dict(info, assignment_certified=False)
            options = list(itertools.combinations(taps, len(rows)))
        else:
            options = list(itertools.combinations_with_replacement(
                taps, len(rows)))
        per_group.append((rows, channels, options))
        total *= len(options)
        if total > int(combination_bound):
            info["unfixed_reason"] = "placement enumeration exceeds bound"
            return None, None, dict(info, assignment_certified=False)
    classes = {}
    representative = None
    for choice in itertools.product(
            *(options for _rows, _channels, options in per_group)):
        trial = [list(candidate) for candidate in cands]
        used = set()
        clash = False
        for (rows, channels, _options), taps in zip(per_group, choice):
            for row, tap in zip(rows, taps):
                if len(channels) == 1:
                    slot = (channels[0], int(tap))
                    if slot in used:
                        clash = True
                    used.add(slot)
                trial[row] = [(int(channel), int(tap))
                              for channel in channels]
        if clash:
            continue
        info["unfixed_placements_checked"] += 1
        W, b, inner = assemble_grouped_with_forward_checking(
            trial, slopes, intercepts, C_out, C_in, k, evidence, bgmap,
            **grouped_kwargs)
        if inner.get("node_bound_exceeded") or int(
                inner.get("global_tensor_classes", 0)) > 1:
            info["unfixed_reason"] = "a placement leaves an ambiguous layer"
            inner.update(info)
            inner["assignment_certified"] = False
            return W, b, inner
        if not inner.get("assignment_certified"):
            continue
        info["unfixed_placements_certified"] += 1
        key = _canonical_layer_key(W, b)
        classes.setdefault(key, 0)
        classes[key] += 1
        if representative is None:
            representative = (W, b, inner)
    info["unfixed_tensor_classes"] = int(len(classes))
    if len(classes) != 1:
        info["unfixed_reason"] = (
            "no placement is consistent with the evidence" if not classes
            else "placements give different tensors")
        return None, None, dict(info, assignment_certified=False)
    W, b, inner = representative
    inner = dict(inner)
    inner.update(info)
    return W, b, inner


def assemble_grouped_with_forward_checking(
        cands, slopes, intercepts, C_out, C_in, k, evidence, bgmap,
        include_intercepts=True, node_bound=1000000, progress=None,
        progress_layer=None):
    """Exact grouped Counter certificate with forward-checked local DFS."""
    if not include_intercepts:
        raise ValueError("grouped channel quotient is disabled for conv2")
    kk = int(k) * int(k)
    W = np.zeros((C_out, C_in * kk), dtype=np.int64)
    b = np.zeros(C_out, dtype=np.int64)
    info = {
        "assignment_certified": False,
        "matching_failures": 1,
        "grouped_forward_checking": True,
        "group_sizes": [],
        "group_nodes": [],
        "group_survivors": [],
        "global_tensor_classes": 0,
        "search_nodes": 0,
        "node_bound": int(node_bound),
        "node_bound_exceeded": False,
        "evidence_queries": int(len(evidence)),
    }
    channel_sets = []
    fixed_taps = []
    for candidate in cands:
        channels = sorted(set(int(channel) for channel, _tap in candidate))
        taps = sorted(set(int(tap) for _channel, tap in candidate))
        if not channels or len(taps) != 1:
            info["rows_without_fixed_tap"] = int(
                info.get("rows_without_fixed_tap", 0) + 1)
        channel_sets.append(channels)
        fixed_taps.append(taps[0] if len(taps) == 1 else -1)
    if info.get("rows_without_fixed_tap"):
        return W, b, info

    parent = list(range(C_out))
    def find(channel):
        while parent[channel] != channel:
            parent[channel] = parent[parent[channel]]
            channel = parent[channel]
        return channel
    for channels in channel_sets:
        for channel in channels[1:]:
            left, right = find(channels[0]), find(channel)
            if left != right:
                parent[left] = right
    grouped_channels = {}
    for channel in range(C_out):
        grouped_channels.setdefault(find(channel), []).append(channel)

    normalized_evidence = []
    for query in evidence:
        terms = query.get("terms")
        if terms is None:
            terms = [{"posof": query["posof"], "u": query["u"]}]
        normalized_terms = []
        affected = set()
        for term in terms:
            posof = {int(tap): (int(pos[0]), int(pos[1]))
                     for tap, pos in term["posof"].items()}
            normalized_terms.append({
                "posof": posof,
                "u": np.asarray(term["u"], dtype=np.int64),
            })
            affected.update(posof.values())
        normalized_evidence.append({
            "terms": normalized_terms,
            "affected": sorted(affected),
            "observed": Counter(query["observed"]),
        })

    total_nodes = [0]
    local_groups = []
    for channels in sorted(grouped_channels.values(), key=len):
        channel_set = set(channels)
        rows = [index for index, choices in enumerate(channel_sets)
                if set(choices).issubset(channel_set)]
        q = len(channels)
        rows_by_tap = {
            tap: [index for index in rows if fixed_taps[index] == tap]
            for tap in range(kk)}
        if any(len(rows_by_tap[tap]) != q for tap in range(kk)):
            info["group_shape_failure"] = list(channels)
            return W, b, info
        biases = {int(intercepts[index]) for index in rows}
        if len(biases) != 1:
            info["group_bias_failure"] = list(channels)
            return W, b, info
        bias = next(iter(biases))

        dots = []
        constraints = []
        constants = [Counter() for _ in normalized_evidence]
        adjacency = {tap: set() for tap in range(kk)}
        for query_index, query in enumerate(normalized_evidence):
            query_dots = [
                [int(np.dot(np.asarray(slopes[row]), term["u"]))
                 for row in range(len(slopes))]
                for term in query["terms"]]
            dots.append(query_dots)
            by_position = {}
            for term_index, term in enumerate(query["terms"]):
                for tap, position in term["posof"].items():
                    by_position.setdefault(position, []).append(
                        (term_index, tap))
            for position, contributions in by_position.items():
                if len(contributions) == 1:
                    term_index, tap = contributions[0]
                    constants[query_index].update(
                        bias + query_dots[term_index][row]
                        for row in rows_by_tap[tap])
                elif len(contributions) == 2:
                    (term_left, tap_left), (term_right, tap_right) = contributions
                    constraints.append((query_index, tap_left, term_left,
                                        tap_right, term_right))
                    adjacency[tap_left].add(tap_right)
                    adjacency[tap_right].add(tap_left)
                else:
                    info["unsupported_query_overlap"] = int(len(contributions))
                    return W, b, info

        start_tap = max(
            range(kk),
            key=lambda tap: len({_affine_type(
                intercepts[row], slopes[row]) for row in rows_by_tap[tap]}))
        tap_order, seen, queue = [], {start_tap}, [start_tap]
        while queue:
            tap = queue.pop(0)
            tap_order.append(tap)
            neighbours = sorted(
                adjacency[tap],
                key=lambda other: -len({_affine_type(
                    intercepts[row], slopes[row])
                    for row in rows_by_tap[other]}))
            for neighbour in neighbours:
                if neighbour not in seen:
                    seen.add(neighbour)
                    queue.append(neighbour)
        tap_order.extend(tap for tap in range(kk) if tap not in seen)
        rank = {tap: index for index, tap in enumerate(tap_order)}
        constraints_by_later = {tap: [] for tap in range(kk)}
        for constraint in constraints:
            query_index, tap_left, term_left, tap_right, term_right = constraint
            if rank[tap_left] < rank[tap_right]:
                constraints_by_later[tap_right].append(
                    (query_index, tap_right, term_right,
                     tap_left, term_left))
            else:
                constraints_by_later[tap_left].append(
                    (query_index, tap_left, term_left,
                     tap_right, term_right))

        residuals = []
        for query_index, query in enumerate(normalized_evidence):
            residual = Counter(query["observed"])
            residual.subtract(constants[query_index])
            if any(count < 0 for count in residual.values()):
                info["constant_counter_mismatch"] = list(channels)
                return W, b, info
            residuals.append(residual)

        assigned = {tap: [-1] * q for tap in range(kk)}
        solutions = {}
        group_nodes = [0]
        exceeded = [False]
        # Rows with equal slopes at one tap are interchangeable: exchanging
        # their labels leaves every channel tensor and every evidence Counter
        # unchanged.  Away from the first tap, such rows take increasing labels,
        # which removes duplicate branches without removing a solution class.
        slope_key = {
            row: np.asarray(slopes[row], dtype=np.int64).tobytes()
            for row in rows}
        equal_earlier = {
            tap: [[previous for previous in range(row_index)
                   if slope_key[rows_by_tap[tap][previous]]
                   == slope_key[rows_by_tap[tap][row_index]]]
                  for row_index in range(q)]
            for tap in range(kk)}

        def complete_solution():
            candidate = [-1] * len(slopes)
            for tap in range(kk):
                for label_index, row in enumerate(assigned[tap]):
                    candidate[row] = channels[label_index] * kk + tap
            signatures = []
            for query_index in range(len(normalized_evidence)):
                counter = Counter()
                for (evidence_index, tap_left, term_left,
                     tap_right, term_right) in constraints:
                    if evidence_index != query_index:
                        continue
                    for label_index in range(q):
                        row_left = assigned[tap_left][label_index]
                        row_right = assigned[tap_right][label_index]
                        value = (bias
                                 + dots[query_index][term_left][row_left]
                                 + dots[query_index][term_right][row_right])
                        counter[int(value)] += 1
                signatures.append(tuple(sorted(counter.items())))
            channel_rows = []
            for label_index, channel in enumerate(channels):
                kernel_rows = tuple(
                    np.asarray(slopes[assigned[tap][label_index]],
                               dtype=np.int64).tobytes()
                    for tap in range(kk))
                channel_rows.append((bias, kernel_rows))
            tensor_key = tuple(sorted(channel_rows))
            key = (tensor_key, tuple(signatures))
            solutions.setdefault(key, candidate)

        def search(tap_index, row_index):
            total_nodes[0] += 1
            group_nodes[0] += 1
            if total_nodes[0] > int(node_bound):
                exceeded[0] = True
                return
            if progress is not None and total_nodes[0] % 100000 == 0:
                progress("grouped-assignment-search", layer=progress_layer,
                         candidates=total_nodes[0], redraws=0,
                         group_size=q, survivors=len(solutions))
            if tap_index == kk:
                complete_solution()
                return
            tap = tap_order[tap_index]
            if row_index == q:
                search(tap_index + 1, 0)
                return
            row = rows_by_tap[tap][row_index]
            if tap_index == 0:
                labels = [row_index]
            else:
                floor = -1
                for previous in equal_earlier[tap][row_index]:
                    floor = max(floor, assigned[tap].index(
                        rows_by_tap[tap][previous]))
                labels = range(floor + 1, q)
            for label_index in labels:
                if assigned[tap][label_index] >= 0:
                    continue
                assigned[tap][label_index] = row
                taken = []
                valid = True
                for (query_index, current_tap, current_term,
                     other_tap, other_term) in constraints_by_later[tap]:
                    other_row = assigned[other_tap][label_index]
                    if other_row < 0:
                        continue
                    value = (bias
                             + dots[query_index][current_term][row]
                             + dots[query_index][other_term][other_row])
                    if residuals[query_index][value] <= 0:
                        valid = False
                        break
                    residuals[query_index][value] -= 1
                    taken.append((query_index, value))
                if valid:
                    search(tap_index, row_index + 1)
                for query_index, value in taken:
                    residuals[query_index][value] += 1
                assigned[tap][label_index] = -1
                if exceeded[0]:
                    return

        search(0, 0)
        info["group_sizes"].append(int(q))
        info["group_nodes"].append(int(group_nodes[0]))
        info["group_survivors"].append(int(len(solutions)))
        if exceeded[0]:
            info["search_nodes"] = int(total_nodes[0])
            info["node_bound_exceeded"] = True
            return W, b, info
        if not solutions:
            info["empty_group"] = list(channels)
            info["search_nodes"] = int(total_nodes[0])
            return W, b, info
        local_groups.append({
            "channels": list(channels),
            "solutions": solutions,
            "constants": constants,
        })

    residuals = [Counter(query["observed"])
                 for query in normalized_evidence]
    for group in local_groups:
        for query_index, constant in enumerate(group["constants"]):
            residuals[query_index].subtract(constant)
            if any(count < 0 for count in residuals[query_index].values()):
                info["global_constant_mismatch"] = True
                return W, b, info
    group_order = sorted(
        range(len(local_groups)),
        key=lambda index: len(local_groups[index]["solutions"]))
    memo = {}
    representative = {}

    def residual_key(group_index, current):
        return (group_index, tuple(
            tuple(sorted((value, count) for value, count in counter.items()
                         if count)) for counter in current))

    def combine(group_index, current):
        total_nodes[0] += 1
        if total_nodes[0] > int(node_bound):
            info["node_bound_exceeded"] = True
            return {}
        key = residual_key(group_index, current)
        if key in memo:
            return memo[key]
        if group_index == len(group_order):
            if all(not any(counter.values()) for counter in current):
                return {(): ()}
            return {}
        group = local_groups[group_order[group_index]]
        classes = {}
        for (tensor_key, signatures), candidate in group["solutions"].items():
            next_residuals = []
            valid = True
            for query_index, signature in enumerate(signatures):
                residual = Counter(current[query_index])
                residual.subtract(Counter(dict(signature)))
                if any(count < 0 for count in residual.values()):
                    valid = False
                    break
                next_residuals.append(residual)
            if not valid:
                continue
            tails = combine(group_index + 1, next_residuals)
            for tail_class, tail_candidates in tails.items():
                tensor_class = (tensor_key,) + tail_class
                classes.setdefault(tensor_class, (candidate,) + tail_candidates)
                if len(classes) >= 2:
                    memo[key] = classes
                    return classes
        memo[key] = classes
        return classes

    classes = combine(0, residuals)
    info["search_nodes"] = int(total_nodes[0])
    info["global_tensor_classes"] = int(len(classes))
    if info.get("node_bound_exceeded") or len(classes) != 1:
        return W, b, info
    selected_candidates = next(iter(classes.values()))
    final_assignment = [-1] * len(slopes)
    for candidate in selected_candidates:
        for row, slot in enumerate(candidate):
            if slot >= 0:
                final_assignment[row] = int(slot)
    if any(slot < 0 for slot in final_assignment):
        info["incomplete_final_assignment"] = True
        return W, b, info
    for row, slot in enumerate(final_assignment):
        channel, tap = divmod(slot, kk)
        W[channel, np.arange(C_in) * kk + tap] = np.asarray(
            slopes[row], dtype=np.int64)
    for channel in range(C_out):
        rows = [row for row, slot in enumerate(final_assignment)
                if slot // kk == channel]
        b[channel] = int(intercepts[rows[0]])
    info.update({
        "assignment_certified": True,
        "matching_failures": 0,
        "channels_seen": int(C_out),
        "channels_resolved": int(C_out),
    })
    return W, b, info


def separating_multiplacement_query(assign_a, assign_b, slopes, bgmap, pls,
                                    stride, k, Ho, Wo, C, A, rng,
                                    tries=320, channel_masks=None):
    """Find a public sparse query whose predicted multisets separate two tensors.

    The search is entirely client-side.  It first uses the overlapping top-left
    placements, where several kernel taps add at common output coordinates, and
    then the full addressable placement set.  ``channel_masks[p]`` may restrict
    a placement to coordinates already located by the preceding probe; all
    other channel entries stay zero.  A returned query is only a discriminator
    proposal; the oracle response is still checked exactly by the assignment
    certifier before either tensor can be accepted.
    """
    pls = [tuple(int(z) for z in p) for p in pls]
    overlap = [p for p in pls if p[0] <= 1 and p[1] <= 1]
    families = []
    if len(overlap) >= 2:
        families.append(overlap)
    if len(pls) >= 2 and pls != overlap:
        families.append(pls)
    for family in families:
        for _ in range(int(tries)):
            terms, pixel_values = [], {}
            for pm in family:
                mask = (None if channel_masks is None
                        else channel_masks.get(tuple(pm)))
                if mask is None:
                    u = rng.integers(0, A + 1, size=C).astype(np.int64)
                else:
                    mask = np.asarray(mask, dtype=bool)
                    if mask.shape != (int(C),):
                        raise ValueError("channel mask has wrong shape")
                    u = np.zeros(C, dtype=np.int64)
                    u[mask] = rng.integers(
                        0, A + 1, size=int(mask.sum())).astype(np.int64)
                pixel_values[pm] = u
                terms.append({
                    "posof": {int(t): (int(y), int(x))
                              for y, x, t in reach(pm, stride, k, Ho, Wo)},
                    "u": u,
                })
            ca = assignment_query_counter(assign_a, slopes, bgmap, k, terms)
            cb = assignment_query_counter(assign_b, slopes, bgmap, k, terms)
            if ca != cb:
                return pixel_values, terms, ca, cb
    return None


def assemble_from_candidates(cands, slopes, intercepts, C_out, C_in, k,
                             evidence=None, bgmap=None,
                             include_intercepts=True,
                             assignment_node_budget=200000,
                             progress=None, progress_layer=None):
    """Assign (channel, tap) to every recovered row and build the layer.

    A global bipartite matching assigns rows to ``(channel, tap)`` slots.  The
    alternating graph first identifies every component that can change a perfect
    matching.  If distinct recovered rows can exchange slots, all matchings in
    those components are enumerated and checked against the exact multisets of
    the membership queries.  Certification succeeds only after the search is
    complete and every feasible matching induces the same tensor.
    """
    kk = k * k
    W = np.zeros((C_out, C_in * kk), dtype=np.int64)
    b = np.zeros(C_out, dtype=np.int64)
    info = {"rows": len(cands), "rows_with_unique_candidate": 0,
            "channels_resolved": 0, "matching_failures": 0,
            "rows_with_no_candidate": 0, "channel_ambiguous_rows": 0,
            "assignment_certified": False,
            "assignment_ambiguous_components": 0,
            "assignment_harmless_components": 0,
            "homogeneous_channels_relaxed": 0,
            "evidence_queries": int(len(evidence or [])),
            "evidence_search_nodes": 0,
            "evidence_feasible_assignments": 0,
            "evidence_distinct_tensors": 0,
            "evidence_search_exhausted": False,
            "evidence_certified": False}
    slot_cands = []
    for cd in cands:
        valid = sorted(set(int(ci) * kk + int(t) for ci, t in cd
                           if 0 <= int(ci) < C_out and 0 <= int(t) < kk))
        slot_cands.append(valid)
        if not valid:
            info["rows_with_no_candidate"] += 1
        if len(valid) == 1:
            info["rows_with_unique_candidate"] += 1
        if len(set(slot // kk for slot in valid)) > 1:
            info["channel_ambiguous_rows"] += 1

    # If all kk rows already confined to one channel carry the same slope, the
    # tap labels are immaterial: every kernel tap receives the same vector.
    # Membership values can collapse those rows onto one apparent tap (notably
    # for dead all-zero QAT channels), so expose the whole channel to the global
    # matcher.  This changes no possible assembled tensor.
    for ci in range(C_out):
        idxs = [i for i, slots in enumerate(slot_cands)
                if slots and set(slot // kk for slot in slots) == {ci}]
        if len(idxs) != kk:
            continue
        first = np.asarray(slopes[idxs[0]], dtype=np.int64)
        if all(np.array_equal(first, np.asarray(slopes[i], dtype=np.int64))
               and (not include_intercepts or
                    int(intercepts[i]) == int(intercepts[idxs[0]]))
               for i in idxs[1:]):
            full = list(range(ci * kk, (ci + 1) * kk))
            for i in idxs:
                slot_cands[i] = full
            info["homogeneous_channels_relaxed"] += 1

    assign, owner = _match_rows_to_slots(slot_cands, C_out * kk)
    if assign is None or len(assign) != C_out * kk:
        info["matching_failures"] = 1
        info["channels_seen"] = 0
        return W, b, info

    ambiguous_comps = []
    for comp in _alternating_sccs(slot_cands, assign, owner):
        if len(comp) <= 1:
            continue
        first = np.asarray(slopes[comp[0]], dtype=np.int64)
        if all(np.array_equal(first, np.asarray(slopes[i], dtype=np.int64))
               and (not include_intercepts or
                    int(intercepts[i]) == int(intercepts[comp[0]]))
               for i in comp[1:]):
            info["assignment_harmless_components"] += 1
        else:
            ambiguous_comps.append(sorted(comp))
    info["assignment_ambiguous_components"] = len(ambiguous_comps)

    if ambiguous_comps and evidence and bgmap is not None:
        # Every alternative perfect matching is confined to an alternating SCC.
        # ``None`` means complete enumeration with no node cutoff; low-bit
        # certification uses that mode after exact tap-multiplicity inversion.
        nodes = [0]
        exhausted = [False]
        component_options = []

        for comp in ambiguous_comps:
            slots = set(assign[i] for i in comp)
            order = sorted(comp,
                           key=lambda i: len(set(slot_cands[i]) & slots))
            options = []

            def enumerate_component(q, used, chosen):
                nodes[0] += 1
                if progress is not None and nodes[0] % 100000 == 0:
                    progress("assignment-enumerate", layer=progress_layer,
                             candidates=nodes[0], redraws=0)
                if (assignment_node_budget is not None
                        and nodes[0] > int(assignment_node_budget)):
                    exhausted[0] = True
                    return
                if q == len(order):
                    options.append(dict(chosen))
                    return
                i = order[q]
                for slot in sorted(set(slot_cands[i]) & slots):
                    if slot in used:
                        continue
                    used.add(slot)
                    chosen[i] = slot
                    enumerate_component(q + 1, used, chosen)
                    chosen.pop(i, None)
                    used.remove(slot)
                    if exhausted[0]:
                        return

            enumerate_component(0, set(), {})
            component_options.append(options)
            if exhausted[0] or not options:
                break

        feasible = 0
        tensor_keys = {}
        representative = [None]
        witnesses = []

        def evidence_matches(candidate):
            for ev in evidence:
                terms = ev.get("terms")
                if terms is None:  # backward-compatible unit-test evidence
                    terms = [{"posof": ev["posof"], "u": ev["u"]}]
                pred = assignment_query_counter(
                    candidate, slopes, ev.get("bgmap", bgmap), k, terms)
                if pred != Counter(ev["observed"]):
                    return False
            return True

        def tensor_key(candidate):
            rows_by_slot = [-1] * (C_out * kk)
            for i, slot in enumerate(candidate):
                rows_by_slot[int(slot)] = i
            if not include_intercepts:
                # The residual background can anchor output-channel labels, so
                # keep their order in the key for the conv2 path.
                return (tuple(np.asarray(slopes[i], dtype=np.int64).tobytes()
                              for i in rows_by_slot),)
            # A plain affine reply is observable only up to an output-row
            # permutation.  Compare the multiset of complete [W | b] rows,
            # rather than treating a whole-channel swap inside an equal-bias
            # group as a different tensor.  Partial tap swaps still alter a
            # row signature and therefore remain distinct.
            channel_keys = []
            for ci in range(C_out):
                wrow = np.zeros(C_in * kk, dtype=np.int64)
                bvals = set()
                for t in range(kk):
                    row = rows_by_slot[ci * kk + t]
                    wrow[np.arange(C_in) * kk + t] = np.asarray(
                        slopes[row], dtype=np.int64)
                    bvals.add(int(intercepts[row]))
                channel_keys.append((tuple(sorted(bvals)), wrow.tobytes()))
            return tuple(sorted(channel_keys))

        candidate = list(assign)

        def combine(q):
            nonlocal feasible
            nodes[0] += 1
            if progress is not None and nodes[0] % 100000 == 0:
                progress("assignment-combine", layer=progress_layer,
                         candidates=nodes[0], redraws=0,
                         feasible=feasible,
                         tensor_classes=len(tensor_keys))
            if (assignment_node_budget is not None
                    and nodes[0] > int(assignment_node_budget)):
                exhausted[0] = True
                return
            if q == len(component_options):
                if evidence_matches(candidate):
                    feasible += 1
                    key = tensor_key(candidate)
                    if key not in tensor_keys:
                        tensor_keys[key] = True
                        witnesses.append(list(candidate))
                        if representative[0] is None:
                            representative[0] = list(candidate)
                return
            for option in component_options[q]:
                old = {i: candidate[i] for i in option}
                for i, slot in option.items():
                    candidate[i] = slot
                combine(q + 1)
                for i, slot in old.items():
                    candidate[i] = slot
                if exhausted[0] or len(tensor_keys) > 1:
                    return

        if (not exhausted[0] and component_options and
                all(component_options)):
            combine(0)
        info["evidence_search_nodes"] = int(nodes[0])
        info["evidence_feasible_assignments"] = int(feasible)
        info["evidence_distinct_tensors"] = int(len(tensor_keys))
        info["evidence_search_exhausted"] = bool(exhausted[0])
        if len(witnesses) > 1:
            info["_evidence_witness_assignments"] = witnesses[:2]
        if not exhausted[0] and len(tensor_keys) == 1:
            assign = representative[0]
            ambiguous_comps = []
            info["assignment_ambiguous_components"] = 0
            info["evidence_certified"] = True

    if ambiguous_comps:
        info["matching_failures"] = len(ambiguous_comps)
        info["channels_seen"] = len(set(slot // kk for slot in assign))
        return W, b, info

    bychan = {}
    for i, slot in enumerate(assign):
        ci, t = divmod(slot, kk)
        W[ci, np.arange(C_in) * kk + t] = slopes[i]
        bychan.setdefault(ci, []).append(i)
    for ci, idxs in bychan.items():
        b[ci] = intercepts[idxs[0]] if idxs else 0
    info["channels_seen"] = len(bychan)
    info["channels_resolved"] = len(bychan)
    info["assignment_certified"] = True
    return W, b, info


def certify_with_separating_queries(cands, slopes, intercepts, C_out, C_in,
                                    bgmap, pls, stride, k, Ho, Wo, C, A,
                                    evidence, initial, do_query, rng,
                                    include_intercepts=True,
                                    max_queries=16, search_tries=320,
                                    alternative_query=None,
                                    query_channel_masks=None,
                                    assignment_node_budget=200000,
                                    progress=None, progress_layer=None):
    """Eliminate exact-matching counterexamples with adaptive linkage queries.

    ``assemble_from_candidates`` returns two public witness assignments whenever
    the accumulated transcript admits two different tensors.  This routine
    searches for a sparse multi-pixel query on which their predicted reply
    multisets differ, obtains that reply, and reruns the exhaustive certifier.
    Each iteration removes at least one current witness; no assignment is
    accepted from a prediction alone.
    """
    W, b, info = initial
    nqueries = 0
    prediction_matches = []
    query_sources = []
    search_failures = 0
    while info.get("matching_failures") and nqueries < int(max_queries):
        witnesses = info.pop("_evidence_witness_assignments", None)
        if not witnesses or len(witnesses) < 2:
            break
        sep = separating_multiplacement_query(
            witnesses[0], witnesses[1], slopes, bgmap, pls, stride, k,
            Ho, Wo, C, A, rng, tries=search_tries,
            channel_masks=query_channel_masks)
        if sep is not None:
            pixel_values, terms, pred_a, pred_b = sep
            query_result = do_query(pixel_values, terms)
            query_bgmap = bgmap
            if (isinstance(query_result, tuple)
                    and len(query_result) == 2):
                kept, query_bgmap = query_result
                query_bgmap = np.asarray(query_bgmap, dtype=np.int64)
                pred_a = assignment_query_counter(
                    witnesses[0], slopes, query_bgmap, k, terms)
                pred_b = assignment_query_counter(
                    witnesses[1], slopes, query_bgmap, k, terms)
            else:
                kept = query_result
            observed = Counter(int(v) for v in np.asarray(kept).ravel())
            source = "primary-input"
        elif alternative_query is not None:
            alternative = alternative_query(witnesses[0], witnesses[1])
            if alternative is None:
                search_failures += 1
                break
            terms = alternative["terms"]
            observed = Counter(alternative["observed"])
            query_bgmap = alternative["bgmap"]
            pred_a = Counter(alternative["pred_a"])
            pred_b = Counter(alternative["pred_b"])
            source = str(alternative.get("source", "alternative-context"))
        else:
            search_failures += 1
            break
        prediction_matches.append(int(observed == pred_a)
                                  + int(observed == pred_b))
        query_sources.append(source)
        evidence.append({"terms": terms, "observed": observed,
                         "bgmap": query_bgmap})
        nqueries += 1
        W, b, info = assemble_from_candidates(
            cands, slopes, intercepts, C_out, C_in, k,
            evidence=evidence, bgmap=bgmap,
            include_intercepts=include_intercepts,
            assignment_node_budget=assignment_node_budget,
            progress=progress, progress_layer=progress_layer)
    info.pop("_evidence_witness_assignments", None)
    info["separating_queries"] = int(nqueries)
    info["separating_prediction_matches"] = prediction_matches
    info["separating_query_sources"] = query_sources
    info["separating_query_search_failures"] = int(search_failures)
    return W, b, info, nqueries


# --------------------------------------------------------------- the chain
def _strip(rec):
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def extract_chain_partial(net, T=3, seed=0, noise_law="Gaussian", H0=32,
                          log=print, deadline=None, longdouble=True,
                          diagnostics=True, probe_tries=80, sep_tries=80,
                          repair_attempts=0, max_records=0,
                          probe_range_bits=0, weight_bits=8,
                          progress=None):
    """Locate-then-control extraction of a quantised ResNet-20 under a fresh
    uniform permutation of ALL output coordinates per group per session, on the
    feature-map interface, in residual mode R3.

    Order inside a block.  The shortcut S is recovered BEFORE conv2, which is the
    opposite of lib/extract_graph.py.  The reason is specific to this threat
    model: the isolation step needs the client to predict the whole background of
    the observed reply, and the retained input of the sum round contributes S
    times the preceding round's probe map to that background.  Recovering S first
    with a frame-invariant (zero) primary input makes that contribution known
    before conv2 is attacked.  The shortcut LTA needs no frame for the primary
    input and only the preceding group's frame for the retained one.
    """
    from .lta import noise_fns_bounded
    from .lta_run import (lta_run_is_certified, run_lta,
                          require_lta_run_certified,
                          recovery_record_is_certified)
    from .verify import (canonicalise, row_exactness, row_permutation,
                         frame_check, canonical_column_matrix)
    from .resnet20 import IntResNet20

    A = net.A
    rounds, meta = build_r3_rounds(net, H0)
    group_source_layer = {}
    for round_spec in rounds:
        source_layer = str(round_spec.name)
        if source_layer.endswith(".conv2+shortcut"):
            source_layer = source_layer[:-len(".conv2+shortcut")] + ".conv2"
        group_source_layer[int(round_spec.group)] = source_layer
    block_index_by_name = {
        str(block["name"]): int(index)
        for index, block in enumerate(net.blocks)
    }
    rng_o = np.random.default_rng([seed, 1])
    rng_a = np.random.default_rng([seed, 2])
    noise_fn = noise_fns_bounded(rng_o)[noise_law]
    message_max = ((1 << int(probe_range_bits)) - 1
                   if probe_range_bits else int(A))
    oracle = PartialOracle(
        rounds, A, noise_fn, rng_o, longdouble=longdouble,
        message_max=message_max)
    attack = PartialAttack(oracle, A, rng_a)
    Pchan = {-1: None}
    live_map = {-1: None}
    group_need = {}
    group_requires_complete_probe = {}
    for _q, _rr in enumerate(rounds):
        for _sp in _rr.inputs:
            if _sp["kind"] != "new" or _sp["frame"] < 0:
                continue
            if not _sp.get("pool"):
                group_requires_complete_probe[_sp["frame"]] = True
            _C, _Hi, _Wi = _sp["in_shape"]
            _cur = group_need.setdefault(_sp["frame"], [])
            for _p in required_placements(_Hi, _Wi, _sp["stride"], _sp["k"],
                                          bool(_sp.get("pool"))):
                if _p not in _cur:
                    _cur.append(_p)
            if (probe_range_bits and int(_sp["stride"]) == 2
                    and int(_sp["k"]) == 3 and not _sp.get("pool")):
                for _p in [(0, 2), (1, 2), (2, 0), (2, 1), (2, 2)]:
                    if (0 <= _p[0] < _Hi and 0 <= _p[1] < _Wi
                            and _p not in _cur):
                        _cur.append(_p)
    recovered = {}
    retained_shortcut_limits = {}
    probe_canon = {}
    probe_builders = {}
    records = []
    omission_ledger = {}
    stopped = ""
    repairs = 0
    t0 = time.time()

    def emit(stage, **fields):
        if progress is not None:
            progress(stage, **fields)

    def build_omission_metadata(source_group, channels, consumer_edge, owner,
                          parameter, block_index, output_rows, kernel, stride,
                          source_shape, output_shape, shortcut_type=None,
                          pooling=None):
        """Describe every input column omitted from ordinary extraction."""
        if int(source_group) < 0:
            return []
        source_layer = group_source_layer[int(source_group)]
        width = int(kernel) * int(kernel)
        records = []
        for channel in sorted(int(value) for value in channels):
            start = channel * width
            stop = start + width
            records.append({
                "edge_id": "%s:%d->%s:%s[%d:%d]" % (
                    source_layer, channel, consumer_edge, parameter,
                    start, stop),
                "source_layer": source_layer,
                "source_channel": channel,
                "consumer_edge": str(consumer_edge),
                "owner": str(owner),
                "block_index": (None if block_index is None
                                else int(block_index)),
                "parameter": str(parameter),
                "column_start": int(start),
                "column_stop": int(stop),
                "expected_coefficient_count": int(output_rows) * width,
                "kernel": int(kernel),
                "stride": int(stride),
                "padding": int(kernel) // 2 if int(kernel) > 1 else 0,
                "source_shape": [int(value) for value in source_shape],
                "output_shape": [int(value) for value in output_shape],
                "shortcut_type": (None if shortcut_type is None
                                  else str(shortcut_type)),
                "pooling": (None if pooling is None else str(pooling)),
                "dependency_set": [],
            })
        return records

    emit("extract-start", candidates=0, redraws=0)

    def zero_reply(r):
        pl = {q: [("zero",)] * rounds[q].n_new for q in range(r + 1)}
        return attack.run_session(pl, r)

    def bias_multiset(r):
        y = zero_reply(r)
        u, c = np.unique(y, return_counts=True)
        sh = rounds[r].out_shape
        hw = 1 if len(sh) == 1 else sh[1] * sh[2]
        ok = bool(np.all(c % hw == 0))
        return u, (c // hw).astype(np.int64), ok

    # ---------------------------------------------------------------- layers
    def do_conv(item):
        r, g = item["round"], item["group"]
        spec = rounds[r].inputs[0]
        C_in, H, Win = spec["in_shape"]
        st, k = spec["stride"], spec["k"]
        C_out, Ho, Wo = rounds[r].out_shape
        gfr = spec["frame"]
        Sc = canonical_column_matrix(spec["W"], Pchan.get(gfr), k * k)
        b_t = np.asarray(rounds[r].b, dtype=np.int64)
        s0 = oracle.n_sessions
        rec = {"layer": item["layer"], "round": r, "group": g, "kind": "conv",
               "C_out": C_out, "C_in": C_in, "H_in": H, "H_out": Ho,
               "stride": st, "kernel": k,
               "coordinates_nominal": int(C_out * Ho * Wo)}
        # A channel of the preceding layer whose recovered row is identically zero
        # is constant in every reply, so no query can locate its coordinates.  Its
        # activation is the public constant clip(rint(ReLU(b)/eta)); when that is
        # zero the channel feeds zero and its columns are irrelevant to the
        # function, which the client certifies from its own recovered matrix.
        kk = k * k
        live = live_map.get(gfr)
        live_idx = (np.arange(C_in, dtype=np.int64) if live is None
                    else np.asarray(live, dtype=np.int64))
        C_live = int(live_idx.size)
        cols = (live_idx[:, None] * kk + np.arange(kk)).ravel()
        dead_cols = np.setdiff1d(np.arange(C_in * kk), cols)
        Sc_cmp = np.array(Sc, copy=True)
        Sc_cmp[:, dead_cols] = 0
        Sc_live = np.ascontiguousarray(Sc[:, cols])
        rec["input_channels_live"] = C_live
        rec["input_channels_dead"] = int(C_in - C_live)
        rec["d_lta"] = C_live
        dead_input_channels = np.setdiff1d(
            np.arange(C_in, dtype=np.int64), live_idx)
        consumer_block = (item["layer"][:-len(".conv1")]
                          if item["layer"].endswith(".conv1") else None)
        consumer_block_index = (block_index_by_name[consumer_block]
                                if consumer_block is not None else None)
        merge_omission_edges(omission_ledger, build_omission_metadata(
            gfr, dead_input_channels, item["layer"],
            "block" if consumer_block is not None else "stem",
            "W1" if consumer_block is not None else "W",
            consumer_block_index, C_out, k, st,
            (C_in, H, Win), (C_out, Ho, Wo),
            (net.blocks[consumer_block_index]["shortcut"]
             if consumer_block_index is not None else None)))

        def _emb(xq, _p, _C=C_in, _li=live_idx):
            full = np.zeros(_C, dtype=np.int64)
            full[_li] = np.asarray(xq, dtype=np.int64)
            return ("pixels", {_p: full})
        bv, bc, bok = bias_multiset(r)
        rec["bias_multiset_recovered"] = bok
        rec["distinct_bias_values"] = int(bv.size)
        rec["bias_collisions"] = int(C_out - bv.size)
        pls_avail = (required_placements(H, Win, st, k) if gfr < 0
                     else group_need.get(gfr, placements(H, Win)))
        rec["addressable_placements"] = [list(p) for p in pls_avail]
        cov, missing = coverage_placements(H, Win, st, k, pls_avail)
        rec["coverage_placements"] = [list(p) for p in cov]
        rec["taps_not_covered_by_coverage_set"] = missing
        slopes, intercepts, cands, lta_recs = [], [], [], []
        lta_query_maxes = []
        iso_fail = 0
        for p in cov:
            taps = taps_of(p, st, k, Ho, Wo)
            nr = len(reach(p, st, k, Ho, Wo))
            Wst = np.concatenate(
                [Sc_live.reshape(C_out, C_live, kk)[:, :, t] for t in taps],
                axis=0)
            bst = np.concatenate([b_t for _ in taps])
            probe_range = declared_lta_probe_range(
                A, T, probe_range_bits, C_live, weight_bits,
                int(np.abs(bv).max()), coefficient_bound_available=True)
            query_max = probe_range["query_max"]
            # Line tracking draws its anchors from rng_a.  An uncertified
            # placement is retried with fresh anchors; certification is
            # unchanged, so a retry can only replace a refusal.
            lta_attempts = 0
            for lta_attempts in range(1, 4):
                ch = IsolatedChannel(Wst, bst, query_max, attack, r, 0, r,
                                     {r: [("zero",)]},
                                     lambda xq, _p=p: _emb(xq, _p),
                                     bv, bc * (Ho * Wo - nr), nr * C_out)
                out = run_lta(Wst, bst, query_max, T, rng_a, None,
                              channel=ch, deadline=deadline,
                              diagnostics=diagnostics)
                if lta_run_is_certified(out):
                    break
            lta_query_maxes.append(int(query_max))
            if probe_range_bits:
                out["probe_range"] = probe_range
            require_lta_run_certified(
                out, "%s placement %s" % (item["layer"], p))
            Wr, br = out.pop("_W_rec"), out.pop("_b_rec")
            out.pop("_x0")
            iso_fail += ch.isolation_failures
            lr = _strip(out)
            lr.update({"placement": list(p), "taps": taps,
                       "isolation_failures": int(ch.isolation_failures),
                       "informative_entries": int(nr * C_out)})
            if lta_attempts > 1:
                lr["lta_attempts"] = int(lta_attempts)
            lta_recs.append(lr)
            for i in range(Wr.shape[0]):
                slopes.append(Wr[i])
                intercepts.append(int(br[i]))
                cands.append(set(taps))
        rec["lta_runs"] = lta_recs
        assignment_query_max = max(lta_query_maxes or [int(A)])
        low_bit_code = bool(assignment_query_max > A)
        if low_bit_code:
            rec["assignment_query_max"] = int(assignment_query_max)
            rec["assignment_certificate"] = "injective-affine-code"
        rec["isolation_failures"] = int(iso_fail)
        rec["informative_entries_per_query"] = int(
            len(reach(cov[0], st, k, Ho, Wo)) * C_out) if cov else 0
        # Channels from the shared intercept.  Every one of a channel's kk rows
        # has intercept b[c], so a group of kk rows is one channel; a group of
        # 2 kk rows means two channels share a bias.  Tensor-identical channels
        # need no split; otherwise observe two taps ADDING at one output
        # coordinate, which is what the linkage query does.
        groups = {}
        for i, bb in enumerate(intercepts):
            groups.setdefault(int(bb), []).append(i)
        rec["bias_groups"] = len(groups)
        rec["channels_from_bias"] = len(groups)
        rec["bias_groups_oversized"] = int(
            sum(1 for v in groups.values() if len(v) != kk))
        assignment_pls = list(pls_avail)
        if low_bit_code and gfr < 0:
            for placement in placements(H, Win):
                if placement not in assignment_pls:
                    assignment_pls.append(placement)
            rec["assignment_boundary_placements"] = [
                list(placement) for placement in assignment_pls]
        assignment_masks = None
        if gfr >= 0:
            sources = [q for q in attack.probes
                       if rounds[q].group == gfr]
            if sources:
                source = max(sources)
                located = probe_writable_mask(
                    attack.probes[source], (C_in, H, Win))
                assignment_masks = {}
                for y in range(H):
                    for x in range(Win):
                        available = np.asarray(
                            located[live_idx, y, x], dtype=bool)
                        if not available.any():
                            continue
                        p = (int(y), int(x))
                        assignment_masks[p] = available
                        if p not in assignment_pls:
                            assignment_pls.append(p)
                rec["assignment_locatable_placements"] = len(
                    assignment_pls)
                rec["assignment_extra_placements"] = int(
                    len(assignment_pls) - len(pls_avail))
                rec["assignment_extra_locatable_coordinates"] = int(sum(
                    int(mask.sum()) for p, mask in assignment_masks.items()
                    if p not in set(pls_avail)))
        membership_pls = list(assignment_pls)
        if low_bit_code and assignment_masks is not None:
            membership_pls = [
                placement for placement in pls_avail
                if (tuple(placement) in assignment_masks
                    and bool(np.all(assignment_masks[tuple(placement)])))
            ]
            rec["assignment_fully_located_placements"] = [
                list(placement) for placement in membership_pls]
            if not membership_pls:
                rec["assignment_uses_masked_membership_only"] = True
        link_q, link_fail, partners, conn = 0, 0, [], None
        pair_queries, pair_connected = [], None
        if rec["bias_groups_oversized"]:
            linkage_placements = list(pls_avail)
            partners, conn = linkage_plan(
                cov[0], linkage_placements, st, k, Ho, Wo)
            rec["linkage_partners"] = [list(q) for q in partners]
            rec["linkage_tap_graph_connected"] = conn
            if low_bit_code:
                pair_queries, pair_connected = linkage_pair_plan(
                    linkage_placements, st, k, Ho, Wo)
                rec["assignment_pair_placements"] = [
                    [list(first), list(second)]
                    for first, second in pair_queries]
                rec["assignment_pair_tap_graph_connected"] = bool(
                    pair_connected)
        linkage_evidence = []
        assignment_leftovers = [0]
        pair_draws = [0]
        pair_max_abs_reply = [0]
        pair_range = None
        add_pair_draw = None
        nonhomogeneous = []
        if low_bit_code:
            for idxs in groups.values():
                if (len(idxs) != kk and homogeneous_group_channel_choices(
                        idxs, slopes, kk, 0) is None):
                    nonhomogeneous.extend(idxs)
        if low_bit_code and nonhomogeneous:
            if not pair_connected:
                rec["assignment_pair_plan_unconnected"] = True
            pair_range = declared_lta_probe_range(
                A, T, probe_range_bits, 2 * min(C_live, 32), weight_bits,
                int(np.abs(bv).max()), coefficient_bound_available=True)
            pair_max = int(pair_range["query_max"])

            channel_subsets = [
                np.arange(start, min(start + 32, C_live), dtype=np.int64)
                for start in range(0, C_live, 32)
            ] if C_live > 32 else [np.arange(C_live, dtype=np.int64)]

            def add_pair_draw():
                for first_pixel, second_pixel in pair_queries:
                    for channel_subset in channel_subsets:
                        first_values = np.zeros(C_live, dtype=np.int64)
                        second_values = np.zeros(C_live, dtype=np.int64)
                        first_values[channel_subset] = rng_a.integers(
                            0, pair_max + 1,
                            size=channel_subset.size).astype(np.int64)
                        second_values[channel_subset] = rng_a.integers(
                            0, pair_max + 1,
                            size=channel_subset.size).astype(np.int64)
                        if assignment_masks is not None:
                            first_values[~assignment_masks.get(
                                tuple(first_pixel),
                                np.zeros(C_live, dtype=bool))] = 0
                            second_values[~assignment_masks.get(
                                tuple(second_pixel),
                                np.zeros(C_live, dtype=bool))] = 0
                        first_full = np.zeros(C_in, dtype=np.int64)
                        first_full[live_idx] = first_values
                        second_full = np.zeros(C_in, dtype=np.int64)
                        second_full[live_idx] = second_values
                        first_reach = reach(
                            first_pixel, st, k, Ho, Wo)
                        second_reach = reach(
                            second_pixel, st, k, Ho, Wo)
                        affected = sorted(set(
                            (y, x) for y, x, _tap in
                            first_reach + second_reach))
                        reply = attack.run_session(
                            {r: [("pixels", {
                                first_pixel: first_full,
                                second_pixel: second_full})]}, r)
                        kept, leftover = subtract_multiset(
                            reply, bv, bc * (Ho * Wo - len(affected)))
                        assignment_leftovers[0] += int(leftover)
                        expected = int(len(affected) * C_out)
                        if leftover or kept.size != expected:
                            raise RuntimeError(
                                "%s pair isolation mismatch: leftover=%d, "
                                "kept=%d, expected=%d" %
                                (item["layer"], leftover,
                                 kept.size, expected))
                        if kept.size:
                            pair_max_abs_reply[0] = max(
                                pair_max_abs_reply[0],
                                int(np.abs(kept).max()))
                        linkage_evidence.append({
                            "terms": [
                                {"posof": {int(tap): (int(y), int(x))
                                           for y, x, tap in first_reach},
                                 "u": first_values.copy()},
                                {"posof": {int(tap): (int(y), int(x))
                                           for y, x, tap in second_reach},
                                 "u": second_values.copy()},
                            ],
                            "observed": Counter(
                                int(value) for value in
                                np.asarray(kept).ravel()),
                        })
                pair_draws[0] += 1

            add_pair_draw()
            add_pair_draw()
            link_q += len(linkage_evidence)
            rec.update({
                "assignment_pair_draws": int(pair_draws[0]),
                "assignment_pair_query_max": int(pair_max),
                "assignment_pair_public_bound": int(
                    pair_range["background_absmax"]
                    + 2 * min(C_live, 32)
                    * pair_range["coefficient_bound"] * pair_max),
                "assignment_pair_channel_subset_size": int(
                    min(C_live, 32)),
                "assignment_pair_channel_subsets": int(len(channel_subsets)),
                "assignment_pair_max_abs_reply": int(pair_max_abs_reply[0]),
            })

        def split_group(idxs, bb, n_draw=3, thr=2):
            nq = 0
            exact_draw = None
            if low_bit_code:
                pair_range = declared_lta_probe_range(
                    A, T, probe_range_bits, 2 * C_live, weight_bits,
                    int(np.abs(bv).max()), coefficient_bound_available=True)
                pair_max = int(pair_range["query_max"])
                first, second, search_attempts = find_injective_affine_pair_code(
                    slopes, intercepts, list(range(len(slopes))), pair_max)
                if first is None:
                    return None, nq
                exact_draw = (first, second)
                n_draw, thr = 1, 1
                rec.setdefault("affine_pair_codes", []).append({
                    "bias": int(bb),
                    "first": first.tolist(),
                    "second": second.tolist(),
                    "query_max": pair_max,
                    "search_attempts": int(search_attempts),
                    "injective": True,
                })
            for _att in range(1 if exact_draw is not None else 4):
                votes = {}
                for p2 in partners:
                    pairs, both, inf = linkage_pairs(cov[0], p2, st, k, Ho, Wo)
                    if not pairs:
                        continue
                    for _d in range(n_draw):
                        if exact_draw is None:
                            uu = rng_a.integers(
                                0, A + 1, size=C_live).astype(np.int64)
                            vv = rng_a.integers(
                                0, A + 1, size=C_live).astype(np.int64)
                        else:
                            uu, vv = exact_draw
                        f1 = np.zeros(C_in, dtype=np.int64)
                        f1[live_idx] = uu
                        f2 = np.zeros(C_in, dtype=np.int64)
                        f2[live_idx] = vv
                        y = attack.run_session(
                            {r: [("pixels", {cov[0]: f1, p2: f2})]}, r)
                        kept, lo = subtract_multiset(
                            y, bv, bc * (Ho * Wo - len(inf)))
                        nq += 1
                        obs = set(int(z) for z in kept)
                        su = {i: int(np.dot(slopes[i], uu)) for i in idxs}
                        sv = {j: int(np.dot(slopes[j], vv)) for j in idxs}
                        for i in idxs:
                            for j in idxs:
                                if i == j:
                                    continue
                                if su[i] + sv[j] + bb in obs:
                                    pair = (min(i, j), max(i, j))
                                    votes[pair] = votes.get(pair, 0) + 1
                adj = {i: set() for i in idxs}
                for (i, j), count in votes.items():
                    if count >= thr:
                        adj[i].add(j)
                        adj[j].add(i)
                comps, seen = [], set()
                for i in idxs:
                    if i in seen:
                        continue
                    stack, comp = [i], []
                    seen.add(i)
                    while stack:
                        current = stack.pop()
                        comp.append(current)
                        for neighbour in adj[current]:
                            if neighbour not in seen:
                                seen.add(neighbour)
                                stack.append(neighbour)
                    comps.append(sorted(comp))
                if all(len(comp) == kk for comp in comps):
                    return comps, nq
            return None, nq

        chan_choices, chan_bias = {}, []
        rec["homogeneous_bias_groups_relaxed"] = 0
        rec["bias_groups_deferred_to_global_assignment"] = 0
        for bb in sorted(groups):
            idxs = groups[bb]
            if len(idxs) == kk:
                ci = len(chan_bias)
                chan_choices.update({i: [ci] for i in idxs})
                chan_bias.append(bb)
                continue
            if low_bit_code:
                relaxed = homogeneous_group_channel_choices(
                    idxs, slopes, kk, len(chan_bias))
                if relaxed is not None:
                    choices, channels = relaxed
                    chan_choices.update(choices)
                    chan_bias.extend([bb] * len(channels))
                    rec["homogeneous_bias_groups_relaxed"] += 1
                    continue
                link_fail += 1
                choices, channels = unresolved_group_channel_choices(
                    idxs, kk, len(chan_bias))
                chan_choices.update(choices)
                chan_bias.extend([bb] * len(channels))
                rec["bias_groups_deferred_to_global_assignment"] += 1
                continue
            comps, nq = split_group(idxs, bb)
            link_q += nq
            if comps is None:
                relaxed = homogeneous_group_channel_choices(
                    idxs, slopes, kk, len(chan_bias))
                if relaxed is not None:
                    choices, channels = relaxed
                    chan_choices.update(choices)
                    chan_bias.extend([bb] * len(channels))
                    rec["homogeneous_bias_groups_relaxed"] += 1
                    continue
                link_fail += 1
                deferred = unresolved_group_channel_choices(
                    idxs, kk, len(chan_bias))
                if deferred is None:
                    # An incomplete channel multiplicity cannot be repaired by
                    # assignment; leave the record uncertified.
                    comps = [idxs[z:z + kk]
                             for z in range(0, len(idxs), kk)]
                else:
                    choices, channels = deferred
                    chan_choices.update(choices)
                    chan_bias.extend([bb] * len(channels))
                    rec["bias_groups_deferred_to_global_assignment"] += 1
                    continue
            for c in comps:
                ci = len(chan_bias)
                chan_choices.update({i: [ci] for i in c})
                chan_bias.append(bb)
        rec["linkage_queries"] = link_q
        rec["linkage_failures"] = link_fail
        rec["channels_after_linkage"] = len(chan_bias)
        cand2 = [[(ci, t) for ci in chan_choices[i]
                  for t in sorted(cands[i])]
                 for i in range(len(cands))]
        bgmap = np.zeros((max(C_out, len(chan_bias)), Ho, Wo), dtype=np.int64)
        for i, v in enumerate(chan_bias):
            bgmap[i, :, :] = v
        Rw = np.stack(slopes) if slopes else np.zeros((0, C_live), np.int64)
        Rb = np.asarray(intercepts, dtype=np.int64)
        cand0 = [list(c) for c in cand2]
        nmq, attempt, ainfo = 0, 0, None
        all_membership_evidence = (
            list(linkage_evidence) if low_bit_code else [])

        def do_q(pm, taps_m, posof, _u):
            nr = len(posof)
            effective_u = np.asarray(_u, dtype=np.int64).copy()
            if assignment_masks is not None:
                effective_u[~assignment_masks.get(
                    tuple(pm), np.zeros(C_live, dtype=bool))] = 0
            y = attack.run_session({r: [_emb(effective_u, pm)]}, r)
            kept, leftover = subtract_multiset(
                y, bv, bc * (Ho * Wo - nr))
            assignment_leftovers[0] += int(leftover)
            expected = int(nr * C_out)
            if leftover or kept.size != expected:
                raise RuntimeError(
                    "%s membership isolation mismatch: leftover=%d, kept=%d, "
                    "expected=%d" % (item["layer"], leftover,
                                      kept.size, expected))
            return kept, bgmap, effective_u

        emit("assignment-start", layer=item["layer"],
             candidates=sum(len(candidate) for candidate in cand0), redraws=0)
        if low_bit_code:
            code_search_bound = affine_code_search_bound(
                slopes, assignment_query_max)
            emit("affine-code-start", layer=item["layer"],
                 candidates=code_search_bound, redraws=0)
            retained_accepts = None
            if item["layer"].endswith(".conv1"):
                block_name = item["layer"][:-len(".conv1")]
                shortcut_name = block_name + ".shortcut"
                if shortcut_name in recovered:
                    shortcut_matrix = np.asarray(
                        recovered[shortcut_name]["W"], dtype=np.int64)
                    shortcut_bias = np.asarray(
                        recovered[shortcut_name]["b"], dtype=np.int64)

                    def retained_accepts(candidate, _max_abs):
                        full = np.zeros(C_in, dtype=np.int64)
                        full[live_idx] = np.asarray(
                            candidate, dtype=np.int64)
                        reply = shortcut_bias + shortcut_matrix @ full
                        return int(np.abs(reply).max()) <= 32767

                    rec["affine_code_retained_reply_checked"] = True
            code, code_attempts, code_info = (
                find_injective_affine_code_with_info(
                    slopes, intercepts, assignment_query_max,
                    accept_code=retained_accepts))
            membership_code = code
            if code is None:
                # No single injective code fits the reply and retained
                # limits.  A separating family is enough: each type is
                # inverted from a code in which its label is unique.
                family = build_separating_code_family(
                    slopes, intercepts, assignment_query_max,
                    seed=20261219 + int(r), accept_code=retained_accepts)
                if family is None:
                    raise RuntimeError(
                        "%s has no injective affine code or separating code "
                        "family in [0,%d]^%d" %
                        (item["layer"], assignment_query_max, C_live))
                membership_code = family
                code = np.asarray(family[0], dtype=np.int64)
                rec["affine_membership_code"] = {
                    "values": code.tolist(),
                    "family_size": int(len(family)),
                    "family_query_max": int(max(
                        int(np.asarray(item_code).max())
                        for item_code in family)),
                    "public_query_max": int(assignment_query_max),
                    "injective": False,
                    "separating_family": True,
                }
            else:
                rec["affine_membership_code"] = {
                    "values": code.tolist(),
                    "query_max": int(code_info["accepted_query_max"]),
                    "public_query_max": int(assignment_query_max),
                    "search_attempts": int(code_attempts),
                    "search_bound": int(code_info["work_bound"]),
                    "examined_pairs": int(code_info["examined_pairs"]),
                    "max_abs_reply": int(code_info["max_abs_reply"]),
                    "unsatisfiable_pairs": int(
                        code_info["unsatisfiable_pairs"]),
                    "injective": True,
                }
            attempt = 1
            ubad = 0
            cand2 = [list(c) for c in cand0]
            if membership_pls:
                cand2, nq2, ev2 = refine_candidates_with_affine_code(
                    cand2, slopes, intercepts, bgmap, membership_pls,
                    st, k, Ho, Wo, membership_code, do_q)
            else:
                nq2, ev2 = 0, []
            if assignment_masks is not None:
                masked_pls = [
                    placement for placement in pls_avail
                    if (tuple(placement) in assignment_masks
                        and tuple(placement) not in set(membership_pls))
                ]
                if masked_pls:
                    cand2, nq_masked, ev_masked = (
                        refine_candidates_with_masked_affine_code(
                            cand2, slopes, intercepts, masked_pls,
                            assignment_masks, st, k, Ho, Wo, code, do_q,
                            accept_code=retained_accepts))
                    nq2 += nq_masked
                    ev2.extend(ev_masked)
                    rec["assignment_masked_membership_placements"] = [
                        list(placement) for placement in masked_pls]
            nmq += nq2
            all_membership_evidence.extend(ev2)
            unresolved_taps = [
                {"row": int(index),
                 "taps": sorted(set(int(tap) for _channel, tap in candidate)),
                 "channels": sorted(set(int(channel)
                                        for channel, _tap in candidate)),
                 "intercept": int(intercepts[index]),
                 "slope": np.asarray(slopes[index], dtype=np.int64).tolist()}
                for index, candidate in enumerate(cand2)
                if len(set(tap for _channel, tap in candidate)) != 1]
            rec["rows_tap_unresolved_after_membership"] = int(
                len(unresolved_taps))
            if unresolved_taps:
                rec["tap_unresolved_sample"] = unresolved_taps[:16]
                cand2, exchangeable_fixed = fix_exchangeable_identical_rows(
                    cand2, slopes, intercepts)
                rec["exchangeable_identical_rows_fixed"] = int(
                    exchangeable_fixed)
            while True:
                W_live, b_can, ainfo = assemble_grouped_with_forward_checking(
                    cand2, slopes, intercepts, C_out, C_live, k,
                    all_membership_evidence, bgmap,
                    include_intercepts=True, node_bound=1000000,
                    progress=emit, progress_layer=item["layer"])
                if (not ainfo.get("assignment_certified")
                        and ainfo.get("rows_without_fixed_tap")):
                    W_unfixed, b_unfixed, unfixed_info = (
                        assemble_grouped_with_unfixed_rows(
                            cand2, slopes, intercepts, C_out, C_live, k,
                            all_membership_evidence, bgmap,
                            include_intercepts=True, node_bound=1000000))
                    rec["assignment_unfixed_rows"] = {
                        key: value for key, value in unfixed_info.items()
                        if key.startswith("unfixed_")}
                    if unfixed_info.get("assignment_certified"):
                        W_live, b_can, ainfo = (
                            W_unfixed, b_unfixed, unfixed_info)
                if ainfo.get("assignment_certified"):
                    break
                if (pair_draws[0] >= 4 or not pair_queries
                        or add_pair_draw is None):
                    break
                previous_evidence = len(linkage_evidence)
                add_pair_draw()
                all_membership_evidence.extend(
                    linkage_evidence[previous_evidence:])
            rec.update({
                "assignment_pair_draws": int(pair_draws[0]),
                "assignment_pair_max_abs_reply": int(
                    pair_max_abs_reply[0]),
            })
        else:
            while attempt < 4:
                attempt += 1
                us, ubad = [], 0
                for _u in range(3):
                    uu, bad = best_membership_anchor(
                        cand0, slopes, bgmap, pls_avail, st, k, Ho, Wo,
                        C_live, A, rng_a, tries=sep_tries)
                    us.append(uu)
                    ubad = max(ubad, bad)
                    if bad == 0:
                        break
                cand2 = [list(c) for c in cand0]
                cand2, nq2, ev2 = refine_candidates(
                    cand2, slopes, bgmap, pls_avail, st, k, Ho, Wo,
                    us, do_q)
                nmq += nq2
                all_membership_evidence.extend(ev2)
                W_live, b_can, ainfo = assemble_from_candidates(
                    cand2, slopes, intercepts, C_out, C_live, k,
                    evidence=all_membership_evidence, bgmap=bgmap)
                if not ainfo["matching_failures"]:
                    break

        def do_multi(pixel_values, terms):
            pixels = {pm: _emb(u, pm)[1][pm]
                      for pm, u in pixel_values.items()}
            affected = set()
            for term in terms:
                affected.update(term["posof"].values())
            y = attack.run_session({r: [("pixels", pixels)]}, r)
            kept, leftover = subtract_multiset(
                y, bv, bc * (Ho * Wo - len(affected)))
            assignment_leftovers[0] += int(leftover)
            expected = int(len(affected) * C_out)
            if leftover or kept.size != expected:
                raise RuntimeError(
                    "%s separating isolation mismatch: leftover=%d, kept=%d, "
                    "expected=%d" % (item["layer"], leftover,
                                      kept.size, expected))
            return kept

        if low_bit_code:
            nq_sep = 0
        else:
            W_live, b_can, ainfo, nq_sep = certify_with_separating_queries(
                cand2, slopes, intercepts, C_out, C_live, bgmap,
                assignment_pls, st, k, Ho, Wo, C_live, A,
                all_membership_evidence, (W_live, b_can, ainfo),
                do_multi, rng_a, include_intercepts=True,
                query_channel_masks=assignment_masks,
                assignment_node_budget=200000,
                progress=emit, progress_layer=item["layer"])
        nmq += nq_sep
        rec["membership_anchor_collisions"] = ubad
        rec["membership_queries"] = nmq
        rec["membership_attempts"] = attempt
        rec["rows_still_ambiguous"] = int(sum(1 for c in cand2 if len(c) > 1))
        rec["assembly"] = ainfo
        if low_bit_code:
            rec["assignment_leftover_count"] = int(
                assignment_leftovers[0])
        emit("assignment-finish", layer=item["layer"],
             candidates=ainfo.get("evidence_feasible_assignments", 0),
             redraws=nmq,
             search_nodes=ainfo.get(
                 "search_nodes", ainfo.get("evidence_search_nodes", 0)),
             leftover=int(assignment_leftovers[0]),
             certified=bool(ainfo.get("assignment_certified")))
        W_can = np.zeros((C_out, C_in * kk), dtype=np.int64)
        W_can[:, cols] = W_live
        W_can, b_can = canonicalise(W_can, b_can)
        max_err, n_exact = row_exactness(W_can, b_can, Sc_cmp, b_t)
        P, n_matched = row_permutation(W_can, b_can, Sc_cmp, b_t)
        fok, ferr = frame_check(W_can, b_can, Sc_cmp, b_t, P)
        rec.update({"max_abs_error_up_to_row_perm": max_err,
                    "exact_up_to_row_perm": bool(max_err == 0),
                    "rows_recovered_exactly": n_exact,
                    "rows_matched_to_true_rows": n_matched,
                    "frame_check_exact": fok,
                    "frame_check_max_abs_error": ferr})
        Pchan[g] = P
        recovered[item["layer"]] = {"W": W_can, "b": b_can}
        live_map[g] = np.array([c for c in range(C_out) if W_can[c].any()],
                               dtype=np.int64)
        dead_ch = [c for c in range(C_out) if not W_can[c].any()]
        rec["output_channels_dead"] = len(dead_ch)
        if dead_ch:
            eta = float(item.get("eta", 1.0))
            act = [int(np.clip(np.rint(max(int(b_can[c]), 0) / eta), 0, A))
                   for c in dead_ch]
            rec["dead_output_channels"] = dead_ch
            rec["dead_output_channel_constant_activation"] = act
            rec["dead_output_channels_feed_zero"] = bool(all(a == 0 for a in act))
        if not frame_probe_permitted(probe_range_bits, ainfo):
            # An uncertified assembly leaves zero or partial rows, so a frame
            # probe predicted from it says nothing about the true reply and,
            # under a signed reply width, may overflow.  No probe is sent: the
            # record fails verification and the layer is retried.
            rec["probe_verified"] = False
            rec["probe_skipped_uncertified_assembly"] = True
            rec["sessions_used"] = int(oracle.n_sessions - s0)
            return rec
        retained_bounds = [None]
        block_name = item["layer"][:-len(".conv1")]
        if (probe_range_bits and item["layer"].endswith(".conv1")
                and block_name + ".shortcut" in recovered):
            # The block input is retained by the shortcut of the next round.
            # Leave room for later conv2 line tracking and membership: try a
            # margin of 8A, 4A, 2A and finally A, and keep the tightest bound
            # whose probe still locates every needed coordinate.
            shortcut = recovered[block_name + ".shortcut"]
            shortcut_stride = int(next(
                source["stride"] for source in rounds[r + 1].inputs
                if source["kind"] != "new"))
            retained_bounds = retained_shortcut_bound_ladder(
                probe_range_bits, weight_bits, A, len(live_map[g]),
                shortcut["W"], shortcut["b"], shortcut_stride, item["layer"])
        retained_bound = None
        for bound_index, candidate_bound in enumerate(retained_bounds):
            last_bound = bound_index == len(retained_bounds) - 1
            try:
                probe_result = install_conv_probe(
                    r, spec, W_can, b_can, C_in, H, Win, st, k, C_out, Ho,
                    Wo, None, live_map[g], pls_avail, live_idx,
                    retained_bound=candidate_bound)
            except RuntimeError:
                # A tighter bound may admit no signed-16 probe at all; the
                # next, looser bound is tried, and the loosest one decides.
                if last_bound:
                    raise
                continue
            retained_bound = candidate_bound
            complete = bool(
                probe_result.get("probe_located_needed")
                == probe_result.get("probe_needed_coordinates"))
            if complete or bound_index == len(retained_bounds) - 1:
                break
        if retained_bound is not None:
            rec["retained_shortcut_probe_limit"] = int(retained_bound[3])
            retained_shortcut_limits[block_name] = int(retained_bound[3])
        rec.update(probe_result)
        if probe_range_bits:
            def build_variant(needed, _r=r, _spec=spec, _W=W_can,
                              _b=b_can, _live=live_map[g], _li=live_idx,
                              _bounds=tuple(retained_bounds[bound_index:])):
                channels = sorted(set(int(index) // (Ho * Wo)
                                      for index in needed))
                positions = sorted(set((int(index) % (Ho * Wo) // Wo,
                                        int(index) % Wo)
                                       for index in needed))
                # A per-query variant falls back to looser retained bounds
                # until it locates every coordinate the query writes.
                for _bound_position, _bound in enumerate(_bounds):
                    try:
                        variant = install_conv_probe(
                            _r, _spec, _W, _b, C_in, H, Win, st, k,
                            C_out, Ho, Wo, None, _live, pls_avail, _li,
                            target_channels=channels,
                            target_placements=positions, install=False,
                            retained_bound=_bound)
                    except RuntimeError:
                        if _bound_position == len(_bounds) - 1:
                            raise
                        continue
                    probe_object = variant["_probe_object"]
                    probe_object["canonical_map"] = variant["_cmap"]
                    located = np.asarray(
                        probe_object["locatable"], dtype=bool)
                    if bool(np.all(located[list(needed)])):
                        break
                return probe_object
            attack.register_probe_factory(r, build_variant)
        rec["sessions_used"] = int(oracle.n_sessions - s0)
        return rec

    def install_conv_probe(r, spec, W_can, b_can, C_in, H, Win, st, k,
                           C_out, Ho, Wo, extra, live_out=None,
                           avail_in=None, live_in=None, target_channels=None,
                           target_placements=None, install=True,
                           residual_context=None, retained_bound=None):
        """Install a frame probe, certifying irreducible affine-coordinate ties.

        ``retained_bound`` = (S, b, stride, limit) bounds the reply of a later
        round that retains this probe through a 1x1 shortcut: every accepted
        probe keeps ``|b + S * probe|`` at most ``limit``.  A violating draw
        scores -1 and is never selected.
        """
        g_out = rounds[r].group
        need = (group_need.get(g_out, placements(Ho, Wo))
                if target_placements is None else
                [tuple(int(value) for value in placement)
                 for placement in target_placements])
        chans = (list(range(C_out)) if live_out is None
                 else [int(c) for c in live_out])
        if target_channels is not None:
            allowed = {int(channel) for channel in target_channels}
            chans = [channel for channel in chans if channel in allowed]
        need_idx = np.array([c * (Ho * Wo) + y * Wo + x
                             for c in chans for (y, x) in need],
                            dtype=np.int64)
        emit("frame-location-start", layer=rounds[r].name,
             candidates=int(need_idx.size), redraws=0)
        ppls = pullback_pixels(need, H, Win, st, k, Ho, Wo, avail_in)
        if not ppls:
            ppls = placements(H, Win)
        li = (np.arange(C_in, dtype=np.int64) if live_in is None
              else np.asarray(live_in, dtype=np.int64))
        default_input_mask = np.zeros(C_in, dtype=bool)
        default_input_mask[li] = True
        input_masks = {}
        if spec["frame"] >= 0:
            sources = [source for source in attack.probes
                       if rounds[source].group == spec["frame"]]
            if sources:
                located = np.asarray(
                    attack.probes[max(sources)]["locatable"],
                    dtype=bool).reshape(C_in, H, Win)
                for py in range(H):
                    for px in range(Win):
                        mask = np.zeros(C_in, dtype=bool)
                        mask[li] = located[li, py, px]
                        input_masks[(int(py), int(px))] = mask
        bgf = np.repeat(b_can, Ho * Wo)
        if extra is not None:
            bgf = bgf + extra.reshape(-1)

        def range_for_support(support, per_window=False):
            dimension = (int(li.size) * k * k if per_window
                         else len(support) * int(li.size))
            return declared_lta_probe_range(
                A, T, probe_range_bits, max(1, dimension), weight_bits,
                int(np.abs(bgf).max()), coefficient_bound_available=True)

        probe_value_range = range_for_support(ppls)
        probe_value_max = int(probe_value_range["query_max"])

        active_probe_rng = [rng_a]

        def draw_vector(maximum, pixel):
            value = np.zeros(C_in, dtype=np.int64)
            value[li] = active_probe_rng[0].integers(
                0, int(maximum) + 1, size=li.size).astype(np.int64)
            mask = np.asarray(
                input_masks.get(tuple(pixel), default_input_mask), dtype=bool)
            value[~mask] = 0
            return value

        def score_values(support, vals, targets):
            cmap = sparse_map(C_in, H, Win, dict(zip(support, vals)))
            pred = conv_int(cmap, W_can, b_can, st, k).reshape(-1)
            if retained_bound is not None:
                shortcut_w, shortcut_b, shortcut_stride, limit = retained_bound
                retained = conv_int(cmap, shortcut_w, shortcut_b,
                                    shortcut_stride, 1)
                if int(np.abs(retained).max()) > int(limit):
                    return -1, pred, np.zeros(pred.size, dtype=bool), cmap
            if extra is not None:
                pred = pred + extra.reshape(-1)
            _unique, inverse, counts = np.unique(
                pred, return_inverse=True, return_counts=True)
            mask = counts[inverse] == 1
            return int(mask[targets].sum()), pred, mask, cmap

        best = None
        for _ in range(probe_tries):
            vals = [draw_vector(probe_value_max, pixel) for pixel in ppls]
            scored = score_values(ppls, vals, need_idx)
            candidate = (scored[0], [v.copy() for v in vals], *scored[1:])
            if best is None or candidate[0] > best[0]:
                best = candidate
            if best[0] == need_idx.size:
                break
        steps = 0
        while best[0] < need_idx.size and steps < 20 * len(ppls):
            steps += 1
            vals = [v.copy() for v in best[1]]
            pixel = int(rng_a.integers(0, len(ppls)))
            vals[pixel] = draw_vector(probe_value_max, ppls[pixel])
            scored = score_values(ppls, vals, need_idx)
            if scored[0] > best[0]:
                best = (scored[0], vals, *scored[1:])

        complete_required = bool(group_requires_complete_probe.get(
            rounds[r].group, False))
        variable_branches = []
        if residual_context is not None:
            variable_branches.append({
                "W": residual_context["shortcut_W"],
                "H": residual_context["shortcut_H"],
                "Win": residual_context["shortcut_Win"],
                "stride": residual_context["shortcut_stride"],
                "k": residual_context["shortcut_k"],
            })
        g2_considered = bool(
            not probe_range_bits and complete_required
            and best[0] < need_idx.size)
        exchangeable = {}
        target_idx = need_idx
        if g2_considered:
            exchangeable = exchangeable_conv_coordinates(
                W_can, b_can, H, Win, st, k, Ho, Wo, need_idx,
                variable_branches=variable_branches)
            target_idx = nonexchangeable_probe_targets(
                need_idx, exchangeable)
        g2_triggered = g2_probe_augmentation_required(
            probe_range_bits, complete_required, best[3], need_idx,
            exchangeable)
        g2_added_pixels = []
        g2_draws = 0
        g2_located_before = int(best[3][target_idx].sum())
        if g2_considered:
            scored = score_values(ppls, best[1], target_idx)
            best = (scored[0], best[1], *scored[1:])
        if g2_triggered:
            ppls, best, g2_added_pixels, g2_draws = (
                augment_probe_collision_pixels(
                    W_can, H, Win, st, k, Ho, Wo, ppls, best, target_idx,
                    lambda pixel: draw_vector(probe_value_max, pixel),
                    score_values, probe_tries, input_masks=input_masks,
                    default_input_mask=default_input_mask))

        g2_located_after = int(best[3][target_idx].sum())
        deterministic_primary_entries = []
        deterministic_primary_located_after = int(g2_located_after)
        if (g2_triggered and best[0] < target_idx.size
                and not probe_range_bits and complete_required):
            ppls, best, deterministic_primary_entries = (
                deterministic_effective_primary_completion(
                    W_can, H, Win, st, k, Ho, Wo, ppls, best, target_idx,
                    score_values, A, input_masks=input_masks,
                    default_input_mask=default_input_mask))
            deterministic_primary_located_after = int(
                best[3][target_idx].sum())

        retained_marker_entries = []
        retained_marker_verified = False
        retained_marker_inputs_in_range = False
        if (g2_triggered and best[0] < target_idx.size
                and not probe_range_bits and complete_required
                and residual_context is not None):
            carrier_round = int(residual_context["carrier_round"])
            carrier_spec = residual_context["carrier_spec"]
            if carrier_spec["frame"] < 0:
                preceding_locatable = np.ones(
                    carrier_spec["in_shape"], dtype=bool)
            else:
                preceding_sources = [
                    source for source in attack.probes
                    if rounds[source].group == carrier_spec["frame"]]
                if preceding_sources:
                    preceding_locatable = np.asarray(
                        attack.probes[max(preceding_sources)]["locatable"],
                        dtype=bool).reshape(carrier_spec["in_shape"])
                else:
                    preceding_locatable = np.zeros(
                        carrier_spec["in_shape"], dtype=bool)
            before_retained_best = best
            best, carrier_map, carrier_pred, retained_marker_entries = (
                deterministic_retained_marker_completion(
                    W_can, b_can, H, Win, st, k, Ho, Wo, best, target_idx,
                    residual_context["carrier_map"],
                    residual_context["carrier_W"],
                    residual_context["carrier_b"],
                    residual_context["carrier_stride"],
                    residual_context["carrier_k"],
                    residual_context["shortcut_W"],
                    residual_context["shortcut_H"],
                    residual_context["shortcut_Win"],
                    residual_context["shortcut_stride"],
                    residual_context["shortcut_k"],
                    preceding_locatable, A))
            if retained_marker_entries and best[0] == target_idx.size:
                retained_marker_inputs_in_range = bool(
                    np.all((carrier_map >= 0) & (carrier_map <= A))
                    and np.all((best[4] >= 0) & (best[4] <= A)))
                carrier_plans = [("canonmap", carrier_map)]
                current_plans = [("pixels", dict(zip(ppls, best[1])))]
                old_carrier_probe = attack.probes.get(carrier_round)
                old_carrier_canon = probe_canon.get(carrier_round)
                failures_before = attack.probe_multiset_failures
                old_classes = (() if old_carrier_probe is None else
                               old_carrier_probe.get(
                                   "exchangeable_classes", ()))
                attack.install_probe(
                    carrier_round, carrier_plans, carrier_pred,
                    exchangeable_classes=old_classes)
                probe_canon[carrier_round] = carrier_map
                try:
                    retained_reply = attack.run_session(
                        {r: current_plans}, r)
                    retained_marker_verified = bool(
                        retained_marker_inputs_in_range
                        and attack.probe_multiset_failures == failures_before
                        and np.array_equal(
                            np.sort(retained_reply), np.sort(best[2])))
                finally:
                    if not retained_marker_verified:
                        if old_carrier_probe is None:
                            attack.probes.pop(carrier_round, None)
                        else:
                            attack.probes[carrier_round] = old_carrier_probe
                        if old_carrier_canon is None:
                            probe_canon.pop(carrier_round, None)
                        else:
                            probe_canon[carrier_round] = old_carrier_canon
                if not retained_marker_verified:
                    retained_marker_entries = []
            if not retained_marker_verified:
                best = before_retained_best
                retained_marker_entries = []

        triggered = bool(probe_range_bits and best[0] < need_idx.size)
        if triggered:
            active_probe_rng[0] = np.random.default_rng(
                [seed, 99, r, len(chans), len(need)])
            exchangeable = exchangeable_conv_coordinates(
                W_can, b_can, H, Win, st, k, Ho, Wo, need_idx,
                variable_branches=variable_branches)
            target_idx = nonexchangeable_probe_targets(
                need_idx, exchangeable)
            ppls = receptive_field_support(need, H, Win, st, k)
            probe_value_range = range_for_support(ppls, per_window=True)
            public_query_max = int(probe_value_range["query_max"])
            tensor = np.asarray(W_can, dtype=np.int64).reshape(
                C_out, C_in, k * k)
            positive = np.zeros(C_out * Ho * Wo, dtype=np.int64)
            negative = np.zeros(C_out * Ho * Wo, dtype=np.int64)
            for pixel in ppls:
                for y, x, tap in reach(pixel, st, k, Ho, Wo):
                    rows = np.arange(C_out) * (Ho * Wo) + y * Wo + x
                    coefficients = tensor[:, li, tap]
                    positive[rows] += np.maximum(coefficients, 0).sum(axis=1)
                    negative[rows] += np.maximum(-coefficients, 0).sum(axis=1)
            exact_candidates = [65535]
            pos = positive > 0
            neg = negative > 0
            if np.any(pos):
                exact_candidates.append(int(np.min(
                    (32767 - bgf[pos]) // positive[pos])))
            if np.any(neg):
                exact_candidates.append(int(np.min(
                    (bgf[neg] + 32768) // negative[neg])))
            exact_query_max = max(0, min(exact_candidates))
            acceptance_trials = []
            best = None
            selected_query_max = public_query_max
            for candidate_max in sorted(set(
                    min(65535, max(1, exact_query_max * multiplier))
                    for multiplier in (1, 2, 4, 8, 16, 32))):
                accepted = []
                for _ in range(max(100, probe_tries)):
                    vals = [draw_vector(candidate_max, pixel)
                            for pixel in ppls]
                    scored = score_values(ppls, vals, target_idx)
                    if (int(np.abs(scored[1]).max()) <= 32767
                            and scored[0] >= 0):
                        accepted.append((scored[0],
                                         [value.copy() for value in vals],
                                         *scored[1:]))
                acceptance_trials.append({
                    "query_max": int(candidate_max),
                    "accepted": int(len(accepted)),
                    "draws": int(max(100, probe_tries)),
                })
                if len(accepted) * 2 < max(100, probe_tries):
                    continue
                selected_query_max = int(candidate_max)
                candidate_best = max(accepted, key=lambda item: item[0])
                if best is None or candidate_best[0] >= best[0]:
                    best = candidate_best
            if best is None:
                raise RuntimeError("no signed-16 frame-probe draw was accepted")
            probe_value_max = selected_query_max

            tensor = np.asarray(W_can, dtype=np.int64).reshape(
                C_out, C_in, k * k)

            def affecting_entries(flat):
                channel, spatial = divmod(int(flat), Ho * Wo)
                y, x = divmod(spatial, Wo)
                entries = []
                for pixel_index, pixel in enumerate(ppls):
                    for yy, xx, tap in reach(pixel, st, k, Ho, Wo):
                        if yy != y or xx != x:
                            continue
                        mask = input_masks.get(tuple(pixel))
                        for ci in li:
                            if (mask is not None and not mask[int(ci)]):
                                continue
                            if int(tensor[channel, int(ci), tap]):
                                entries.append((pixel_index, int(ci)))
                return entries

            targeted_steps = 0
            while (best[0] < target_idx.size and targeted_steps < 6000
                   and (deadline is None or time.time() <= deadline)):
                targeted_steps += 1
                if targeted_steps % 500 == 0:
                    emit("frame-location-redraw", layer=rounds[r].name,
                         candidates=int(target_idx.size - best[0]),
                         redraws=targeted_steps)
                tied = target_idx[~best[3][target_idx]]
                selected = int(tied[int(
                    active_probe_rng[0].integers(0, tied.size))])
                entries = affecting_entries(selected)
                if not entries:
                    break
                pixel_index, channel = entries[
                    int(active_probe_rng[0].integers(0, len(entries)))]
                vals = [v.copy() for v in best[1]]
                vals[pixel_index][channel] = int(
                    active_probe_rng[0].integers(0, probe_value_max + 1))
                scored = score_values(ppls, vals, target_idx)
                if (int(np.abs(scored[1]).max()) <= 32767
                        and scored[0] >= best[0]):
                    best = (scored[0], vals, *scored[1:])
            steps += targeted_steps

        score, vals, pred, mask, cmap = best
        exchangeable_complete = bool(
            score == target_idx.size
            and target_idx.size + len(exchangeable) == need_idx.size)
        plans = [("pixels", dict(zip(ppls, vals)))]
        _values, _inverse, _counts = np.unique(
            pred, return_inverse=True, return_counts=True)
        exchangeable_classes = []
        for members in exchangeable.values():
            cls = tuple(sorted(set(int(index) for index in members)))
            if len(cls) > 1 and cls not in exchangeable_classes:
                exchangeable_classes.append(cls)
        probe_object = {
            "plans": plans,
            "pred": np.asarray(pred, dtype=np.int64),
            "locatable": _counts[_inverse] == 1,
            "n_locatable": int(np.sum(_counts[_inverse] == 1)),
            "exchangeable_classes": tuple(exchangeable_classes),
        }
        if install:
            attack.install_probe(
                r, plans, pred, exchangeable_classes=exchangeable_classes)
            probe_canon[r] = cmap
            y = attack.run_session({r: plans}, r)
            probe_verified = bool(np.array_equal(np.sort(y), np.sort(pred)))
        else:
            y = None
            probe_verified = True
        nz = int(np.sum(pred != bgf))
        result = {"probe_pixels": len(ppls),
                  "probe_pixel_positions": [list(q) for q in ppls],
                  "probe_needed_placements": [list(q) for q in need],
                  "probe_hill_climb_steps": int(steps),
                  "probe_needed_coordinates": int(need_idx.size),
                  "probe_located_needed": int(mask[need_idx].sum()),
                  "probe_needed_all_located": bool(
                      mask[need_idx].sum() == need_idx.size),
                  "probe_complete_frame_required": bool(
                      complete_required and not probe_range_bits),
                  "probe_locatable_coordinates": int(mask.sum()),
                  "probe_locatable_fraction": round(
                      float(mask.sum()) / max(1, pred.size), 6),
                  "probe_informative_coordinates": nz,
                  "probe_verified": bool(probe_verified)}
        if probe_range_bits:
            result["probe_per_query_required_subsets"] = True
        if g2_triggered:
            result.update({
                "probe_g2_triggered": True,
                "probe_g2_trigger_reason": "required-coordinate-collision",
                "probe_g2_located_before": int(g2_located_before),
                "probe_g2_added_pixels": [
                    [int(y), int(x)] for y, x in g2_added_pixels],
                "probe_g2_added_pixel_count": int(len(g2_added_pixels)),
                "probe_g2_draws": int(g2_draws),
                "probe_g2_located_after": int(g2_located_after),
            })
        if deterministic_primary_entries:
            result.update({
                "probe_deterministic_primary_triggered": True,
                "probe_deterministic_primary_entries":
                    deterministic_primary_entries,
                "probe_deterministic_primary_draws": 0,
                "probe_deterministic_primary_located_after": int(
                    deterministic_primary_located_after),
            })
        if retained_marker_entries:
            result.update({
                "probe_retained_marker_triggered": True,
                "probe_retained_marker_entries": retained_marker_entries,
                "probe_retained_marker_draws": 0,
                "probe_retained_marker_verified": bool(
                    retained_marker_verified),
                "probe_retained_marker_inputs_in_range": bool(
                    retained_marker_inputs_in_range),
                "probe_retained_marker_located_after": int(
                    mask[target_idx].sum()),
            })
        if probe_value_max > A:
            result["probe_value_range"] = probe_value_range
        if g2_considered or triggered:
            result.update({
                "probe_exchangeable_required": [
                    [int(index // (Ho * Wo)),
                     int(index % (Ho * Wo) // Wo), int(index % Wo)]
                    for index in sorted(exchangeable)],
                "probe_exchangeable_required_count": int(len(exchangeable)),
                "probe_exchangeable_class_sizes": {
                    str(int(index)): int(len(members))
                    for index, members in sorted(exchangeable.items())},
                "probe_nonexchangeable_required_count": int(target_idx.size),
                "probe_exchangeability_variable_branches": int(
                    1 + len(variable_branches)),
                "probe_exchangeable_write_policy": "class-constant",
                "probe_location_or_exchangeability_complete": (
                    exchangeable_complete),
            })
        if triggered:
            result.update({
                "probe_support_strategy": "required-receptive-field-union",
                "probe_exact_worst_case_query_max": int(exact_query_max),
                "probe_selected_query_max": int(probe_value_max),
                "probe_acceptance_trials": acceptance_trials,
                "probe_predicted_max_abs_reply": int(np.abs(pred).max()),
            })
        emit("frame-location-finish", layer=rounds[r].name,
             candidates=int(target_idx.size - score), redraws=int(steps),
             located=int(mask[need_idx].sum()),
             exchangeable=int(len(exchangeable)),
             certified=bool(exchangeable_complete))
        if not install:
            result["_probe_object"] = probe_object
            result["_cmap"] = cmap
        return result

    def do_shortcut(item):
        rb, ra, g2 = item["round"], item["vary_round"], item["group"]
        sspec = rounds[rb].inputs[1]
        C_in, H, Win = sspec["in_shape"]
        st = sspec["stride"]
        C_out, Ho, Wo = rounds[rb].out_shape
        gfr = rounds[ra].inputs[0]["frame"]
        Sc = canonical_column_matrix(sspec["W"], Pchan.get(gfr), 1)
        b_t = np.asarray(rounds[rb].b, dtype=np.int64)
        s0 = oracle.n_sessions
        rec = {"layer": item["layer"], "round": rb, "group": g2,
               "kind": "shortcut", "C_out": C_out, "C_in": C_in,
               "stride": st, "coordinates_nominal": int(C_out * Ho * Wo)}
        live = live_map.get(gfr)
        live_idx = (np.arange(C_in, dtype=np.int64) if live is None
                    else np.asarray(live, dtype=np.int64))
        C_live = int(live_idx.size)
        dead_cols = np.setdiff1d(np.arange(C_in), live_idx)
        Sc_cmp = np.array(Sc, copy=True)
        Sc_cmp[:, dead_cols] = 0
        Sc_live = np.ascontiguousarray(Sc[:, live_idx])
        rec["input_channels_live"] = C_live
        rec["input_channels_dead"] = int(C_in - C_live)
        rec["d_lta"] = C_live
        dead_input_channels = np.setdiff1d(
            np.arange(C_in, dtype=np.int64), live_idx)
        block_name = item["layer"][:-len(".shortcut")]
        block_index = block_index_by_name[block_name]
        merge_omission_edges(omission_ledger, build_omission_metadata(
            gfr, dead_input_channels, item["layer"], "block", "S",
            block_index, C_out, 1, st, (C_in, H, Win),
            (C_out, Ho, Wo), net.blocks[block_index]["shortcut"]))

        def _emb(xq, _p, _C=C_in, _li=live_idx):
            full = np.zeros(_C, dtype=np.int64)
            full[_li] = np.asarray(xq, dtype=np.int64)
            return ("pixels", {_p: full})
        bv, bc, bok = bias_multiset(rb)
        rec["bias_multiset_recovered"] = bok
        rec["distinct_bias_values"] = int(bv.size)
        rec["bias_collisions"] = int(C_out - bv.size)
        p0 = (0, 0)
        if gfr >= 0:
            sources = [source for source in attack.probes
                       if rounds[source].group == gfr]
            if sources:
                located = probe_writable_mask(
                    attack.probes[max(sources)], (C_in, H, Win))
                candidates = group_need.get(gfr, placements(H, Win))
                p0 = next((tuple(position) for position in candidates
                           if bool(located[live_idx,
                                           position[0], position[1]].all())),
                          p0)
        rec["shortcut_query_placement"] = list(p0)
        nr = len(reach(p0, st, 1, Ho, Wo))
        rec["informative_entries_per_query"] = int(nr * C_out)
        ch = IsolatedChannel(Sc_live, b_t, A, attack, ra, 0, rb,
                             {ra: [("zero",)], rb: [("zero",)]},
                             lambda xq: _emb(xq, p0),
                             bv, bc * (Ho * Wo - nr), nr * C_out)
        out = run_lta(Sc_live, b_t, A, T, rng_a, None, channel=ch,
                      deadline=deadline, diagnostics=diagnostics)
        if probe_range_bits:
            out["probe_range"] = declared_lta_probe_range(
                A, T, probe_range_bits, C_live, weight_bits,
                int(np.abs(bv).max()), coefficient_bound_available=False)
        widened_channel = None
        if (probe_range_bits and not lta_run_is_certified(out)
                and out.get("status") == "unresolved_rows"
                and int(out.get("columns_failed", 1)) == 0
                and out.get("_W_rec") is not None):
            # Every column is certified, so its largest coefficient bounds
            # the shortcut.  A wider line-tracking range then fits the signed
            # reply width and separates rows whose intercepts differ by
            # multiples of the shortcut scale.  Overflow would still be caught
            # by the arithmetic trace.
            column_bound = int(np.abs(np.asarray(
                out["_W_rec"], dtype=np.int64)).max())
            limit = ((1 << (int(probe_range_bits) - 1)) - 1
                     - int(np.abs(bv).max()))
            widened = (limit // max(1, C_live * column_bound)
                       if column_bound else 0)
            rec["shortcut_widened_range"] = {
                "column_bound": int(column_bound),
                "query_max": int(widened),
                "first_status": str(out.get("status")),
                "first_unresolved_rows": int(out.get("unresolved_rows", 0)),
            }
            if widened > A:
                # The same vector is the block input of the conv1 round ra,
                # whose weights are still unknown: bound that reply by the
                # public weight range at the written pixel as well.
                conv1_bias, _counts, _ok = bias_multiset(ra)
                conv1_cap = (((1 << (int(probe_range_bits) - 1)) - 1
                              - int(np.abs(conv1_bias).max()))
                             // max(1, ((1 << (int(weight_bits) - 1)) - 1)
                                    * C_live))
                rec["shortcut_widened_range"]["conv1_round_cap"] = int(
                    conv1_cap)
                widened = min(int(widened), int(conv1_cap))
                rec["shortcut_widened_range"]["query_max"] = int(widened)
            if widened > A:
                wide_channel = IsolatedChannel(
                    Sc_live, b_t, A, attack, ra, 0, rb,
                    {ra: [("zero",)], rb: [("zero",)]},
                    lambda xq: _emb(xq, p0),
                    bv, bc * (Ho * Wo - nr), nr * C_out)
                wide_channel.A = int(widened)
                wide_out = run_lta(Sc_live, b_t, int(widened), T, rng_a, None,
                                   channel=wide_channel, deadline=deadline,
                                   diagnostics=diagnostics)
                wide_out["probe_range"] = {
                    "query_max": int(widened),
                    "column_bound": int(column_bound),
                    "background_absmax": int(np.abs(bv).max()),
                    "classification": "certified-column-bound",
                }
                rec["shortcut_widened_range"]["certified"] = bool(
                    lta_run_is_certified(wide_out))
                if lta_run_is_certified(wide_out):
                    out = wide_out
                    widened_channel = wide_channel
        shortcut_fallback = bool(
            probe_range_bits and C_live > 32
            and not lta_run_is_certified(out))
        if shortcut_fallback:
            initial_out = out
            source_candidates = [
                source for source in attack.probes
                if rounds[source].group == gfr]
            if (not source_candidates
                    or max(source_candidates) not in attack.probe_factories):
                raise RuntimeError(
                    "%s has no per-query probe factory for sequential LTA" %
                    item["layer"])
            source_round = max(source_candidates)
            original_source_probe = attack.probes.get(source_round)
            original_source_canon = probe_canon.get(source_round)
            subsets = list(reversed(
                sequential_lta_channel_subsets(C_live)))
            prefix_weights = None
            prefix_biases = None
            done = np.zeros(0, dtype=np.int64)
            prefix_values = np.zeros(C_live, dtype=np.int64)
            subset_records = []
            identifier_work_bound = 0
            for subset_index, subset in enumerate(subsets):
                prefix_values.fill(0)
                identifier = None
                identifier_info = None
                identifier_trials = []
                if prefix_weights is not None:
                    prefix_groups = {}
                    for row, (weights, bias) in enumerate(zip(
                            prefix_weights, prefix_biases)):
                        prefix_groups.setdefault(
                            _affine_type(bias, weights), []).append(row)
                    representative_rows = [
                        rows[0] for rows in prefix_groups.values()]
                    representative_weights = [
                        prefix_weights[row] for row in representative_rows]
                    representative_biases = [
                        int(prefix_biases[row])
                        for row in representative_rows]
                    for identifier_retry in range(8):
                        candidate, _attempts, trial_info = (
                            find_injective_affine_code_with_info(
                                representative_weights,
                                representative_biases, A,
                                seed=(20261280 + subset_index
                                      + 1009 * identifier_retry),
                                multipliers=(1,), reply_limit=32767))
                        identifier_trials.append(trial_info)
                        if candidate is not None:
                            identifier = candidate
                            identifier_info = trial_info
                            break
                    identifier_work_bound += int(sum(
                        trial["work_bound"] for trial in identifier_trials))
                    if identifier is None:
                        raise RuntimeError(
                            "%s has no admissible prefix identifier after 8 "
                            "bounded attempts before channel subset %d" %
                            (item["layer"], subset_index))
                    prefix_values[done] = np.asarray(
                        identifier, dtype=np.int64)
                written_positions = np.concatenate([done, subset])
                fixed_needed = tuple(sorted(
                    int(live_idx[int(position)]) * (H * Win)
                    + int(p0[0]) * Win + int(p0[1])
                    for position in written_positions))
                fixed_probe = attack.probe_factories[source_round](fixed_needed)
                fixed_cmap = fixed_probe.get("canonical_map")
                if fixed_cmap is None or not bool(np.all(
                        np.asarray(fixed_probe["locatable"], dtype=bool)[
                            list(fixed_needed)])):
                    raise RuntimeError(
                        "%s subset %d has no fixed frame probe" %
                        (item["layer"], subset_index))
                attack.probes[source_round] = fixed_probe
                probe_canon[source_round] = np.asarray(
                    fixed_cmap, dtype=np.int64)
                diagnostic_bias = (
                    np.asarray(b_t, dtype=np.int64)
                    + np.asarray(Sc_live, dtype=np.int64) @ prefix_values)

                def embed_shortcut_subset(
                        xq, _subset=subset, _prefix=prefix_values.copy()):
                    full = _prefix.copy()
                    full[_subset] = np.asarray(xq, dtype=np.int64)
                    return _emb(full, p0)

                subset_channel = IsolatedChannel(
                    Sc_live[:, subset], diagnostic_bias, A,
                    attack, ra, 0, rb,
                    {ra: [("zero",)], rb: [("zero",)]},
                    embed_shortcut_subset,
                    bv, bc * (Ho * Wo - nr), nr * C_out)
                subset_out = run_lta(
                    Sc_live[:, subset], diagnostic_bias, A, T,
                    rng_a, None, channel=subset_channel,
                    deadline=deadline, diagnostics=diagnostics)
                if (not lta_run_is_certified(subset_out)
                        and subset_out.get("status") == "unresolved_rows"
                        and int(subset_out.get("columns_failed", 1)) == 0
                        and subset_out.get("_W_rec") is not None):
                    # As for the full shortcut run: every subset column is
                    # certified, so its largest coefficient bounds the subset,
                    # and the known prefix labels bound the intercepts.
                    column_bound = int(np.abs(np.asarray(
                        subset_out["_W_rec"], dtype=np.int64)).max())
                    if prefix_weights is None:
                        intercept_bound = int(np.abs(bv).max())
                    else:
                        intercept_bound = int(np.abs(
                            np.asarray(prefix_biases, dtype=np.int64)
                            + np.asarray(prefix_weights, dtype=np.int64)
                            @ np.asarray(identifier, dtype=np.int64)).max())
                    widened = ((32767 - intercept_bound)
                               // max(1, int(subset.size) * column_bound)
                               if column_bound else 0)
                    subset_widening = {
                        "subset_index": int(subset_index),
                        "column_bound": int(column_bound),
                        "intercept_bound": int(intercept_bound),
                        "query_max": int(widened),
                        "first_unresolved_rows": int(
                            subset_out.get("unresolved_rows", 0)),
                    }
                    if widened > A:
                        wide_channel = IsolatedChannel(
                            Sc_live[:, subset], diagnostic_bias, A,
                            attack, ra, 0, rb,
                            {ra: [("zero",)], rb: [("zero",)]},
                            embed_shortcut_subset,
                            bv, bc * (Ho * Wo - nr), nr * C_out)
                        wide_channel.A = int(widened)
                        wide_out = run_lta(
                            Sc_live[:, subset], diagnostic_bias,
                            int(widened), T, rng_a, None,
                            channel=wide_channel, deadline=deadline,
                            diagnostics=diagnostics)
                        subset_widening["certified"] = bool(
                            lta_run_is_certified(wide_out))
                        if lta_run_is_certified(wide_out):
                            subset_out = wide_out
                            subset_channel = wide_channel
                    rec.setdefault("shortcut_subset_widening", []).append(
                        subset_widening)
                require_lta_run_certified(
                    subset_out, "%s channel subset %d" %
                    (item["layer"], subset_index))
                if subset_channel.isolation_failures:
                    raise RuntimeError(
                        "%s channel subset %d has %d isolation failure(s)" %
                        (item["layer"], subset_index,
                         subset_channel.isolation_failures))
                subset_weights = np.asarray(
                    subset_out["_W_rec"], dtype=np.int64)
                subset_biases = np.asarray(
                    subset_out["_b_rec"], dtype=np.int64)
                if prefix_weights is None:
                    prefix_weights = subset_weights.copy()
                    prefix_biases = subset_biases.copy()
                else:
                    prefix_weights, prefix_biases = (
                        merge_certified_affine_subset(
                            prefix_weights, prefix_biases,
                            subset_weights, subset_biases, identifier))
                done = np.concatenate([done, subset])
                subset_record = _strip(subset_out)
                subset_record.update({
                    "subset_index": int(subset_index),
                    "channels": [int(value) for value in subset],
                    "unknown_written_coordinates": int(subset.size),
                    "known_written_coordinates": int(done.size - subset.size),
                    "fixed_frame_probe_coordinates": int(len(fixed_needed)),
                    "query_bound": int(
                        26 + 6 * int(T) * int(subset.size)),
                    "isolation_failures": int(
                        subset_channel.isolation_failures),
                })
                if identifier_info is not None:
                    subset_record["prefix_identifier"] = {
                        "dimension": int(done.size - subset.size),
                        "accepted_query_max": int(
                            identifier_info["accepted_query_max"]),
                        "bounded_attempts": int(len(identifier_trials)),
                        "examined_pairs": int(sum(
                            trial["examined_pairs"]
                            for trial in identifier_trials)),
                        "work_bound": int(sum(
                            trial["work_bound"]
                            for trial in identifier_trials)),
                    }
                subset_records.append(subset_record)
            if original_source_probe is None:
                attack.probes.pop(source_round, None)
            else:
                attack.probes[source_round] = original_source_probe
            if original_source_canon is None:
                probe_canon.pop(source_round, None)
            else:
                probe_canon[source_round] = original_source_canon
            reorder = np.argsort(done)
            Wr = np.asarray(prefix_weights, dtype=np.int64)[:, reorder]
            br = np.asarray(prefix_biases, dtype=np.int64)
            if Wr.shape != (Sc_live.shape[0], C_live):
                raise AssertionError(
                    "sequential shortcut LTA did not recover every column")
            out = {
                "m": int(Sc_live.shape[0]), "d": int(C_live),
                "T": int(T), "A": int(A), "status": "ok", "error": "",
                "columns_failed": 0, "columns_backtracked": 0,
                "unresolved_rows": 0, "channel_rounding_failures": int(sum(
                    record.get("channel_rounding_failures", 0)
                    for record in subset_records)),
                "inadmissible_query_entries": int(sum(
                    record.get("inadmissible_query_entries", 0)
                    for record in subset_records)),
                "n_queries": int(sum(record.get("n_queries", 0)
                                     for record in subset_records)),
                "n_passes": int(sum(record.get("n_passes", 0)
                                    for record in subset_records)),
                "sequential_channel_subsets": True,
                "channel_subset_size_bound": 16,
                "channel_subset_count": int(len(subsets)),
                "channel_subset_closed_form_query_bound": int(
                    sequential_lta_query_bound(subsets, T)),
                "prefix_identifier_work_bound": int(identifier_work_bound),
                "subset_runs": subset_records,
                "initial_full_run": _strip(initial_out),
                "probe_range": declared_lta_probe_range(
                    A, T, probe_range_bits, C_live, weight_bits,
                    int(np.abs(bv).max()),
                    coefficient_bound_available=False),
                "_W_rec": Wr, "_b_rec": br,
                "_x0": np.zeros(C_live, dtype=np.int64),
            }
        require_lta_run_certified(out, item["layer"])
        if not shortcut_fallback:
            Wr = out.pop("_W_rec")
            br = out.pop("_b_rec")
        out.pop("_x0")
        if shortcut_fallback:
            out.pop("_W_rec", None)
            out.pop("_b_rec", None)
        rec["lta"] = _strip(out)
        if shortcut_fallback:
            rec["discarded_initial_isolation_failures"] = int(
                ch.isolation_failures)
            rec["isolation_failures"] = int(sum(
                record.get("isolation_failures", 0)
                for record in out.get("subset_runs", [])))
        elif widened_channel is not None:
            rec["discarded_initial_isolation_failures"] = int(
                ch.isolation_failures)
            rec["isolation_failures"] = int(
                widened_channel.isolation_failures)
        else:
            rec["isolation_failures"] = int(ch.isolation_failures)
        Wfull = np.zeros((C_out, C_in), dtype=np.int64)
        Wfull[:, live_idx] = Wr
        S_can, b_block = canonicalise(Wfull, br)
        max_err, n_exact = row_exactness(S_can, b_block, Sc_cmp, b_t)
        P, n_matched = row_permutation(S_can, b_block, Sc_cmp, b_t)
        fok, ferr = frame_check(S_can, b_block, Sc_cmp, b_t, P)
        rec.update({"max_abs_error_up_to_row_perm": max_err,
                    "exact_up_to_row_perm": bool(max_err == 0),
                    "rows_recovered_exactly": n_exact,
                    "rows_matched_to_true_rows": n_matched,
                    "frame_check_exact": fok,
                    "frame_check_max_abs_error": ferr,
                    "sessions_used": int(oracle.n_sessions - s0)})
        Pchan[g2] = P
        recovered[item["layer"]] = {"W": S_can, "b": b_block}
        return rec

    def do_conv2(item):
        rb, ra, g2 = item["round"], item["retained_round"], item["group"]
        zspec = rounds[rb].inputs[0]
        sspec = rounds[rb].inputs[1]
        C_z, Ho, Wo = zspec["in_shape"]
        g1 = zspec["frame"]
        st = sspec["stride"]
        C_out = rounds[rb].out_shape[0]
        nm = item["layer"][: -len(".conv2")]
        gfr = rounds[ra].inputs[0]["frame"]
        s0 = oracle.n_sessions
        rec = {"layer": item["layer"], "round": rb, "group": g2,
               "kind": "conv2", "C_out": C_out, "C_in": C_z, "H_out": Ho,
               "coordinates_nominal": int(C_out * Ho * Wo)}
        Sc2 = canonical_column_matrix(zspec["W"], Pchan.get(g1), 9)
        b_t = np.asarray(rounds[rb].b, dtype=np.int64)
        P2 = np.asarray(Pchan[g2], dtype=np.int64)
        live = live_map.get(g1)
        live_idx = (np.arange(C_z, dtype=np.int64) if live is None
                    else np.asarray(live, dtype=np.int64))
        C_live = int(live_idx.size)
        cols = (live_idx[:, None] * 9 + np.arange(9)).ravel()
        dead_cols = np.setdiff1d(np.arange(C_z * 9), cols)
        Sc2[:, dead_cols] = 0
        Sc2_can = Sc2[P2]
        Sc2_live = np.ascontiguousarray(Sc2_can[:, cols])
        rec["input_channels_live"] = C_live
        rec["input_channels_dead"] = int(C_z - C_live)
        rec["d_lta"] = C_live
        dead_input_channels = np.setdiff1d(
            np.arange(C_z, dtype=np.int64), live_idx)
        block_index = block_index_by_name[nm]
        merge_omission_edges(omission_ledger, build_omission_metadata(
            g1, dead_input_channels, item["layer"], "block", "W2",
            block_index, C_out, 3, 1, (C_z, Ho, Wo),
            (C_out, Ho, Wo), net.blocks[block_index]["shortcut"]))

        def _emb(xq, _p, _C=C_z, _li=live_idx):
            full = np.zeros(_C, dtype=np.int64)
            full[_li] = np.asarray(xq, dtype=np.int64)
            return ("pixels", {_p: full})
        Sc_sc = canonical_column_matrix(sspec["W"], Pchan.get(gfr), 1)
        xprobe = probe_canon[ra]
        original_ra_probe = attack.probes.get(ra)
        original_ra_canon = np.asarray(xprobe, dtype=np.int64).copy()
        S_can = recovered[nm + ".shortcut"]["W"]
        b_block_can = recovered[nm + ".shortcut"]["b"]
        zc = np.zeros(C_out, dtype=np.int64)
        Scon = conv_int(xprobe, S_can, zc, st, 1)
        bgmap = b_block_can[:, None, None] + Scon
        Scon_t = conv_int(xprobe, Sc_sc[P2], zc, st, 1)
        bgmap_t = b_t[P2][:, None, None] + Scon_t
        rec["background_matches_truth"] = bool(np.array_equal(bgmap, bgmap_t))
        carrier_spec = next(
            source for source in rounds[ra].inputs if source["kind"] == "new")
        residual_context = {
            "carrier_round": int(ra),
            "carrier_spec": carrier_spec,
            "carrier_map": np.asarray(xprobe, dtype=np.int64),
            "carrier_W": recovered[nm + ".conv1"]["W"],
            "carrier_b": recovered[nm + ".conv1"]["b"],
            "carrier_stride": int(carrier_spec["stride"]),
            "carrier_k": int(carrier_spec["k"]),
            "shortcut_W": S_can,
            "shortcut_H": int(sspec["in_shape"][1]),
            "shortcut_Win": int(sspec["in_shape"][2]),
            "shortcut_stride": int(sspec["stride"]),
            "shortcut_k": int(sspec["k"]),
        }
        pls_avail = group_need.get(g1, placements(Ho, Wo))
        rec["addressable_placements"] = [list(q) for q in pls_avail]
        cov2, miss2 = coverage_placements(Ho, Wo, 1, 3, pls_avail)
        p = cov2[0] if cov2 else (1, 1)
        rch = reach(p, 1, 3, Ho, Wo)
        taps = sorted(t for _, _, t in rch)
        posof = {t: (y, x) for y, x, t in rch}
        infpos = set((y, x) for y, x, _ in rch)
        rec["informative_entries_per_query"] = int(len(rch) * C_out)
        def selected_retained_background(canonical_primary_input):
            needed = tuple(sorted(int(index) for index in np.flatnonzero(
                np.asarray(canonical_primary_input, dtype=np.int64))))
            selected = attack.probes.get(ra)
            if selected is None:
                raise RuntimeError("preceding frame probe is unavailable")
            if (needed and ra in attack.probe_factories
                    and not bool(np.all(np.asarray(
                        selected["locatable"], dtype=bool)[list(needed)]))):
                key = (int(ra), needed)
                selected = attack.probe_variants.get(key)
                if selected is None:
                    selected = attack.probe_factories[ra](needed)
                    attack.probe_variants[key] = selected
            carrier = selected.get("canonical_map")
            if carrier is None and selected is attack.probes.get(ra):
                carrier = probe_canon.get(ra)
            if carrier is None:
                raise RuntimeError(
                    "%s retained context has no certified canonical map" %
                    item["layer"])
            retained = conv_int(
                np.asarray(carrier, dtype=np.int64), S_can, zc, st, 1)
            return b_block_can[:, None, None] + retained

        def bg_for_map(context, positions):
            mask = np.ones((C_out, Ho, Wo), dtype=bool)
            for (y, x) in positions:
                mask[:, y, x] = False
            return multiset_counts(np.asarray(context, dtype=np.int64)[mask])

        def bg_for(positions):
            return bg_for_map(bgmap, positions)

        bv, bc = bg_for(infpos)
        Wst = np.concatenate([Sc2_live.reshape(C_out, C_live, 9)[:, :, t]
                              for t in taps], axis=0)
        bst = np.concatenate([bgmap_t[:, posof[t][0], posof[t][1]]
                              for t in taps])
        ch = IsolatedChannel(Wst, bst, A, attack, rb, 0, rb,
                             {rb: [("zero",)]},
                             lambda xq, _p=p: _emb(xq, _p),
                             bv, bc, len(rch) * C_out)
        if probe_range_bits:
            zero_target = ch.query(np.zeros(C_live, dtype=np.int64))
            background_absmax = int(np.abs(zero_target).max())
        else:
            background_absmax = 0
        probe_range = declared_lta_probe_range(
            A, T, probe_range_bits, C_live, weight_bits,
            background_absmax, coefficient_bound_available=True)
        query_max = probe_range["query_max"]
        ch.A = query_max
        sequential_fallback = bool(probe_range_bits and C_live > 32)
        full_out = None
        if sequential_fallback:
            full_out = run_lta(
                Wst, bst, query_max, T, rng_a, None, channel=ch,
                deadline=deadline, diagnostics=diagnostics)
            full_out["probe_range"] = probe_range
            full_out["probe_range_zero_query"] = True
            if lta_run_is_certified(full_out):
                out = full_out
                Wr = out.pop("_W_rec")
                br = out.pop("_b_rec")
                sequential_fallback = False
        if sequential_fallback:
            if ra not in attack.probe_factories:
                raise RuntimeError(
                    "%s has no per-query probe factory for sequential LTA" %
                    item["layer"])
            fixed_needed = tuple(sorted(
                int(channel) * (Ho * Wo) + int(p[0]) * Wo + int(p[1])
                for channel in live_idx))
            fixed_probe = attack.probe_factories[ra](fixed_needed)
            fixed_cmap = fixed_probe.get("canonical_map")
            if fixed_cmap is None:
                raise RuntimeError(
                    "%s fixed LTA probe has no certified canonical map" %
                    item["layer"])
            if not bool(np.all(
                    np.asarray(fixed_probe["locatable"], dtype=bool)[
                        list(fixed_needed)])):
                raise RuntimeError(
                    "%s fixed LTA probe does not locate every written channel" %
                    item["layer"])
            attack.probes[ra] = fixed_probe
            probe_canon[ra] = np.asarray(fixed_cmap, dtype=np.int64)
            xprobe = probe_canon[ra]
            Scon = conv_int(xprobe, S_can, zc, st, 1)
            bgmap = b_block_can[:, None, None] + Scon
            Scon_t = conv_int(xprobe, Sc_sc[P2], zc, st, 1)
            bgmap_t = b_t[P2][:, None, None] + Scon_t
            rec["background_matches_truth"] = bool(
                np.array_equal(bgmap, bgmap_t))
            rec["lta_fixed_retained_context"] = True
            rec["lta_fixed_retained_coordinates"] = int(len(fixed_needed))
            bv, bc = bg_for(infpos)
            bst = np.concatenate([
                bgmap_t[:, posof[t][0], posof[t][1]] for t in taps])
            background_absmax = int(max(
                np.abs(bgmap[:, posof[t][0], posof[t][1]]).max()
                for t in taps))
            probe_range = declared_lta_probe_range(
                A, T, probe_range_bits, C_live, weight_bits,
                background_absmax, coefficient_bound_available=True)
            query_max = int(probe_range["query_max"])
            # Recover at most 16 unknown channel coefficients at a time.  After
            # the first subset, a code over already certified coefficients gives
            # every distinct prefix row an exact public identifier.  Its known
            # contribution is included exactly in the next range calculation;
            # only the current subset is bounded by the public coefficient cap.
            subsets = sequential_lta_channel_subsets(C_live)
            recovered_prefix = None
            recovered_bias = None
            done = np.zeros(0, dtype=np.int64)
            subset_records = []
            subset_query_bound = 0
            identifier_work_bound = 0
            prefix_values = np.zeros(C_live, dtype=np.int64)
            minimum_line_range = int(query_max)
            signed_limit = (1 << (int(probe_range_bits) - 1)) - 1
            coefficient_bound = (1 << (int(weight_bits) - 1)) - 1
            for subset_index, subset in enumerate(subsets):
                prefix_values.fill(0)
                identifier = None
                identifier_info = None
                if recovered_prefix is not None:
                    reserve_range = int(minimum_line_range)
                    reply_limit = (
                        signed_limit - int(subset.size)
                        * coefficient_bound * reserve_range)
                    prefix_groups = {}
                    for row, (weights, bias) in enumerate(zip(
                            recovered_prefix, recovered_bias)):
                        prefix_groups.setdefault(
                            _affine_type(bias, weights), []).append(row)
                    representative_rows = [
                        rows[0] for rows in prefix_groups.values()]
                    representative_weights = [
                        recovered_prefix[row] for row in representative_rows]
                    representative_biases = [
                        int(recovered_bias[row])
                        for row in representative_rows]
                    identifier_trials = []
                    identifier = None
                    for identifier_retry in range(8):
                        candidate, _attempts, trial_info = (
                            find_injective_affine_code_with_info(
                                representative_weights,
                                representative_biases, reserve_range,
                                seed=(20261216 + subset_index
                                      + 1009 * identifier_retry),
                                reply_limit=reply_limit))
                        identifier_trials.append(trial_info)
                        if candidate is not None:
                            identifier = candidate
                            identifier_info = trial_info
                            break
                    identifier_work_bound += int(sum(
                        trial["work_bound"] for trial in identifier_trials))
                    if identifier is None:
                        raise RuntimeError(
                            "%s has no certified prefix identifier after 8 "
                            "bounded attempts before channel subset %d" %
                            (item["layer"], subset_index))
                    if int(np.max(identifier)) > int(oracle.message_max):
                        raise RuntimeError(
                            "%s prefix identifier exceeds the public message "
                            "range" % item["layer"])
                    prefix_values[done] = np.asarray(
                        identifier, dtype=np.int64)
                    known_background = (
                        recovered_bias + recovered_prefix @ identifier)
                    if int(np.abs(known_background).max()) > reply_limit:
                        raise AssertionError(
                            "prefix identifier consumed the reserved line range")
                    subset_background_absmax = int(
                        np.abs(known_background).max())
                else:
                    known_background = None
                    subset_background_absmax = int(background_absmax)
                subset_range = declared_lta_probe_range(
                    A, T, probe_range_bits, int(subset.size), weight_bits,
                    subset_background_absmax,
                    coefficient_bound_available=True)
                subset_query_max = int(subset_range["query_max"])
                if subset_query_max < int(minimum_line_range):
                    raise RuntimeError(
                        "%s channel subset %d lost the reserved line range" %
                        (item["layer"], subset_index))

                def embed_subset(xq, _subset=subset,
                                 _prefix=prefix_values.copy()):
                    full = _prefix.copy()
                    full[_subset] = np.asarray(xq, dtype=np.int64)
                    return _emb(full, p)

                diagnostic_bias = (
                    np.asarray(bst, dtype=np.int64)
                    + np.asarray(Wst, dtype=np.int64) @ prefix_values)
                subset_channel = IsolatedChannel(
                    Wst[:, subset], diagnostic_bias, subset_query_max,
                    attack, rb, 0, rb, {rb: [("zero",)]}, embed_subset,
                    bv, bc, len(rch) * C_out)
                subset_out = run_lta(
                    Wst[:, subset], diagnostic_bias, subset_query_max,
                    T, rng_a, None, channel=subset_channel,
                    deadline=deadline, diagnostics=diagnostics)
                require_lta_run_certified(
                    subset_out, "%s channel subset %d" %
                    (item["layer"], subset_index))
                if subset_channel.isolation_failures:
                    raise RuntimeError(
                        "%s channel subset %d has %d isolation failure(s)" %
                        (item["layer"], subset_index,
                         subset_channel.isolation_failures))
                subset_weights = np.asarray(
                    subset_out["_W_rec"], dtype=np.int64)
                subset_biases = np.asarray(
                    subset_out["_b_rec"], dtype=np.int64)
                if recovered_prefix is None:
                    recovered_prefix = subset_weights.copy()
                    recovered_bias = subset_biases.copy()
                else:
                    recovered_prefix, recovered_bias = (
                        merge_certified_affine_subset(
                            recovered_prefix, recovered_bias,
                            subset_weights, subset_biases, identifier))
                done = np.concatenate([done, subset])
                subset_query_bound += int(
                    26 + 6 * int(T) * int(subset.size))
                subset_record = _strip(subset_out)
                subset_record.update({
                    "subset_index": int(subset_index),
                    "channels": [int(value) for value in subset],
                    "unknown_written_coordinates": int(subset.size),
                    "known_written_coordinates": int(done.size - subset.size),
                    "total_written_coordinates_max": int(done.size),
                    "background_absmax": int(subset_background_absmax),
                    "query_max": int(subset_query_max),
                    "public_bound": int(
                        subset_background_absmax
                        + int(subset.size) * coefficient_bound
                        * subset_query_max),
                    "query_bound": int(
                        26 + 6 * int(T) * int(subset.size)),
                    "isolation_failures": int(
                        subset_channel.isolation_failures),
                    "isolation_leftover": int(
                        subset_channel.isolation_leftover),
                })
                if identifier_info is not None:
                    subset_record["prefix_identifier"] = {
                        "dimension": int(done.size - subset.size),
                        "accepted_query_max": int(
                            identifier_info["accepted_query_max"]),
                        "max_abs_reply": int(
                            identifier_info["max_abs_reply"]),
                        "examined_pairs": int(sum(
                            trial["examined_pairs"]
                            for trial in identifier_trials)),
                        "bounded_attempts": int(len(identifier_trials)),
                        "work_bound": int(sum(
                            trial["work_bound"]
                            for trial in identifier_trials)),
                    }
                subset_records.append(subset_record)
            Wr = np.asarray(recovered_prefix, dtype=np.int64)
            br = np.asarray(recovered_bias, dtype=np.int64)
            if Wr.shape != (Wst.shape[0], C_live):
                raise AssertionError("sequential LTA did not recover every column")
            if subset_query_bound != sequential_lta_query_bound(subsets, T):
                raise AssertionError("sequential LTA query bound accounting drift")
            out = {
                "m": int(Wst.shape[0]), "d": int(C_live), "T": int(T),
                "A": int(max(record["query_max"]
                             for record in subset_records)),
                "status": "ok", "error": "",
                "columns_failed": 0, "columns_backtracked": 0,
                "unresolved_rows": 0, "channel_rounding_failures": int(
                    full_out.get("channel_rounding_failures", 0) + sum(
                        record.get("channel_rounding_failures", 0)
                        for record in subset_records)),
                "inadmissible_query_entries": int(
                    full_out.get("inadmissible_query_entries", 0) + sum(
                        record.get("inadmissible_query_entries", 0)
                        for record in subset_records)),
                "n_queries": int(
                    full_out.get("n_queries", 0) + sum(
                        record.get("n_queries", 0)
                        for record in subset_records)),
                "n_passes": int(sum(record.get("n_passes", 0)
                                    for record in subset_records)),
                "sequential_channel_subsets": True,
                "channel_subset_size_bound": 16,
                "channel_subset_count": int(len(subsets)),
                "channel_subset_query_bound": int(subset_query_bound),
                "channel_subset_closed_form_query_bound": int(
                    sequential_lta_query_bound(subsets, T)),
                "full_then_subset_closed_form_query_bound": int(
                    26 + 6 * int(T) * C_live
                    + sequential_lta_query_bound(subsets, T)),
                "prefix_identifier_work_bound": int(identifier_work_bound),
                "subset_runs": subset_records,
                "initial_full_run": _strip(full_out),
                "probe_range": probe_range,
                "probe_range_zero_query": True,
                "_W_rec": Wr, "_b_rec": br,
                "_x0": np.zeros(C_live, dtype=np.int64),
            }
        elif full_out is None:
            out = run_lta(Wst, bst, query_max, T, rng_a, None, channel=ch,
                          deadline=deadline, diagnostics=diagnostics)
            if probe_range_bits:
                out["probe_range"] = probe_range
                out["probe_range_zero_query"] = True
            require_lta_run_certified(out, item["layer"])
            Wr, br = out.pop("_W_rec"), out.pop("_b_rec")
        require_lta_run_certified(out, item["layer"])
        out.pop("_x0")
        if probe_range_bits and C_live > 32:
            out.pop("_W_rec", None)
            out.pop("_b_rec", None)
        rec["lta"] = _strip(out)
        if out.get("sequential_channel_subsets"):
            rec["discarded_initial_isolation_failures"] = int(
                ch.isolation_failures)
            rec["isolation_failures"] = int(sum(
                record.get("isolation_failures", 0)
                for record in out.get("subset_runs", [])))
        else:
            rec["isolation_failures"] = int(ch.isolation_failures)
        exp = {}
        for ci in range(C_out):
            for t in taps:
                y, x = posof[t]
                exp.setdefault(int(bgmap[ci, y, x]), []).append((ci, t))
        slopes = [Wr[i] for i in range(Wr.shape[0])]
        cands = [list(exp.get(int(br[i]), [])) for i in range(Wr.shape[0])]
        rec["rows_without_intercept_match"] = int(sum(1 for c in cands if not c))
        rec["rows_fixed_by_intercept"] = int(sum(1 for c in cands if len(c) == 1))
        cands0 = [list(c) for c in cands]
        nmq, attempt, ainfo = 0, 0, None
        all_membership_evidence = []
        membership_range = int(A)
        if probe_range_bits:
            # Membership anchors may use the signed headroom left above the
            # largest retained background any query context can have.
            background_cap = max(
                int(np.abs(bgmap).max()),
                int(retained_shortcut_limits.get(nm, 0)))
            headroom = ((1 << (int(probe_range_bits) - 1)) - 1
                        - background_cap)
            membership_range = max(int(A), headroom // max(
                1, C_live * ((1 << (int(weight_bits) - 1)) - 1)))
        rec["membership_anchor_range"] = int(membership_range)
        while attempt < 4:
            attempt += 1
            us, ubad = [], 0
            for _u in range(3):
                uu, bad = best_membership_anchor(cands0, slopes, bgmap,
                                                 pls_avail, 1, 3, Ho, Wo,
                                                 C_live, membership_range,
                                                 rng_a, tries=sep_tries)
                us.append(uu)
                ubad = max(ubad, bad)
                if bad == 0:
                    break

            def do_q(pm, taps_m, posof_m, _u):
                plan = _emb(_u, pm)
                canonical_input = sparse_map(
                    C_z, Ho, Wo, plan[1])
                query_bgmap = selected_retained_background(canonical_input)
                bv2, bc2 = bg_for_map(
                    query_bgmap, set(posof_m.values()))
                y = attack.run_session({rb: [plan]}, rb)
                kept, lo = subtract_multiset(y, bv2, bc2)
                expected = int(len(set(posof_m.values())) * C_out)
                if lo or kept.size != expected:
                    raise RuntimeError(
                        "%s membership context mismatch: leftover=%d, "
                        "kept=%d, expected=%d" %
                        (item["layer"], lo, kept.size, expected))
                return kept, query_bgmap

            cands = [list(c) for c in cands0]
            cands, nq2, ev2 = refine_candidates(
                cands, slopes, bgmap, pls_avail, 1, 3, Ho, Wo, us, do_q)
            nmq += nq2
            all_membership_evidence.extend(ev2)
            W_live, b_unused, ainfo = assemble_from_candidates(
                cands, slopes, [int(v) for v in br], C_out, C_live, 3,
                evidence=all_membership_evidence, bgmap=bgmap,
                include_intercepts=False)
            if not ainfo["matching_failures"]:
                break

        def do_multi(pixel_values, terms):
            pixels = {pm: _emb(u, pm)[1][pm]
                      for pm, u in pixel_values.items()}
            canonical_input = sparse_map(C_z, Ho, Wo, pixels)
            query_bgmap = selected_retained_background(canonical_input)
            affected = set()
            for term in terms:
                affected.update(term["posof"].values())
            bv2, bc2 = bg_for_map(query_bgmap, affected)
            y = attack.run_session({rb: [("pixels", pixels)]}, rb)
            kept, lo = subtract_multiset(y, bv2, bc2)
            expected = int(len(affected) * C_out)
            if lo or kept.size != expected:
                raise RuntimeError(
                    "%s separating context mismatch: leftover=%d, kept=%d, "
                    "expected=%d" %
                    (item["layer"], lo, kept.size, expected))
            return kept, query_bgmap

        def do_retained_context_query(assign_a, assign_b):
            """Separate conv2 assignments by varying the retained shortcut input.

            A fixed retained-input probe can give two shortcut channels the same
            background at every addressed position.  Swapping all nine conv2 taps
            between those channels is then invisible to any query that varies only
            the primary conv2 input.  Search for another already-controllable input
            to the block's first convolution that (i) locates every conv2 coordinate
            needed below and (ii) makes a primary-input query separate the two full
            residual maps.  The oracle reply, not the prediction, decides which
            assignment survives.
            """
            carrier_spec = next(
                sp for sp in rounds[ra].inputs if sp["kind"] == "new")
            C_car, H_car, Win_car = carrier_spec["in_shape"]
            st_car, k_car = carrier_spec["stride"], carrier_spec["k"]
            W1_car = recovered[nm + ".conv1"]["W"]
            b_car = recovered[nm + ".conv1"]["b"]
            old_cmap = probe_canon[ra]
            old_carrier_positions = [
                (int(y), int(x))
                for y, x in zip(*np.nonzero(np.any(old_cmap != 0, axis=0)))
            ]
            carrier_live = live_map.get(carrier_spec["frame"])
            carrier_live = (
                np.arange(C_car, dtype=np.int64) if carrier_live is None
                else np.asarray(carrier_live, dtype=np.int64))
            if carrier_spec["frame"] < 0:
                addressable = {(y, x) for y in range(H_car)
                               for x in range(Win_car)}
            else:
                addressable = set(
                    group_need.get(carrier_spec["frame"],
                                   placements(H_car, Win_car)))

            # The old conv1 probe need not touch a coordinate sampled by the
            # shortcut.  In particular, the stride-2 corner probe can be
            # nonzero only on odd coordinates, making every shortcut channel's
            # background equal to its bias.  Add controllable coordinates that
            # the 1x1 shortcut actually samples.  This changes the retained
            # branch, which is the signal needed to separate equal-bias output
            # channels; redrawing only the old positions cannot do so.
            shortcut_positions = retained_shortcut_positions(
                pls_avail, st, H_car, Win_car, addressable)
            if not shortcut_positions:
                return None
            carrier_positions = list(old_carrier_positions)
            for pm in shortcut_positions:
                if pm not in carrier_positions:
                    carrier_positions.append(pm)
            need_idx = np.array([
                c * (Ho * Wo) + y * Wo + x
                for c in live_idx for (y, x) in pls_avail
            ], dtype=np.int64)

            for _ in range(max(32, 4 * int(probe_tries))):
                carrier_map = np.array(old_cmap, dtype=np.int64, copy=True)
                for py, px in shortcut_positions:
                    value = np.array(carrier_map[:, py, px],
                                     dtype=np.int64, copy=True)
                    value[carrier_live] = rng_a.integers(
                        0, A + 1, size=carrier_live.size).astype(np.int64)
                    carrier_map[:, py, px] = value
                carrier_pred = conv_int(
                    carrier_map, W1_car, b_car, st_car, k_car).reshape(-1)
                _uv, inv, counts = np.unique(
                    carrier_pred, return_inverse=True, return_counts=True)
                locatable = counts[inv] == 1
                if need_idx.size and not bool(np.all(locatable[need_idx])):
                    continue

                retained = conv_int(carrier_map, S_can, zc, st, 1)
                alternative_bg = b_block_can[:, None, None] + retained
                sep = separating_multiplacement_query(
                    assign_a, assign_b, slopes, alternative_bg, pls_avail,
                    1, 3, Ho, Wo, C_live, A, rng_a, tries=32)
                if sep is None:
                    continue
                pixel_values, terms, pred_a, pred_b = sep
                pixels = {pm: _emb(u, pm)[1][pm]
                          for pm, u in pixel_values.items()}
                affected = set()
                for term in terms:
                    affected.update(term["posof"].values())
                mask = np.ones((C_out, Ho, Wo), dtype=bool)
                for y, x in affected:
                    mask[:, int(y), int(x)] = False
                bv_alt, bc_alt = multiset_counts(alternative_bg[mask])

                old_probe = attack.probes.get(ra)
                old_probe_canon = probe_canon.get(ra)
                carrier_values = {
                    pm: np.array(carrier_map[:, pm[0], pm[1]],
                                 dtype=np.int64, copy=True)
                    for pm in carrier_positions
                }
                plans = [("pixels", carrier_values)]
                failures_before = attack.probe_multiset_failures
                attack.install_probe(ra, plans, carrier_pred)
                probe_canon[ra] = carrier_map
                try:
                    reply = attack.run_session(
                        {rb: [("pixels", pixels)]}, rb)
                finally:
                    if old_probe is None:
                        attack.probes.pop(ra, None)
                    else:
                        attack.probes[ra] = old_probe
                    if old_probe_canon is None:
                        probe_canon.pop(ra, None)
                    else:
                        probe_canon[ra] = old_probe_canon
                if attack.probe_multiset_failures != failures_before:
                    return None
                kept, _lo = subtract_multiset(reply, bv_alt, bc_alt)
                return {
                    "terms": terms,
                    "observed": Counter(int(v) for v in
                                        np.asarray(kept).ravel()),
                    "bgmap": alternative_bg,
                    "pred_a": pred_a,
                    "pred_b": pred_b,
                    "source": "retained-input",
                }
            return None

        W_live, b_unused, ainfo, nq_sep = certify_with_separating_queries(
            cands, slopes, [int(v) for v in br], C_out, C_live,
            bgmap, pls_avail, 1, 3, Ho, Wo, C_live, A,
            all_membership_evidence, (W_live, b_unused, ainfo),
            do_multi, rng_a, include_intercepts=False,
            alternative_query=do_retained_context_query)
        nmq += nq_sep
        rec["membership_anchor_collisions"] = ubad
        rec["membership_queries"] = nmq
        rec["membership_attempts"] = attempt
        rec["rows_still_ambiguous"] = int(sum(1 for c in cands if len(c) > 1))
        rec["assembly"] = ainfo
        W_can = np.zeros((C_out, C_z * 9), dtype=np.int64)
        W_can[:, cols] = W_live
        max_err, n_exact = row_exactness(W_can, b_block_can, Sc2_can,
                                         b_t[P2])
        fok = bool(np.array_equal(W_can, Sc2_can)
                   and np.array_equal(b_block_can, b_t[P2]))
        ferr = int(np.abs(W_can - Sc2_can).max()) if W_can.size else 0
        rec.update({"max_abs_error_up_to_row_perm": max_err,
                    "exact_up_to_row_perm": bool(max_err == 0),
                    "rows_recovered_exactly": int(np.sum(
                        np.all(W_can == Sc2_can, axis=1))),
                    "frame_check_exact": fok,
                    "frame_check_max_abs_error": ferr})
        recovered[item["layer"]] = {"W": W_can, "b": b_block_can}
        Srec = recovered[nm + ".shortcut"]["W"]
        live_map[g2] = np.array([c for c in range(C_out)
                                 if W_can[c].any() or Srec[c].any()],
                                dtype=np.int64)
        dead_ch = [c for c in range(C_out)
                   if not (W_can[c].any() or Srec[c].any())]
        rec["output_channels_dead"] = len(dead_ch)
        if dead_ch:
            eta = float(item.get("eta", 1.0))
            act = [int(np.clip(np.rint(max(int(b_block_can[c]), 0) / eta), 0, A))
                   for c in dead_ch]
            rec["dead_output_channels"] = dead_ch
            rec["dead_output_channel_constant_activation"] = act
            rec["dead_output_channels_feed_zero"] = bool(all(a == 0 for a in act))
        if rec.get("lta_fixed_retained_context"):
            if original_ra_probe is None:
                attack.probes.pop(ra, None)
            else:
                attack.probes[ra] = original_ra_probe
            probe_canon[ra] = original_ra_canon
            Scon = conv_int(original_ra_canon, S_can, zc, st, 1)
        if not frame_probe_permitted(probe_range_bits, ainfo):
            # An uncertified assembly leaves zero or partial rows, so a frame
            # probe predicted from it says nothing about the true reply and,
            # under a signed reply width, may overflow.  No probe is sent: the
            # record fails verification and the layer is retried.
            rec["probe_verified"] = False
            rec["probe_skipped_uncertified_assembly"] = True
            rec["sessions_used"] = int(oracle.n_sessions - s0)
            return rec
        rec.update(install_conv_probe(
            rb, zspec, W_can, b_block_can, C_z, Ho, Wo, 1, 3,
            C_out, Ho, Wo, Scon, live_map[g2], pls_avail, live_idx,
            residual_context=residual_context))
        if probe_range_bits:
            def build_variant(needed, _r=rb, _spec=zspec, _W=W_can,
                              _b=b_block_can, _extra=Scon,
                              _live=live_map[g2], _li=live_idx):
                channels = sorted(set(int(index) // (Ho * Wo)
                                      for index in needed))
                positions = sorted(set((int(index) % (Ho * Wo) // Wo,
                                        int(index) % Wo)
                                       for index in needed))
                variant = install_conv_probe(
                    _r, _spec, _W, _b, C_z, Ho, Wo, 1, 3,
                    C_out, Ho, Wo, _extra, _live, pls_avail, _li,
                    target_channels=channels,
                    target_placements=positions, install=False,
                    residual_context=residual_context)
                probe_object = variant["_probe_object"]
                probe_object["canonical_map"] = variant["_cmap"]
                return probe_object
            attack.register_probe_factory(rb, build_variant)
        rec["sessions_used"] = int(oracle.n_sessions - s0)
        return rec

    def do_fc(item):
        rf, g = item["round"], item["group"]
        spec = rounds[rf].inputs[0]
        C, H, Win = spec["in_shape"]
        gfr = spec["frame"]
        m = rounds[rf].out_shape[0]
        s0 = oracle.n_sessions
        rec = {"layer": "fc", "round": rf, "group": g, "kind": "fc",
               "C_in": C, "H_in": H, "m": m}
        src = max(r for r in attack.probes if rounds[r].group == gfr)
        mask = attack.probes[src]["locatable"].reshape(C, H, Win)
        live = live_map.get(gfr)
        live_idx = (np.arange(C, dtype=np.int64) if live is None
                    else np.asarray(live, dtype=np.int64))
        rec["input_channels_live"] = int(live_idx.size)
        rec["input_channels_dead"] = int(C - live_idx.size)
        dead_input_channels = np.setdiff1d(
            np.arange(C, dtype=np.int64), live_idx)
        merge_omission_edges(omission_ledger, build_omission_metadata(
            gfr, dead_input_channels, "fc", "fc", "W", None,
            m, 1, 1, (C, H, Win), (m,), pooling="rint(mean)"))
        hw = H * Win
        Sc = canonical_column_matrix(spec["W"], Pchan.get(gfr), 1)
        b_t = np.asarray(rounds[rf].b, dtype=np.int64)
        W_fc = np.zeros((m, C), dtype=np.int64)
        if probe_range_bits:
            if src not in attack.probe_factories:
                raise RuntimeError("FC input frame has no per-query probe factory")
            pool_positions = group_need.get(
                gfr, required_placements(H, Win, 1, 1, pool=True))
            per_channel_counts = []
            per_channel_values = []
            y0 = attack.run_session({rf: [("zero",)]}, rf)
            for channel in live_idx:
                position_indices = [
                    (tuple(position),
                     int(channel) * hw + int(position[0]) * Win
                     + int(position[1]))
                    for position in pool_positions]
                needed = tuple(sorted(
                    index for _position, index in position_indices))
                key = (int(src), needed)
                probe = attack.probe_variants.get(key)
                if probe is None:
                    probe = attack.probe_factories[src](needed)
                    attack.probe_variants[key] = probe
                locatable = np.asarray(probe["locatable"], dtype=bool)
                Qc = [position for position, index in position_indices
                      if bool(locatable[int(index)])]
                if len(Qc) != len(pool_positions):
                    raise RuntimeError(
                        "FC channel %d locates %d/%d pooling positions" %
                        (int(channel), len(Qc), len(pool_positions)))
                target_value = next((
                    value for value in range(1, A + 1)
                    if int(np.rint(len(Qc) * value / hw)) == 1), None)
                if target_value is None:
                    raise RuntimeError(
                        "FC channel %d has no admissible pooled unit target" %
                        int(channel))
                pixels = {}
                for position in Qc:
                    vector = np.zeros(C, dtype=np.int64)
                    vector[int(channel)] = int(target_value)
                    pixels[position] = vector
                reply = attack.run_session(
                    {rf: [("pixels", pixels)]}, rf)
                W_fc[:, int(channel)] = reply - y0
                per_channel_counts.append(int(len(Qc)))
                per_channel_values.append(int(target_value))
            rec.update({
                "pooling_positions_total": int(hw),
                "pooling_positions_located_min": int(min(per_channel_counts)),
                "pooling_positions_located_max": int(max(per_channel_counts)),
                "pooling_target_value_min": int(min(per_channel_values)),
                "pooling_target_value_max": int(max(per_channel_values)),
                "pooled_alphabet_max": 1,
                "channel_specific_pooling": True,
            })
        else:
            Q = [(y, x) for y in range(H) for x in range(Win)
                 if bool(mask[live_idx, y, x].all())]
            nq = len(Q)
            rec["pooling_positions_located"] = nq
            rec["pooling_positions_total"] = hw
            tmap, A_eff = {}, -1
            for uv in range(0, A + 1):
                t = int(round(uv * hw / nq)) if nq else 0
                if t > A:
                    break
                if nq and int(np.rint(nq * t / hw)) == uv:
                    tmap[uv] = t
                    A_eff = uv
                else:
                    break
            rec["pooled_alphabet_max"] = int(A_eff)
            if A_eff < 1:
                rec.update({"status": "pooled alphabet empty",
                            "exact_up_to_row_perm": False,
                            "sessions_used": int(oracle.n_sessions - s0)})
                recovered["fc"] = {"W": np.zeros((m, C), np.int64),
                                   "b": np.zeros(m, np.int64)}
                return rec

            def fcq(u):
                pix = {q: np.array([tmap[int(v)] for v in u], dtype=np.int64)
                       for q in Q}
                return attack.run_session({rf: [("pixels", pix)]}, rf)

            y0 = fcq(np.zeros(C, dtype=np.int64))
            for c in live_idx:
                uu = np.zeros(C, dtype=np.int64)
                uu[int(c)] = 1
                W_fc[:, int(c)] = fcq(uu) - y0
        b_fc = np.asarray(y0, dtype=np.int64)
        rec["readout"] = ("unshuffled final round, labelled read, "
                          "live channels + 1 sessions")
        Sc = np.array(Sc, copy=True)
        Sc[:, np.setdiff1d(np.arange(C), live_idx)] = 0
        err = int(np.abs(W_fc - Sc).max()) if W_fc.size else 0
        errb = int(np.abs(b_fc - b_t).max())
        rec.update({"max_abs_error_up_to_row_perm": max(err, errb),
                    "exact_up_to_row_perm": bool(max(err, errb) == 0),
                    "rows_recovered_exactly": int(np.sum(
                        np.all(W_fc == Sc, axis=1) & (b_fc == b_t))),
                    "frame_check_exact": bool(max(err, errb) == 0),
                    "frame_check_max_abs_error": max(err, errb),
                    "sessions_used": int(oracle.n_sessions - s0)})
        recovered["fc"] = {"W": W_fc, "b": b_fc}
        return rec

    def probe_retry_needed(record):
        if record.get("probe_verified") is False:
            return True
        if record.get("probe_complete_frame_required") is not True:
            return False
        if "probe_location_or_exchangeability_complete" in record:
            return record.get(
                "probe_location_or_exchangeability_complete") is not True
        return record.get("probe_needed_all_located") is not True

    def retry_probe_only(item, record):
        # An uncertified assembly is redone in full: a probe built from it
        # would carry no information about the true reply.
        if retry_redoes_layer(item, record, bool(probe_range_bits)):
            return handlers[item["kind"]](item)
        r, g = item["round"], item["group"]
        spec = rounds[r].inputs[0]
        C_in, H, Win = spec["in_shape"]
        st, k = spec["stride"], spec["k"]
        C_out, Ho, Wo = rounds[r].out_shape
        gfr = spec["frame"]
        live_in = live_map.get(gfr)
        live_in = (np.arange(C_in, dtype=np.int64) if live_in is None
                   else np.asarray(live_in, dtype=np.int64))
        before = oracle.n_sessions
        probe = install_conv_probe(
            r, spec, recovered[item["layer"]]["W"],
            recovered[item["layer"]]["b"], C_in, H, Win, st, k,
            C_out, Ho, Wo, None, live_map.get(g),
            [tuple(position) for position in record["addressable_placements"]],
            live_in)
        for key in list(record):
            if key.startswith("probe_"):
                record.pop(key)
        record.update(probe)
        record["sessions_used"] = int(
            record.get("sessions_used", 0) + oracle.n_sessions - before)
        return record

    handlers = {"conv": do_conv, "shortcut": do_shortcut, "conv2": do_conv2,
                "fc": do_fc}
    attack_order = list(meta)
    prefetched_shortcuts = {}

    def reset_low_bit_rng(item, phase):
        if not probe_range_bits:
            return
        kind_code = {"conv": 1, "shortcut": 2, "conv2": 3, "fc": 4}[
            item["kind"]]
        deterministic = np.random.default_rng([
            seed, 2, int(phase), int(item["round"]),
            int(item["group"]), kind_code])
        rng_a.bit_generator.state = deterministic.bit_generator.state

    for item_index, item in enumerate(attack_order):
        emit("layer-start", layer=item["layer"],
             candidates=0, redraws=repairs)
        if deadline is not None and time.time() > deadline:
            stopped = "time box reached before %s" % item["layer"]
            break
        gin = None
        for sp in rounds[item["round"]].inputs:
            if sp["kind"] == "new":
                gin = sp["frame"]
                break
        lv = live_map.get(gin, None)
        if lv is not None and len(lv) == 0:
            stopped = ("no live input channel remains at %s: the preceding "
                       "frame collapsed" % item["layer"])
            break
        if (probe_range_bits and item["kind"] == "conv"
                and item["layer"].endswith(".conv1")):
            shortcut_item = attack_order[item_index + 1]
            if shortcut_item["kind"] != "shortcut":
                raise AssertionError("conv1 is not followed by its shortcut")
            reset_low_bit_rng(shortcut_item, phase=1)
            emit("shortcut-precert-start", layer=shortcut_item["layer"],
                 candidates=0, redraws=0)
            dropped_before = int(attack.missing_coordinate_events)
            precert = handlers["shortcut"](shortcut_item)
            if int(attack.missing_coordinate_events) > dropped_before:
                raise RuntimeError(
                    "%s dropped writes to unlocated coordinates" %
                    shortcut_item["layer"])
            if not recovery_record_is_certified(precert):
                raise RuntimeError(
                    "uncertified shortcut precertificate at %s" %
                    shortcut_item["layer"])
            prefetched_shortcuts[shortcut_item["layer"]] = precert
            emit("shortcut-precert-finish", layer=shortcut_item["layer"],
                 candidates=0, redraws=0, certified=True)
        reset_low_bit_rng(item, phase=0)
        if item["kind"] == "shortcut" and item["layer"] in prefetched_shortcuts:
            rec = prefetched_shortcuts.pop(item["layer"])
            rec["precertified_before_conv1"] = True
        else:
            dropped_before = int(attack.missing_coordinate_events)
            rec = handlers[item["kind"]](item)
            # A dropped write silently changes the query the recovery assumes,
            # so the layer is refused at once instead of propagating.
            if int(attack.missing_coordinate_events) > dropped_before:
                raise RuntimeError(
                    "%s dropped writes to unlocated coordinates" %
                    item["layer"])
        # Detect and retry, as in step 4: the probe is installed with a fresh
        # anchor, so its verification is a genuine prediction about the recovered
        # matrix and a failure is the client's own signal to redo the layer.
        tries = 0
        replaced_attempts = []
        while (repair_attempts
               and probe_retry_needed(rec)
               and tries < retry_budget(repair_attempts, rec)
               and (deadline is None or time.time() < deadline)):
            tries += 1
            repairs += 1
            replaced_attempts.append(attempt_trail_entry(tries, rec))
            log("  %-26s probe verification failed, retrying (attempt %d)"
                % (rec["layer"], tries))
            dropped_before = int(attack.missing_coordinate_events)
            rec = retry_probe_only(item, rec)
            if int(attack.missing_coordinate_events) > dropped_before:
                raise RuntimeError(
                    "%s dropped writes to unlocated coordinates on retry" %
                    item["layer"])
        rec["repair_attempts_used"] = tries
        if replaced_attempts:
            rec["replaced_attempts"] = replaced_attempts
        records.append(rec)
        emit("layer-finish", layer=rec["layer"],
             candidates=int(rec.get("rows_still_ambiguous", 0)),
             redraws=int(rec.get("repair_attempts_used", 0)),
             certified=bool(recovery_record_is_certified(rec)))
        log("  %-26s %-9s sess=%-6d exact=%-5s frame=%-5s loc=%s/%s probe=%s"
            % (rec["layer"], rec["kind"], rec["sessions_used"],
               rec.get("exact_up_to_row_perm"), rec.get("frame_check_exact"),
               rec.get("probe_located_needed", "-"),
               rec.get("probe_needed_coordinates", "-"),
               rec.get("probe_verified", "-")))
        if not recovery_record_is_certified(rec):
            stopped = "uncertified recovery record at %s" % rec["layer"]
            break
        if max_records and len(records) >= int(max_records):
            stopped = "record limit reached after %d certified records" % len(records)
            break

    ext = None
    if not stopped:
        try:
            blocks = []
            for blk in net.blocks:
                nm = blk["name"]
                blocks.append({
                    "name": nm, "W1": recovered[nm + ".conv1"]["W"],
                    "b1": recovered[nm + ".conv1"]["b"], "eta1": blk["eta1"],
                    "W2": recovered[nm + ".conv2"]["W"],
                    "b2": recovered[nm + ".conv2"]["b"],
                    "S": recovered[nm + ".shortcut"]["W"],
                    "bs": np.zeros_like(recovered[nm + ".shortcut"]["b"]),
                    "eta": blk["eta"], "shortcut": blk["shortcut"],
                    "C_in": blk["C_in"], "C_out": blk["C_out"]})
            ext = IntResNet20({"W": recovered["conv1"]["W"],
                               "b": recovered["conv1"]["b"],
                               "eta": net.stem["eta"]}, blocks,
                              {"W": recovered["fc"]["W"],
                               "b": recovered["fc"]["b"]}, A)
        except Exception as exc:
            stopped = "assembly failed: %s: %s" % (type(exc).__name__, exc)
    summary = {
        "mode": "R3", "interface": "feature map",
        "permutation": "all output coordinates, fresh per group per session",
        "T": int(T), "noise_law": noise_law, "rounds": len(rounds),
        "honest_activation_max": int(A), "message_max": int(message_max),
        "probe_range_bits": int(probe_range_bits),
        "weight_bits": int(weight_bits),
        "layers_attacked": len(records), "layers_total": len(meta),
        "layers_exact": int(sum(1 for r in records
                                if r.get("exact_up_to_row_perm"))),
        "sessions_total": int(oracle.n_sessions),
        "round_evaluations_total": int(oracle.n_round_evaluations),
        "replies_read": int(oracle.n_replies_read),
        "memoised_round_evaluations": int(oracle.cache_hits),
        "probe_rounds": int(attack.probe_rounds),
        "probe_multiset_failures": int(attack.probe_multiset_failures),
        "frame_unavailable_events": int(attack.frame_unavailable),
        "missing_coordinate_events": int(attack.missing_coordinate_events),
        "missing_coordinates": int(attack.missing_coordinates),
        "oracle_rounding_exact": bool(oracle.rounding_exact),
        "oracle_rounding_failures": int(oracle.n_rounding_failures),
        "inadmissible_query_entries": int(oracle.inadmissible_entries),
        "isolation_failures": int(sum(r.get("isolation_failures", 0)
                                      for r in records)),
        "omission_metadata": sorted(
            omission_ledger.values(), key=lambda edge: edge["edge_id"]),
        "repair_attempts_allowed": int(repair_attempts),
        "repairs_triggered": int(repairs),
        "stopped_reason": stopped,
        "wall_time_sec": round(time.time() - t0, 2),
    }
    return records, ext, summary
