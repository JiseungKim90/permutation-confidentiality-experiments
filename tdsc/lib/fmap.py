"""Feature-map interface and probe packing (step 4, sub-problem B).

New module.  A layer consumes C_in x H x W and produces C_out x Ho x Wo with a
3x3 (or 1x1) kernel, stride 1 or 2 and `same` zero padding.  Output positions
whose receptive fields are disjoint are independent probes, so one feature-map
query carries several independent LTA probes.

Channel-only permutation leaves the spatial index public, so the client knows
which reply entries belong to which probe; the probes are therefore exactly the
single-patch responses of steps 2b/3, which `equivalence_error` checks against a
real convolution on the packed map for every geometry used.
"""
import numpy as np


def out_size(H, stride):
    return (H + stride - 1) // stride


def lattice(H_in, stride, k=3, spacing=None):
    """Output positions whose full k x k receptive field lies inside the image and
    whose receptive fields are pairwise disjoint."""
    Ho = out_size(H_in, stride)
    r = k // 2
    lo = int(np.ceil(r / stride)) if stride > 0 else 0
    hi = (H_in - 1 - r) // stride
    if k == 1:
        lo, hi = 0, Ho - 1
        step = 1
    else:
        step = int(np.ceil(k / stride))
    ys = list(range(lo, hi + 1, step))
    return ys, Ho


def lattice_count(H_in, W_in, stride, k=3):
    ys, _ = lattice(H_in, stride, k)
    xs, _ = lattice(W_in, stride, k)
    return len(ys) * len(xs)


def lattice_positions(H_in, W_in, stride, k=3):
    ys, _ = lattice(H_in, stride, k)
    xs, _ = lattice(W_in, stride, k)
    return [(y, x) for y in ys for x in xs]


def pack_map(C_in, H_in, W_in, stride, k, patches, positions):
    """Build an input map carrying one patch per output position.

    patches[i] is a flat vector of length C_in * k * k, channel-major
    (index = c * k*k + slot), matching the conv weight flattening.
    """
    xmap = np.zeros((C_in, H_in, W_in), dtype=np.int64)
    r = k // 2
    kk = k * k
    for patch, (y, x) in zip(patches, positions):
        p = np.asarray(patch, dtype=np.int64).reshape(C_in, k, k)
        for kh in range(k):
            for kw in range(k):
                iy = y * stride - r + kh
                ix = x * stride - r + kw
                if 0 <= iy < H_in and 0 <= ix < W_in:
                    xmap[:, iy, ix] = p[:, kh, kw]
    return xmap


def conv_int(xmap, Wflat, b, stride, k=3):
    """Exact integer convolution with `same` zero padding.

    Wflat is (C_out, C_in * k * k) channel-major, as everywhere else here.
    """
    xmap = np.asarray(xmap, dtype=np.int64)
    C_in, H, W = xmap.shape
    C_out = Wflat.shape[0]
    Ho, Wo = out_size(H, stride), out_size(W, stride)
    r = k // 2
    pad = np.zeros((C_in, H + 2 * r, W + 2 * r), dtype=np.int64)
    pad[:, r:r + H, r:r + W] = xmap
    cols = np.empty((C_in * k * k, Ho * Wo), dtype=np.int64)
    ys = np.arange(Ho) * stride
    xs = np.arange(Wo) * stride
    for kh in range(k):
        for kw in range(k):
            blk = pad[:, kh:kh + 0 + (ys[-1] + 1), kw:kw + (xs[-1] + 1)] \
                if False else pad[np.ix_(np.arange(C_in), ys + kh, xs + kw)]
            cols[np.arange(C_in) * (k * k) + (kh * k + kw), :] = blk.reshape(C_in, -1)
    out = Wflat @ cols + np.asarray(b, dtype=np.int64)[:, None]
    return out.reshape(C_out, Ho, Wo)


def conv_int_batch(xmaps, Wflat, b, stride, k=3):
    """Exact integer convolution for a batch of NCHW feature maps.

    This is the batched counterpart of :func:`conv_int`. It constructs the
    same channel-major im2col matrix for each image and performs integer matrix
    multiplication without changing the arithmetic model.
    """
    xmaps = np.asarray(xmaps, dtype=np.int64)
    if xmaps.ndim != 4:
        raise ValueError("xmaps must have shape (N, C, H, W)")
    N, C_in, H, W = xmaps.shape
    Wflat = np.asarray(Wflat, dtype=np.int64)
    C_out = Wflat.shape[0]
    if Wflat.shape[1] != C_in * k * k:
        raise ValueError("weight/input shape mismatch")
    Ho, Wo = out_size(H, stride), out_size(W, stride)
    r = k // 2
    pad = np.zeros((N, C_in, H + 2 * r, W + 2 * r), dtype=np.int64)
    pad[:, :, r:r + H, r:r + W] = xmaps
    cols = np.empty((N, C_in * k * k, Ho * Wo), dtype=np.int64)
    ys = np.arange(Ho) * stride
    xs = np.arange(Wo) * stride
    channels = np.arange(C_in) * (k * k)
    for kh in range(k):
        for kw in range(k):
            block = pad[:, :, ys + kh, :][:, :, :, xs + kw]
            cols[:, channels + (kh * k + kw), :] = block.reshape(
                N, C_in, -1)
    out = np.matmul(Wflat[None, :, :], cols)
    out += np.asarray(b, dtype=np.int64)[None, :, None]
    return out.reshape(N, C_out, Ho, Wo)


def equivalence_error(C_in, H_in, W_in, stride, k, Wflat, b, patches, positions,
                      rng=None):
    """Max |real convolution on the packed map at the probe positions
       - (Wflat @ patch + b)| over the probes.  Zero means the packed query is
    exactly a bundle of independent single-patch queries."""
    xmap = pack_map(C_in, H_in, W_in, stride, k, patches, positions)
    full = conv_int(xmap, Wflat, b, stride, k)
    err = 0
    for patch, (y, x) in zip(patches, positions):
        want = Wflat @ np.asarray(patch, dtype=np.int64) + np.asarray(b, dtype=np.int64)
        err = max(err, int(np.abs(full[:, y, x] - want).max()))
    return err, xmap, full


class PackedChannel:
    """lib.lta.Channel-compatible adapter that packs the T d step queries of one
    LTA pass into ceil(T d / (P - 1)) feature-map sessions.  One lattice cell per
    session carries a zero patch whose reply must equal b exactly; mismatches are
    counted."""

    def __init__(self, W_eff, b_eff, A, attack, vary_round, vary_input, observe,
                 schedule, n_probes, embed=None):
        self.W = np.ascontiguousarray(W_eff, dtype=np.int64)
        self.b = np.ascontiguousarray(b_eff, dtype=np.int64)
        self.m, self.d = self.W.shape
        self.A = int(A)
        self.attack = attack
        self.vary_round = int(vary_round)
        self.vary_input = int(vary_input)
        self.observe = int(observe)
        self.schedule = {k: list(v) for k, v in schedule.items()}
        self.embed = embed
        self.n_probes_per_session = max(1, int(n_probes) - 1)
        self.n_queries = 0            # LTA probes
        self.packed_sessions = 0
        self.zero_check_mismatches = 0
        self.zero_checks = 0
        self.inadmissible_query_entries = 0
        self.backend = None
        self.anchor_responses = []
        self._base = None
        self._x0 = None
        self._cache = {}
        self._T = None

    # -- plumbing
    def exact(self, x):
        return self.W @ np.asarray(x, dtype=np.int64) + self.b

    def _check_admissible(self, x):
        self.inadmissible_query_entries += int(np.sum((x < 0) | (x > self.A)))

    def _one(self, xc):
        sched = {k: list(v) for k, v in self.schedule.items()}
        plans = list(sched[self.vary_round])
        plans[self.vary_input] = ("canon", xc if self.embed is None else self.embed(xc))
        sched[self.vary_round] = plans
        return self.attack.run_session(sched, self.observe)

    def _packed(self, xs):
        """One session carrying len(xs) probes plus a zero-patch check."""
        vecs = [x if self.embed is None else self.embed(x) for x in xs]
        zero = np.zeros(self.d, dtype=np.int64)
        vecs.append(zero if self.embed is None else self.embed(zero))
        sched = {k: list(v) for k, v in self.schedule.items()}
        outs = self.attack.run_session_multi(sched, self.observe, self.vary_round,
                                             self.vary_input, vecs)
        self.packed_sessions += 1
        self.zero_checks += 1
        if not np.array_equal(np.sort(outs[-1]), np.sort(self.b)):
            self.zero_check_mismatches += 1
        return outs[:-1]

    def query(self, x):
        x = np.asarray(x, dtype=np.int64)
        self._check_admissible(x)
        self.n_queries += 1
        return self._one(x)

    def prepare_anchor(self, x0):
        x0 = np.asarray(x0, dtype=np.int64)
        self._x0 = x0
        self._base = self.exact(x0)
        self._cache = {}

    def set_anchor(self, x0):
        x0 = np.asarray(x0, dtype=np.int64)
        self._check_admissible(x0)
        self.prepare_anchor(x0)
        y = self.query(x0)
        self.anchor_responses.append((x0.copy(), y.copy()))
        return y

    def set_T(self, T):
        self._T = int(T)

    def _prefetch(self):
        T = self._T
        keys = [(j, t) for j in range(self.d) for t in range(1, T + 1)]
        xs = []
        for j, t in keys:
            x = self._x0.copy()
            x[j] += t
            self._check_admissible(x)
            xs.append(x)
        n = self.n_probes_per_session
        for s in range(0, len(keys), n):
            batch = xs[s:s + n]
            outs = self._packed(batch)
            for kk, yy in zip(keys[s:s + n], outs):
                self._cache[kk] = yy
        self.n_queries += len(keys)

    def query_step(self, j, t):
        if not self._cache:
            self._prefetch()
        return self._cache[(int(j), int(t))]

    @property
    def rounding_exact(self):
        return self.attack.o.rounding_exact

    @property
    def n_rounding_failures(self):
        return self.attack.o.n_rounding_failures


# ----------------------------------------------------------- feature-map net
def block_stride(name):
    return 2 if name in ("layer2.0", "layer3.0") else 1


def quantise_resnet_fmap(model, w_bits, a_bits, calib_images, normalise=None):
    """Quantise a CIFAR ResNet with requantisation calibrated on real
    feature maps (the same weight scales as the single-patch quantiser; only the
    activation statistics, hence the eta and the biases, differ)."""
    from .resnet20 import resnet_float_params, fold_input_normalisation, IntResNet20
    A = 2 ** a_bits - 1
    qmax = 2 ** (w_bits - 1) - 1
    fp = resnet_float_params(model)
    if normalise is not None:
        fp = fold_input_normalisation(fp, normalise[0], normalise[1])
    s_in = 1.0 / A
    X = np.clip(np.rint(np.asarray(calib_images, dtype=np.float64) * A), 0,
                A).astype(np.int64)
    info = {"w_bits": w_bits, "a_bits": a_bits, "A": A, "weight_scales": {},
            "W_int_absmax": {}, "shortcut_int_absmax": {}, "requant_scales": {},
            "accumulator_absmax_calibration": 0, "calibration_images": int(len(X))}
    acc = 0

    def q(W):
        mx = float(np.abs(W).max())
        s = mx / qmax if mx > 0 else 1.0
        return np.rint(W / s).astype(np.int64), s

    Ws, ss = q(fp["stem"]["W"])
    b0 = np.rint(fp["stem"]["b"] / (ss * s_in)).astype(np.int64)
    maps = [conv_int(x, Ws, b0, 1, 3) for x in X]
    acc = max(acc, max(int(np.abs(u).max()) for u in maps))
    mx = max(int(np.maximum(u, 0).max()) for u in maps)
    eta = mx / A if mx > 0 else 1.0
    acts = [np.clip(np.rint(np.maximum(u, 0) / eta), 0, A).astype(np.int64)
            for u in maps]
    s_a = ss * s_in * eta
    stem = {"W": Ws, "b": b0, "eta": eta}
    info["weight_scales"]["conv1"] = ss
    info["W_int_absmax"]["conv1"] = int(np.abs(Ws).max())
    info["requant_scales"]["conv1"] = eta
    blocks = []
    for blk in fp["blocks"]:
        nm = blk["name"]
        st = block_stride(nm)
        W1, s1 = q(blk["W1"])
        b1 = np.rint(blk["b1"] / (s1 * s_a)).astype(np.int64)
        u1 = [conv_int(a, W1, b1, st, 3) for a in acts]
        acc = max(acc, max(int(np.abs(u).max()) for u in u1))
        m1 = max(int(np.maximum(u, 0).max()) for u in u1)
        eta1 = m1 / A if m1 > 0 else 1.0
        a1 = [np.clip(np.rint(np.maximum(u, 0) / eta1), 0, A).astype(np.int64)
              for u in u1]
        s_a1 = s1 * s_a * eta1
        W2, s2 = q(blk["W2"])
        b2 = np.rint(blk["b2"] / (s2 * s_a1)).astype(np.int64)
        s_z = s2 * s_a1
        S = np.rint(blk["Ws"] * s_a / s_z).astype(np.int64)
        bsc = np.rint(blk["bs"] / s_z).astype(np.int64)
        u = [conv_int(z, W2, b2, 1, 3) + conv_int(a, S, bsc, st, 1)
             for z, a in zip(a1, acts)]
        acc = max(acc, max(int(np.abs(v).max()) for v in u))
        mx = max(int(np.maximum(v, 0).max()) for v in u)
        etab = mx / A if mx > 0 else 1.0
        acts = [np.clip(np.rint(np.maximum(v, 0) / etab), 0, A).astype(np.int64)
                for v in u]
        s_a = s_z * etab
        blocks.append({"name": nm, "W1": W1, "b1": b1, "eta1": eta1, "W2": W2,
                       "b2": b2, "S": S, "bs": bsc, "eta": etab,
                       "shortcut": blk["shortcut"], "stride": st,
                       "C_in": blk["C_in"], "C_out": blk["C_out"]})
        info["weight_scales"][nm + ".conv1"] = s1
        info["weight_scales"][nm + ".conv2"] = s2
        info["W_int_absmax"][nm + ".conv1"] = int(np.abs(W1).max())
        info["W_int_absmax"][nm + ".conv2"] = int(np.abs(W2).max())
        info["shortcut_int_absmax"][nm] = int(np.abs(S).max())
        info["requant_scales"][nm + ".conv1"] = eta1
        info["requant_scales"][nm + ".block"] = etab
    pooled = np.stack([a.mean(axis=(1, 2)) for a in acts])
    Wf, sf = q(fp["fc"]["W"])
    bf = np.rint(fp["fc"]["b"] / (sf * s_a)).astype(np.int64)
    out = np.rint(pooled) @ Wf.T + bf
    acc = max(acc, int(np.abs(out).max()))
    info["weight_scales"]["fc"] = sf
    info["W_int_absmax"]["fc"] = int(np.abs(Wf).max())
    info["accumulator_absmax_calibration"] = int(acc)
    info["accumulator_bits_calibration"] = int(acc).bit_length() + 1
    net = IntResNet20(stem, blocks, {"W": Wf, "b": bf}, A)
    return net, info


def quantise_resnet20_fmap(model, w_bits, a_bits, calib_images, normalise=None):
    """Backward-compatible ResNet-20 feature-map quantiser."""
    return quantise_resnet_fmap(model, w_bits, a_bits, calib_images, normalise)


def accumulator_range_report(net):
    """Exact worst-case signed ranges for every simulator affine layer.

    Inputs to each affine map independently range over the public activation
    alphabet ``0..A``.  Residual rounds combine the main and shortcut matrices
    before evaluating the row bounds.
    """
    A = int(net.A)
    rows = []

    def add(name, matrices, bias):
        flat = np.concatenate(
            [np.asarray(matrix, dtype=np.int64).reshape(matrix.shape[0], -1)
             for matrix in matrices], axis=1)
        bias = np.asarray(bias, dtype=np.int64)
        lower = bias + A * np.minimum(flat, 0).sum(axis=1)
        upper = bias + A * np.maximum(flat, 0).sum(axis=1)
        absmax = np.maximum(np.abs(lower), np.abs(upper))
        rows.append({
            "layer": name,
            "row_lower": lower,
            "row_upper": upper,
            "absmax": int(absmax.max()) if absmax.size else 0,
            "minimum_signed_bits": (
                int(absmax.max()).bit_length() + 1 if absmax.size else 1),
        })

    add("conv1", [net.stem["W"]], net.stem["b"])
    for block in net.blocks:
        add(block["name"] + ".conv1", [block["W1"]], block["b1"])
        add(block["name"] + ".conv2+shortcut",
            [block["W2"], block["S"]], block["b2"] + block["bs"])
    add("fc", [net.fc["W"]], net.fc["b"])
    global_absmax = max(item["absmax"] for item in rows)
    return {
        "activation_max": A,
        "layers": rows,
        "global_absmax": int(global_absmax),
        "minimum_signed_bits": int(global_absmax).bit_length() + 1,
    }


def project_accumulator_rows(net, accumulator_bits):
    """Project integer rows so every simulator accumulator fits signed P bits.

    The projection is the A2Q row-L1 construction applied after the simulator's
    per-tensor weight quantisation and bias/requantisation conversion.  Positive
    and negative row masses are bounded separately, which is exact for unsigned
    activations.  It modifies only integer affine coefficients, not attack code.
    """
    import copy

    projected = copy.deepcopy(net)
    A = int(projected.A)
    limit = (1 << (int(accumulator_bits) - 1)) - 1
    changes = []

    def project(name, matrices, bias_arrays):
        bias = sum(np.asarray(value, dtype=np.int64) for value in bias_arrays)
        stacked = np.concatenate(
            [np.asarray(matrix, dtype=np.int64).reshape(matrix.shape[0], -1)
             for matrix in matrices], axis=1)
        original = stacked.copy()
        target_bias = np.clip(bias, -limit, limit).astype(np.int64)
        for row in range(stacked.shape[0]):
            positive = int(np.maximum(stacked[row], 0).sum())
            negative = int((-np.minimum(stacked[row], 0)).sum())
            scales = [1.0]
            if positive:
                scales.append(max(0.0, (limit - int(target_bias[row])) /
                                  float(A * positive)))
            if negative:
                scales.append(max(0.0, (limit + int(target_bias[row])) /
                                  float(A * negative)))
            scale = min(scales)
            if scale < 1.0:
                stacked[row] = np.trunc(stacked[row] * scale).astype(np.int64)
        cursor = 0
        for matrix in matrices:
            width = int(np.prod(matrix.shape[1:]))
            matrix[...] = stacked[:, cursor:cursor + width].reshape(matrix.shape)
            cursor += width
        bias_arrays[0][...] = target_bias
        for extra in bias_arrays[1:]:
            extra[...] = 0
        changes.append({
            "layer": name,
            "coefficients_changed": int(np.count_nonzero(stacked - original)),
            "bias_entries_changed": int(np.count_nonzero(target_bias - bias)),
        })

    project("conv1", [projected.stem["W"]], [projected.stem["b"]])
    for block in projected.blocks:
        project(block["name"] + ".conv1", [block["W1"]], [block["b1"]])
        project(block["name"] + ".conv2+shortcut",
                [block["W2"], block["S"]], [block["b2"], block["bs"]])
    project("fc", [projected.fc["W"]], [projected.fc["b"]])
    report = accumulator_range_report(projected)
    report.update({
        "accumulator_bits": int(accumulator_bits),
        "signed_limit": int(limit),
        "overflow_count": int(sum(
            np.count_nonzero((item["row_lower"] < -limit) |
                             (item["row_upper"] > limit))
            for item in report["layers"])),
        "projection_changes": changes,
    })
    if report["global_absmax"] > limit or report["overflow_count"]:
        raise AssertionError("accumulator row projection failed")
    return projected, report


def forward_fmap(net, X, batch=200):
    """Real convolutional forward pass of an IntResNet20 on images in [0,1]."""
    A = net.A
    outs = []
    Xi = np.clip(np.rint(np.asarray(X, dtype=np.float64) * A), 0, A).astype(np.int64)
    for s in range(0, len(Xi), batch):
        chunk = Xi[s:s + batch]
        acts = []
        for x in chunk:
            u = conv_int(x, net.stem["W"], net.stem["b"], 1, 3)
            a = np.clip(np.rint(np.maximum(u, 0) / net.stem["eta"]), 0, A).astype(np.int64)
            for blk in net.blocks:
                st = blk.get("stride", block_stride(blk["name"]))
                u1 = conv_int(a, blk["W1"], blk["b1"], st, 3)
                a1 = np.clip(np.rint(np.maximum(u1, 0) / blk["eta1"]), 0,
                             A).astype(np.int64)
                v = (conv_int(a1, blk["W2"], blk["b2"], 1, 3)
                     + conv_int(a, blk["S"], blk["bs"], st, 1))
                a = np.clip(np.rint(np.maximum(v, 0) / blk["eta"]), 0,
                            A).astype(np.int64)
            acts.append(a.mean(axis=(1, 2)))
        pooled = np.rint(np.stack(acts))
        outs.append(pooled @ net.fc["W"].T + net.fc["b"])
    return np.concatenate(outs).astype(np.int64)


def forward_fmap_batched(net, X, batch=16):
    """Vectorised exact-integer forward pass, equivalent to ``forward_fmap``."""
    A = net.A
    outs = []
    X = np.asarray(X)
    for s in range(0, len(X), int(batch)):
        chunk = np.clip(
            np.rint(np.asarray(X[s:s + batch], dtype=np.float64) * A),
            0, A).astype(np.int64)
        a = conv_int_batch(
            chunk, net.stem["W"], net.stem["b"], 1, 3)
        a = np.clip(
            np.rint(np.maximum(a, 0) / net.stem["eta"]),
            0, A).astype(np.int64)
        for blk in net.blocks:
            st = blk.get("stride", block_stride(blk["name"]))
            u1 = conv_int_batch(a, blk["W1"], blk["b1"], st, 3)
            a1 = np.clip(
                np.rint(np.maximum(u1, 0) / blk["eta1"]),
                0, A).astype(np.int64)
            v = (conv_int_batch(a1, blk["W2"], blk["b2"], 1, 3)
                 + conv_int_batch(a, blk["S"], blk["bs"], st, 1))
            a = np.clip(
                np.rint(np.maximum(v, 0) / blk["eta"]),
                0, A).astype(np.int64)
        pooled = np.rint(a.mean(axis=(2, 3))).astype(np.int64)
        outs.append(pooled @ net.fc["W"].T + net.fc["b"])
    if not outs:
        return np.empty((0, net.fc["W"].shape[0]), dtype=np.int64)
    return np.concatenate(outs).astype(np.int64)


def forward_fmap_arithmetic_report(net, X, accumulator_bits, batch=16):
    """Run the integer simulator and record actual affine ranges on ``X``."""
    limit = (1 << (int(accumulator_bits) - 1)) - 1
    ranges = {}

    def observe(name, values):
        values = np.asarray(values, dtype=np.int64)
        minimum = int(values.min())
        maximum = int(values.max())
        item = ranges.setdefault(name, {"minimum": minimum, "maximum": maximum})
        item["minimum"] = min(item["minimum"], minimum)
        item["maximum"] = max(item["maximum"], maximum)

    A = int(net.A)
    X = np.asarray(X)
    for start in range(0, len(X), int(batch)):
        a = np.clip(np.rint(np.asarray(
            X[start:start + batch], dtype=np.float64) * A), 0, A).astype(np.int64)
        u = conv_int_batch(a, net.stem["W"], net.stem["b"], 1, 3)
        observe("conv1", u)
        a = np.clip(np.rint(np.maximum(u, 0) / net.stem["eta"]),
                    0, A).astype(np.int64)
        for block in net.blocks:
            stride = block.get("stride", block_stride(block["name"]))
            u1 = conv_int_batch(a, block["W1"], block["b1"], stride, 3)
            observe(block["name"] + ".conv1", u1)
            a1 = np.clip(np.rint(np.maximum(u1, 0) / block["eta1"]),
                         0, A).astype(np.int64)
            u = (conv_int_batch(a1, block["W2"], block["b2"], 1, 3)
                 + conv_int_batch(a, block["S"], block["bs"], stride, 1))
            observe(block["name"] + ".conv2+shortcut", u)
            a = np.clip(np.rint(np.maximum(u, 0) / block["eta"]),
                        0, A).astype(np.int64)
        pooled = np.rint(a.mean(axis=(2, 3))).astype(np.int64)
        logits = pooled @ net.fc["W"].T + net.fc["b"]
        observe("fc", logits)
    overflow_count = 0
    for item in ranges.values():
        item["minimum_signed_bits"] = signed_bits_for_range(
            item["minimum"], item["maximum"])
        item["overflow"] = bool(
            item["minimum"] < -limit or item["maximum"] > limit)
        overflow_count += int(item["overflow"])
    return {
        "accumulator_bits": int(accumulator_bits),
        "signed_limit": int(limit),
        "images": int(len(X)),
        "layers": ranges,
        "minimum_signed_bits": max(
            item["minimum_signed_bits"] for item in ranges.values()),
        "overflow_count": int(overflow_count),
    }


def signed_bits_for_range(minimum, maximum):
    bits = 1
    minimum, maximum = int(minimum), int(maximum)
    while minimum < -(1 << (bits - 1)) or maximum > (1 << (bits - 1)) - 1:
        bits += 1
    return bits


def forward_fmap_parallel(net, X, workers=4):
    """Evaluate disjoint image chunks concurrently with ``forward_fmap``."""
    import concurrent.futures

    X = np.asarray(X)
    n_workers = max(1, min(int(workers), len(X))) if len(X) else 1
    if n_workers == 1:
        return forward_fmap(net, X)
    chunks = [chunk for chunk in np.array_split(X, n_workers) if len(chunk)]
    with concurrent.futures.ThreadPoolExecutor(
            max_workers=n_workers) as executor:
        futures = [executor.submit(forward_fmap, net, chunk)
                   for chunk in chunks]
        outputs = [future.result() for future in futures]
    return np.concatenate(outputs).astype(np.int64)
