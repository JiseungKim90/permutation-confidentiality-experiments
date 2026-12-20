#!/usr/bin/env python3
"""Export a simulator model and captured sessions to Safhire's array layout.

Usage (from the artifact's tdsc directory, PYTHONPATH=.:scripts):
  prep.py MODEL_DIR CAPTURE_DIR OUT_DIR

Simulator layout: feature maps (C, H, W) flattened in C order; kernels
(C_out, C_in*k*k) with cross-correlation. Safhire layout: (H, W, C) flattened
column-major (Julia), kernels (KH, KW, C_in, C_out) used by NNlib.conv, which
flips the kernel. Permutations map reply slot i to a canonical index; they are
re-expressed on Safhire's canonical indexing.
"""
import glob
import os
import sys

import numpy as np

from lib.fmap_partial import build_r3_rounds
from run_extraction import load_network


def s_index(C, H, W):
    """Array o2s with o2s[o] = Safhire flat index of simulator flat index o."""
    c, h, w = np.meshgrid(np.arange(C), np.arange(H), np.arange(W), indexing="ij")
    return (h + H * (w + W * c)).ravel()


def write(path, array, dtype):
    np.asarray(array, dtype=dtype).ravel(order="F").tofile(path)


def kernel_s(Wflat, C_in, k):
    C_out = Wflat.shape[0]
    K = np.asarray(Wflat, dtype=np.float64).reshape(C_out, C_in, k, k)
    K = K[:, :, ::-1, ::-1]                      # NNlib.conv flips the kernel
    return np.transpose(K, (2, 3, 1, 0))         # (KH, KW, C_in, C_out)


def main():
    model_dir, capture_dir, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    net = load_network(os.path.join(model_dir, "integer_model.npz"),
                       os.path.join(model_dir, "integer_model.json"))
    rounds, _ = build_r3_rounds(net, 32)
    meta = ["const P050_ROUNDS = ["]
    shapes = {}
    for r, spec in enumerate(rounds):
        if spec.role == "fc":
            continue
        new = spec.inputs[0]
        C_in, H, W = new["in_shape"]
        C_out, Ho, Wo = spec.out_shape
        shapes[r] = ((C_in, H, W), (C_out, Ho, Wo))
        write(os.path.join(out, "r%02d_K.bin" % r),
              kernel_s(new["W"], C_in, new["k"]), np.float64)
        o2s = s_index(C_out, Ho, Wo)
        bias_s = np.empty(C_out * Ho * Wo, dtype=np.int64)
        bias_s[o2s] = spec.bias_flat()
        write(os.path.join(out, "r%02d_bias.bin" % r), bias_s, np.int64)
        tag = "nothing"
        proj = ""
        proj_stride = 0
        if spec.role == "conv" and r > 0:
            tag = "\"residual_projection\""
            nxt = rounds[r + 1]
            ret = nxt.inputs[1]
            S = np.asarray(ret["W"], dtype=np.float64)       # (C_out, C_in)
            write(os.path.join(out, "r%02d_P.bin" % r),
                  np.transpose(S.reshape(S.shape[0], S.shape[1], 1, 1), (2, 3, 1, 0)),
                  np.float64)
            proj = "r%02d_P.bin" % r
            proj_stride = int(ret["stride"])
            S_shape = (1, 1, S.shape[1], S.shape[0])
        elif spec.role == "sum":
            tag = "\"residual_add\""
        meta.append(
            "  (r=%d, name=\"%s\", tag=%s, in=(%d,%d,%d,1), k=%d, stride=%d, pad=%d,"
            " cout=%d, out=(%d,%d,%d), proj=\"%s\", proj_stride=%d%s),"
            % (r, spec.name, tag, H, W, C_in, new["k"], new["stride"], new["k"] // 2,
               C_out, Ho, Wo, C_out, proj, proj_stride,
               (", proj_shape=(%d,%d,%d,%d)" % S_shape) if proj else ", proj_shape=(0,0,0,0)"))
    meta.append("]")
    with open(os.path.join(out, "model_meta.jl"), "w") as handle:
        handle.write("\n".join(meta) + "\n")

    sessions = []
    for path in sorted(glob.glob(os.path.join(capture_dir, "*.npz"))):
        tag = os.path.splitext(os.path.basename(path))[0]
        with np.load(path, allow_pickle=False) as rec:
            keys = set(rec.files)
            present = sorted({int(k[1:3]) for k in keys})
            if not present or present[0] != 0 or present != list(range(len(present))):
                continue            # the replay needs every round from round 0
            entries = []
            for r in present:
                if r not in shapes:
                    break           # stop at the classifier round
                (C_in, H, W), (C_out, Ho, Wo) = shapes[r]
                p = "r%02d_" % r
                msg = rec[p + "msg0"]
                inframe = rec[p + "inframe0"]
                if r == 0:
                    vec = np.empty_like(msg)
                    vec[s_index(C_in, H, W)] = msg           # canonical frame
                    unshuffle = np.zeros(0, dtype=np.int64)
                else:
                    vec = msg                                # reply-slot order
                    unshuffle = s_index(C_in, H, W)[inframe] + 1
                out_frame = rec[p + "outframe"]
                if out_frame.size == 0:
                    nxt = "r%02d_inframe0" % (r + 1)
                    out_frame = rec[nxt] if nxt in keys else np.arange(C_out * Ho * Wo)
                shuffle = s_index(C_out, Ho, Wo)[out_frame] + 1
                base = "%s_r%02d" % (tag, r)
                write(os.path.join(out, base + "_msg.bin"), vec, np.int64)
                write(os.path.join(out, base + "_unshuffle.bin"), unshuffle, np.int64)
                write(os.path.join(out, base + "_shuffle.bin"), shuffle, np.int64)
                has_reply = (p + "reply") in keys
                if has_reply:
                    write(os.path.join(out, base + "_reply.bin"), rec[p + "reply"], np.int64)
                entries.append("(r=%d, base=\"%s\", reply=%s)" % (r, base, "true" if has_reply else "false"))
            sessions.append("  (tag=\"%s\", rounds=[%s])," % (tag, ", ".join(entries)))
    with open(os.path.join(out, "sessions_meta.jl"), "w") as handle:
        handle.write("const P050_SESSIONS = [\n" + "\n".join(sessions) + "\n]\n")
    print("rounds", len(shapes), "sessions", len(sessions))


if __name__ == "__main__":
    main()
