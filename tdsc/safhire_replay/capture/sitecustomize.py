"""Read-only capture of oracle sessions for the Safhire replay comparison.

Loaded through PYTHONPATH in every process of a rerun. When lib.fmap_partial is
imported, PartialSession.round is wrapped so that, for sampled sessions, each
round's client vectors, frames and ordered reply are written to
$P050_CAPTURE_DIR/<pid>-s<session>.npz. Nothing returned to the caller changes.
"""
import importlib.abc
import importlib.util
import os
import sys

_DIR = os.environ.get("P050_CAPTURE_DIR")
_EVERY = int(os.environ.get("P050_CAPTURE_EVERY", "125"))
_FIRST = int(os.environ.get("P050_CAPTURE_FIRST", "3"))


def _patch(module):
    import numpy as np
    cls = module.PartialSession
    original = cls.round

    def round(self, vectors, read=True):
        vectors = list(vectors)
        s = int(self.o.n_sessions)
        take = s <= _FIRST or s % _EVERY == 0
        r = int(self.r)
        spec = self.o.rounds[r]
        answer = original(self, vectors, read=read)
        if take:
            # Read frames only from the session's cache: never draw from the rng.
            frames_in = []
            for inp in spec.inputs:
                if inp["kind"] == "new" and inp["frame"] >= 0:
                    frames_in.append(np.asarray(self.sigmas[inp["frame"]]).copy())
                else:
                    frames_in.append(np.zeros(0, dtype=np.int64))
            cached = self.sigmas.get(spec.group)
            out_sigma = (np.asarray(cached).copy() if cached is not None
                         else np.zeros(0, dtype=np.int64))
            path = os.path.join(_DIR, "%d-s%06d.npz" % (os.getpid(), s))
            record = {}
            if os.path.exists(path):
                with np.load(path, allow_pickle=False) as old:
                    record = {k: old[k] for k in old.files}
            p = "r%02d_" % r
            for i, v in enumerate(vectors):
                record[p + "msg%d" % i] = np.asarray(v, dtype=np.int64).ravel()
            for i, f in enumerate(frames_in):
                record[p + "inframe%d" % i] = f
            record[p + "outframe"] = out_sigma
            record[p + "name"] = np.array(str(spec.name))
            record[p + "read"] = np.array(bool(read))
            if answer is not None:
                record[p + "reply"] = np.asarray(answer, dtype=np.int64)
            np.savez(path, **record)
        return answer

    cls.round = round


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "lib.fmap_partial":
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        exec_module = loader.exec_module

        def wrapped(module):
            exec_module(module)
            _patch(module)

        loader.exec_module = wrapped
        return spec


if _DIR:
    os.makedirs(_DIR, exist_ok=True)
    sys.meta_path.insert(0, _Finder())
