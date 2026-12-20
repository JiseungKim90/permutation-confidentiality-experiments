"""In-process fixtures for deterministic completion-decoder tests.

The fixture keeps the private development model only inside an in-process
``GraphOracle``.  The decoder receives a deep-copied clone in which exactly the
column slices named by omission-ledger records are zeroed.  Observations store
complete reply Counters so tests cannot accidentally replace multiset replay by
set membership.
"""

from collections import Counter
import copy
from dataclasses import dataclass

import numpy as np

from .graph_oracle import GraphOracle


def reply_counter(values):
    """Canonical, hashable Counter for a complete integer reply."""
    counter = Counter(np.asarray(values, dtype=np.int64).reshape(-1).tolist())
    return tuple((int(value), int(count))
                 for value, count in sorted(counter.items()))


def _normalise_hypotheses(values):
    return tuple(sorted(tuple(int(item) for item in value) if isinstance(
        value, (tuple, list, np.ndarray)) else int(value) for value in values))


@dataclass(frozen=True)
class ExactObservation:
    """One exact decoder constraint with all reply multiplicities retained."""

    source_class: str
    control: int
    member_hypotheses: tuple
    position_hypotheses: tuple
    source_reply: tuple
    consumer_reply: tuple
    residual_reply: tuple
    carrier: str
    primary_mode: str
    blocked_hypotheses: tuple

    @classmethod
    def create(cls, source_class, control, member_hypotheses,
               position_hypotheses, source_reply, consumer_reply,
               residual_reply=None, carrier="", primary_mode="",
               blocked_hypotheses=()):
        members = _normalise_hypotheses(member_hypotheses)
        positions = _normalise_hypotheses(position_hypotheses)
        if not members:
            raise ValueError("an observation requires a member hypothesis")
        if not positions:
            raise ValueError("an observation requires a position hypothesis")
        return cls(
            source_class=str(source_class),
            control=int(control),
            member_hypotheses=members,
            position_hypotheses=positions,
            source_reply=reply_counter(source_reply),
            consumer_reply=reply_counter(consumer_reply),
            residual_reply=(reply_counter(residual_reply)
                            if residual_reply is not None else ()),
            carrier=str(carrier),
            primary_mode=str(primary_mode),
            blocked_hypotheses=_normalise_hypotheses(blocked_hypotheses),
        )

    def replays(self, source_reply, consumer_reply, residual_reply=None):
        return bool(
            self.source_reply == reply_counter(source_reply)
            and self.consumer_reply == reply_counter(consumer_reply)
            and self.residual_reply == (
                reply_counter(residual_reply)
                if residual_reply is not None else ()))


def replay_observations(observations, predictor):
    """Replay every complete observation through ``predictor``.

    ``predictor(observation)`` returns a mapping with ``source_reply`` and
    ``consumer_reply`` and, when present, ``residual_reply``.
    """
    records = []
    for index, observation in enumerate(observations):
        predicted = predictor(observation)
        success = observation.replays(
            predicted["source_reply"], predicted["consumer_reply"],
            predicted.get("residual_reply"))
        records.append({"index": int(index), "success": bool(success)})
    return {
        "observations": len(records),
        "replayed": int(sum(record["success"] for record in records)),
        "success": bool(records and all(record["success"] for record in records)),
        "records": records,
    }


def _edge_array(net, edge):
    owner = str(edge["owner"])
    parameter = str(edge["parameter"])
    if owner == "stem":
        container = net.stem
    elif owner == "block":
        block_index = int(edge["block_index"])
        if not (0 <= block_index < len(net.blocks)):
            raise ValueError("omission block index is out of range")
        container = net.blocks[block_index]
    elif owner == "fc":
        container = net.fc
    else:
        raise ValueError("unknown omission owner %r" % owner)
    if parameter not in container:
        raise ValueError("omission parameter %s.%s does not exist" % (
            owner, parameter))
    value = np.asarray(container[parameter], dtype=np.int64)
    if value.ndim != 2:
        raise ValueError("omission target must be a matrix")
    return container, parameter, value


def clone_with_omissions(private, omissions):
    """Deep-copy ``private`` and zero exactly the declared matrix slices."""
    clone = copy.deepcopy(private)
    seen = set()
    applied = []
    for edge in omissions:
        container, parameter, matrix = _edge_array(clone, edge)
        start = int(edge["column_start"])
        stop = int(edge["column_stop"])
        if not (0 <= start < stop <= matrix.shape[1]):
            raise ValueError("omission column slice is out of range")
        expected = int(edge["expected_coefficient_count"])
        actual = int(matrix.shape[0] * (stop - start))
        if actual != expected:
            raise ValueError(
                "omission coefficient count mismatch: %d != %d" % (
                    actual, expected))
        owner_key = (str(edge["owner"]), int(edge.get("block_index", -1)),
                     parameter)
        cells = {(owner_key, row, column)
                 for row in range(matrix.shape[0])
                 for column in range(start, stop)}
        if seen.intersection(cells):
            raise ValueError("omission ledger contains overlapping slices")
        seen.update(cells)
        truth_nonzero = int(np.count_nonzero(matrix[:, start:stop]))
        matrix[:, start:stop] = 0
        container[parameter] = matrix
        applied.append({
            "edge_id": str(edge["edge_id"]),
            "owner": str(edge["owner"]),
            "block_index": (int(edge["block_index"])
                            if "block_index" in edge else None),
            "parameter": parameter,
            "column_start": start,
            "column_stop": stop,
            "expected_coefficient_count": expected,
            "truth_nonzero_coefficients": truth_nonzero,
        })
    return clone, applied


class _FixtureSession:
    def __init__(self, fixture, session):
        self.fixture = fixture
        self.session = session
        self.round_index = 0

    def round(self, vectors, read=True):
        reply = self.session.round(vectors)
        self.fixture.trace.append({
            "session": int(self.fixture.sessions - 1),
            "round": int(self.round_index),
            "reply_counter": reply_counter(reply),
        })
        self.round_index += 1
        return reply if read else None


class InProcessCompletionOracle:
    """``RpcOracleView``-compatible exact oracle for unit fixtures."""

    def __init__(self, rounds, activation_max, seed=0):
        self.oracle = GraphOracle(
            rounds, int(activation_max),
            noise_fn=lambda size: np.zeros(int(size), dtype=np.longdouble),
            rng=np.random.default_rng(int(seed)))
        self.trace = []
        self.sessions = 0

    def session(self):
        self.sessions += 1
        return _FixtureSession(self, self.oracle.session())

    @classmethod
    def from_feature_map_rounds(cls, rounds, activation_max, seed=0,
                                message_max=None):
        from . import fmap_partial as fp

        fixture = cls.__new__(cls)
        fixture.oracle = fp.PartialOracle(
            rounds, int(activation_max),
            noise_fn=lambda size: np.zeros(int(size), dtype=np.longdouble),
            rng=np.random.default_rng(int(seed)),
            message_max=(int(activation_max) if message_max is None
                         else int(message_max)))
        fixture.trace = []
        fixture.sessions = 0
        return fixture

    def stats(self):
        return {
            "sessions": int(self.sessions),
            "round_evaluations": int(self.oracle.n_round_evaluations),
            "rounding_failures": int(self.oracle.n_rounding_failures),
            "inadmissible_entries": int(self.oracle.inadmissible_entries),
            "trace_records": len(self.trace),
        }


@dataclass
class CompletionFixture:
    private: object
    clone: object
    omissions: tuple
    applied_omissions: tuple
    oracle: InProcessCompletionOracle
    round_metadata: tuple


def build_completion_fixture(private, omissions, seed=0, spatial_size=32):
    """Build a true in-process oracle and its omission-ledger clone."""
    from . import fmap_partial as fp

    clone, applied = clone_with_omissions(private, omissions)
    rounds, metadata = fp.build_r3_rounds(private, int(spatial_size))
    return CompletionFixture(
        private=copy.deepcopy(private),
        clone=clone,
        omissions=tuple(copy.deepcopy(list(omissions))),
        applied_omissions=tuple(applied),
        oracle=InProcessCompletionOracle.from_feature_map_rounds(
            rounds, private.A, seed=seed),
        round_metadata=tuple(metadata),
    )
