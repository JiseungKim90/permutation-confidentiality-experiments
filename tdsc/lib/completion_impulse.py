"""Exact labelled impulse constraints for deterministic completion.

Each observation keeps the complete consumer reply Counter.  For a fixed source
position, unaffected baseline entries are removed with multiplicity, and the
remaining values are matched exactly to the affected convolution coordinates.
Candidate coefficients survive only when an exact perfect matching contains
them.  The decoder accepts only singleton tensors that replay every observation.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .completion_fixture import reply_counter


def adaptive_primary_mode(baseline_reply, observed_reply):
    return ("carrier" if reply_counter(baseline_reply) == reply_counter(
        observed_reply) else "zero")


def stride_impulse_entries(position, output_shape, kernel=3, stride=1,
                           padding=1):
    """Return ``(row,tap,y,x)`` entries affected by one source position."""
    qy, qx = (int(position[0]), int(position[1]))
    channels, height, width = (int(value) for value in output_shape)
    entries = []
    for tap in range(int(kernel) * int(kernel)):
        kh, kw = divmod(tap, int(kernel))
        ny = qy + int(padding) - kh
        nx = qx + int(padding) - kw
        if ny % int(stride) or nx % int(stride):
            continue
        y, x = ny // int(stride), nx // int(stride)
        if not (0 <= y < height and 0 <= x < width):
            continue
        entries.extend((row, tap, y, x) for row in range(channels))
    return entries


def stride2_projection_active(position):
    return bool(int(position[0]) % 2 == 0 and int(position[1]) % 2 == 0)


def constant_plane_stride2_masks(height, width):
    masks = []
    for qy, qx in ((1, 1), (0, 1), (1, 0), (0, 0)):
        active = {tap for _row, tap, _y, _x in stride_impulse_entries(
            (qy, qx), (1, int(height) // 2, int(width) // 2), stride=2)}
        masks.append([int(tap in active) for tap in range(9)])
    return np.asarray(masks, dtype=np.int64)


def tau_position(position):
    y, x = int(position[0]), int(position[1])
    if y % 2 == 0 and x % 2 == 0:
        return y + 1, x + 1
    if y % 2 == 1 and x % 2 == 1:
        return y - 1, x - 1
    return y, x


def b5_tau_coupling(height, width):
    pairs = {}
    for y in range(int(height)):
        for x in range(int(width)):
            image = tau_position((y, x))
            if not (0 <= image[0] < int(height)
                    and 0 <= image[1] < int(width)):
                return {"success": False, "reason": "tau leaves the grid"}
            pairs[(y, x)] = image
    bijective = len(set(pairs.values())) == int(height) * int(width)
    involution = all(tau_position(image) == source
                     for source, image in pairs.items())
    center = {
        position: [(y, x) for _row, tap, y, x in stride_impulse_entries(
            position, (1, int(height) // 2, int(width) // 2), stride=2)
                   if tap == 4]
        for position in pairs}
    bottom_right = {
        position: [(y, x) for _row, tap, y, x in stride_impulse_entries(
            position, (1, int(height) // 2, int(width) // 2), stride=2)
                   if tap == 8]
        for position in pairs}
    coupled = all(center[position] == bottom_right[pairs[position]]
                  for position in pairs)
    return {
        "success": bool(bijective and involution and coupled),
        "bijective": bool(bijective),
        "involution": bool(involution),
        "center_bottom_right_coupled": bool(coupled),
        "positions": len(pairs),
    }


@dataclass
class LabelledImpulseObservation:
    member: int
    positions: tuple
    control: int
    baseline: np.ndarray
    observed_counter: tuple
    primary_mode: str = "carrier"
    blocked: bool = False

    @classmethod
    def create(cls, member, positions, control, baseline, observed,
               primary_mode="carrier", blocked=False):
        positions = tuple(sorted((int(y), int(x)) for y, x in positions))
        if not positions:
            raise ValueError("labelled observation has no position hypothesis")
        return cls(
            member=int(member), positions=positions, control=int(control),
            baseline=np.asarray(baseline, dtype=np.int64).copy(),
            observed_counter=reply_counter(observed),
            primary_mode=str(primary_mode), blocked=bool(blocked))


def _perfect_matching(adjacency, slot_count, forced=None):
    owner = [-1] * int(slot_count)
    assignment = [-1] * len(adjacency)
    locked = set()
    if forced is not None:
        variable, slot = forced
        if slot not in adjacency[variable]:
            return None, None
        owner[int(slot)] = int(variable)
        assignment[int(variable)] = int(slot)
        locked.add(int(variable))

    def augment(variable, seen):
        for slot in adjacency[variable]:
            if slot in seen:
                continue
            seen.add(slot)
            previous = owner[slot]
            if previous < 0 or (previous != variable
                                and previous not in locked
                                and augment(previous, seen)):
                owner[slot] = variable
                assignment[variable] = slot
                return True
        return False

    for variable in sorted(range(len(adjacency)), key=lambda index: len(
            adjacency[index])):
        if assignment[variable] >= 0:
            continue
        if not adjacency[variable] or not augment(variable, set()):
            return None, None
    return assignment, owner


def _strongly_connected_components(node_count, edges):
    """Iterative Tarjan components for a small directed graph."""
    index = [-1] * node_count
    lowlink = [0] * node_count
    on_stack = [False] * node_count
    component = [-1] * node_count
    stack = []
    counter = 0
    components = 0
    for root in range(node_count):
        if index[root] >= 0:
            continue
        work = [(root, 0)]
        index[root] = lowlink[root] = counter
        counter += 1
        stack.append(root)
        on_stack[root] = True
        while work:
            node, edge_index = work[-1]
            if edge_index < len(edges[node]):
                work[-1] = (node, edge_index + 1)
                successor = edges[node][edge_index]
                if index[successor] < 0:
                    index[successor] = lowlink[successor] = counter
                    counter += 1
                    stack.append(successor)
                    on_stack[successor] = True
                    work.append((successor, 0))
                elif on_stack[successor]:
                    lowlink[node] = min(lowlink[node], index[successor])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index[node]:
                while True:
                    member = stack.pop()
                    on_stack[member] = False
                    component[member] = components
                    if member == node:
                        break
                components += 1
    return component


def perfect_matching_edge_support(adjacency, slot_count):
    """Edges that lie in at least one perfect matching, or None.

    With one perfect matching M, orient matched edges slot -> variable and
    the other edges variable -> slot.  A non-matching edge lies in another
    perfect matching exactly when it closes an M-alternating cycle, that is,
    when both endpoints are in one strongly connected component.
    """
    variable_count = len(adjacency)
    if variable_count != int(slot_count):
        return None
    assignment, owner = _perfect_matching(adjacency, slot_count)
    if assignment is None:
        return None
    edges = [[] for _ in range(variable_count + int(slot_count))]
    for variable, slots in enumerate(adjacency):
        for slot in slots:
            if assignment[variable] != slot:
                edges[variable].append(variable_count + int(slot))
    for slot, variable in enumerate(owner):
        edges[variable_count + slot].append(int(variable))
    component = _strongly_connected_components(len(edges), edges)
    return {
        (variable, slot)
        for variable, slots in enumerate(adjacency)
        for slot in slots
        if (assignment[variable] == slot
            or component[variable] == component[variable_count + slot])
    }


def observed_minus_baseline(baseline, observed_counter):
    """Signed Counter difference, with zero entries removed."""
    difference = Counter(dict(observed_counter))
    difference.subtract(Counter(
        np.asarray(baseline, dtype=np.int64).reshape(-1).tolist()))
    return {int(value): int(count) for value, count in difference.items()
            if count}


def exact_position_support(baseline, observed_counter, position, control,
                           candidate_sets, kernel=3, stride=1, padding=1,
                           difference_counter=None):
    """Candidate support under one fixed source-position hypothesis.

    ``difference_counter`` is observed minus baseline over the whole reply
    (signed, zero entries dropped).  The residual at a position is that
    difference plus the baseline values of the affected coordinates.
    """
    baseline = np.asarray(baseline, dtype=np.int64)
    entries = stride_impulse_entries(
        position, baseline.shape, kernel=kernel, stride=stride,
        padding=padding)
    if difference_counter is None:
        difference_counter = observed_minus_baseline(
            baseline, observed_counter)
    residual = Counter(difference_counter)
    residual.update(int(baseline[row, y, x]) for row, _tap, y, x in entries)
    if any(count < 0 for count in residual.values()):
        return None
    values = []
    for value, count in sorted(residual.items()):
        values.extend([int(value)] * int(count))
    if len(values) != len(entries):
        return None
    value_array = np.asarray(values, dtype=np.int64)
    control = int(control)
    adjacency = []
    coefficient_by_slot = []
    for row, tap, y, x in entries:
        allowed = candidate_sets[(int(row), int(tap))]
        delta = value_array - int(baseline[row, y, x])
        divisible = (delta % control) == 0
        coefficients = delta // control
        if allowed:
            allowed_array = np.fromiter(allowed, dtype=np.int64,
                                        count=len(allowed))
            inside = np.isin(coefficients, allowed_array)
        else:
            inside = np.zeros(value_array.size, dtype=bool)
        slots = np.flatnonzero(divisible & inside).tolist()
        adjacency.append([int(slot) for slot in slots])
        coefficient_by_slot.append({
            int(slot): int(coefficients[slot]) for slot in slots})
    supported_edges = perfect_matching_edge_support(adjacency, len(values))
    if supported_edges is None:
        return None
    support = defaultdict(set)
    for variable, slot in supported_edges:
        row, tap, _y, _x = entries[variable]
        support[(int(row), int(tap))].add(coefficient_by_slot[variable][slot])
    return support


def replay_labelled_observation(tensor, observation, kernel=3, stride=1,
                                padding=1):
    tensor = np.asarray(tensor, dtype=np.int64)
    for position in observation.positions:
        predicted = observation.baseline.copy()
        for row, tap, y, x in stride_impulse_entries(
                position, predicted.shape, kernel=kernel, stride=stride,
                padding=padding):
            predicted[row, y, x] += int(observation.control) * int(
                tensor[row, tap])
        if reply_counter(predicted) == observation.observed_counter:
            return True
    return False


def solve_labelled_member(observations, output_channels, coefficient_values,
                          kernel=3, stride=1, padding=1):
    """Propagate exact position hypotheses; accept only a singleton tensor."""
    candidate_sets = {
        (row, tap): set(int(value) for value in coefficient_values)
        for row in range(int(output_channels))
        for tap in range(int(kernel) * int(kernel))
    }
    retained_positions = []
    usable = [observation for observation in observations
              if not observation.blocked]
    if not usable:
        return {
            "success": False, "reason": "no unblocked observation",
            "candidate_sets": candidate_sets,
            "retained_positions": [],
        }
    # Candidate sets only shrink, and a later call holds a superset of the
    # earlier observations, so a position without exact support stays without
    # support.  Each observation keeps its surviving positions and its signed
    # reply difference across calls.
    for observation in usable:
        if getattr(observation, "_difference", None) is None:
            observation._difference = observed_minus_baseline(
                observation.baseline, observation.observed_counter)
        if getattr(observation, "_alive", None) is None:
            observation._alive = list(observation.positions)
    alive = {index: list(observation._alive)
             for index, observation in enumerate(usable)}
    differences = {index: observation._difference
                   for index, observation in enumerate(usable)}
    changed = True
    while changed:
        changed = False
        retained_positions = []
        for observation_index, observation in enumerate(usable):
            supports = []
            positions = []
            for position in alive[observation_index]:
                support = exact_position_support(
                    observation.baseline, observation.observed_counter,
                    position, observation.control, candidate_sets,
                    kernel=kernel, stride=stride, padding=padding,
                    difference_counter=differences[observation_index])
                if support is not None:
                    supports.append(support)
                    positions.append(position)
            alive[observation_index] = list(positions)
            observation._alive = list(positions)
            if not supports:
                return {
                    "success": False,
                    "reason": "observation has no exact position hypothesis",
                    "candidate_sets": candidate_sets,
                    "retained_positions": retained_positions,
                }
            retained_positions.append(tuple(positions))
            for key in candidate_sets:
                supported = set().union(*(support.get(key, set())
                                          for support in supports))
                if not supported:
                    continue
                narrowed = candidate_sets[key].intersection(supported)
                if not narrowed:
                    return {
                        "success": False,
                        "reason": "true-candidate invariant violated",
                        "candidate_sets": candidate_sets,
                        "retained_positions": retained_positions,
                    }
                if narrowed != candidate_sets[key]:
                    candidate_sets[key] = narrowed
                    changed = True
    if not all(len(values) == 1 for values in candidate_sets.values()):
        return {
            "success": False, "reason": "tensor remains non-singleton",
            "candidate_sets": candidate_sets,
            "retained_positions": retained_positions,
        }
    tensor = np.asarray([
        int(next(iter(candidate_sets[(row, tap)])))
        for row in range(int(output_channels))
        for tap in range(int(kernel) * int(kernel))
    ], dtype=np.int64).reshape(int(output_channels), int(kernel) * int(kernel))
    replay = [replay_labelled_observation(
        tensor, observation, kernel=kernel, stride=stride, padding=padding)
        for observation in usable]
    return {
        "success": bool(replay and all(replay)),
        "reason": None if replay and all(replay) else "singleton replay failed",
        "tensor": tensor,
        "candidate_sets": candidate_sets,
        "retained_positions": retained_positions,
        "position_pinned": int(sum(len(positions) == 1
                                   for positions in retained_positions)),
        "observations": len(usable),
        "replay_success": bool(replay and all(replay)),
    }


def shortcut_class_assignment(slopes, public_scale):
    """Assign each shortcut row to one source class from aggregate slopes."""
    slopes = np.asarray(slopes, dtype=np.int64)
    assignments = {}
    for row in range(slopes.shape[0]):
        nonzero = np.flatnonzero(slopes[row])
        if nonzero.size == 1 and int(slopes[row, nonzero[0]]) == int(public_scale):
            assignments[int(row)] = int(nonzero[0])
    return assignments


def chain_mark_hypotheses(baseline, observed, rows, scale, control):
    """All identity-shortcut row/position labels matching a full Counter delta."""
    baseline = np.asarray(baseline, dtype=np.int64)
    signature = tuple((value, after - before) for value in sorted(
        set(Counter(baseline.reshape(-1).tolist()))
        | set(Counter(np.asarray(observed, dtype=np.int64).reshape(-1).tolist())))
        for before, after in [(
            Counter(baseline.reshape(-1).tolist()).get(value, 0),
            Counter(np.asarray(observed, dtype=np.int64).reshape(-1).tolist()).get(
                value, 0))]
        if before != after)
    candidates = []
    for row in rows:
        for y in range(baseline.shape[1]):
            for x in range(baseline.shape[2]):
                old = int(baseline[int(row), y, x])
                new = old + int(scale) * int(control)
                predicted = Counter()
                if old != new:
                    predicted[old] -= 1
                    predicted[new] += 1
                predicted_signature = tuple(sorted(
                    (int(value), int(count)) for value, count in
                    predicted.items() if count))
                if predicted_signature == signature:
                    candidates.append((int(row), int(y), int(x)))
    return candidates


def blocked_by_accidental(signature, accidental_signatures):
    return tuple(signature) in {tuple(value) for value in accidental_signatures}
