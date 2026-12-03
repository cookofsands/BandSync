"""Confidence-agnostic one-to-one temporal event matching."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from analysis.models import DetectedEvent, EventMatch


def match_events(
    reference_events: Sequence[DetectedEvent],
    target_events: Sequence[DetectedEvent],
    max_distance_ms: float,
) -> list[EventMatch]:
    """Select a maximum-cardinality, minimum-cost monotonic event alignment.

    A sparse dynamic program keeps only candidate pairs inside the configured window. The chosen
    pairs are one-to-one and preserve event order, preventing high-density passages from producing
    musically impossible crossing matches.
    """
    if not reference_events or not target_events:
        return []

    reference_times = np.asarray([event.time for event in reference_events], dtype=float)
    target_times = np.asarray([event.time for event in target_events], dtype=float)
    window_seconds = max_distance_ms / 1_000.0
    # Fenwick tree states are (matched pair count, total absolute offset, last node id).
    tree: list[tuple[int, float, int]] = [(0, 0.0, -1)] * (len(target_events) + 1)
    nodes: list[tuple[int, int, float, int]] = []

    def better(
        candidate: tuple[int, float, int],
        current: tuple[int, float, int],
    ) -> bool:
        return candidate[0] > current[0] or (
            candidate[0] == current[0] and candidate[1] < current[1]
        )

    def query(length: int) -> tuple[int, float, int]:
        best = (0, 0.0, -1)
        while length > 0:
            if better(tree[length], best):
                best = tree[length]
            length -= length & -length
        return best

    def update(position: int, state: tuple[int, float, int]) -> None:
        while position < len(tree):
            if better(state, tree[position]):
                tree[position] = state
            position += position & -position

    for reference_index, reference_time in enumerate(reference_times):
        left = int(np.searchsorted(target_times, reference_time - window_seconds, side="left"))
        right = int(np.searchsorted(target_times, reference_time + window_seconds, side="right"))
        pending_updates: list[tuple[int, tuple[int, float, int]]] = []
        for target_index in range(left, right):
            offset_seconds = float(target_times[target_index] - reference_time)
            previous = query(target_index)
            node_id = len(nodes)
            nodes.append((reference_index, target_index, offset_seconds, previous[2]))
            state = (previous[0] + 1, previous[1] + abs(offset_seconds), node_id)
            pending_updates.append((target_index + 1, state))
        for position, state in pending_updates:
            update(position, state)

    node_id = query(len(target_events))[2]
    selected: list[EventMatch] = []
    while node_id >= 0:
        reference_index, target_index, offset_seconds, parent_id = nodes[node_id]
        selected.append(
            EventMatch(
                reference_index=reference_index,
                target_index=target_index,
                reference_time=float(reference_times[reference_index]),
                target_time=float(target_times[target_index]),
                offset_ms=offset_seconds * 1_000.0,
            )
        )
        node_id = parent_id
    selected.reverse()
    return selected
