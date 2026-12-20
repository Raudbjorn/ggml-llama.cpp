#!/usr/bin/env python3
"""Replay llama-moe-trace CSV files against MoE expert residency policies.

A hit means the routed expert of a layer was resident on the GPU when the
router selected it. Hit rate bounds the routed decode traffic a policy can
move off the CPU; it does not include kernels, activation transfers,
synchronization or graph compilation.

Per-layer policies use S slots per MoE layer (S = budget x n_expert):
  static           top-S experts per layer from a separate --profile trace
                   (deployable, the static expert pack)
  static-oracle    top-S from the evaluated trace itself; optimistic and not
                   deployable, shown only as a reference
  static-prefill   top-S per session from that session's own prompt routing
  lru              per-layer least recently used
  lfu-decay        per-layer exponentially decayed frequency
  reelect-K        per-layer decayed counts, membership re-elected every K steps

The dynamic policy models the --moe-cache provider: LRU order, and resident
units with more than --hot-uses uses evicted only when every unit is hot. Each
plan fills at most --inserts-per-plan misses (and, with the '# expert_tensors='
lines, at most --queue-mb MiB of experts) and never evicts a unit it hit or
filled; its other misses stay on the CPU. With the trace's '# expert_tensors='
lines, every expert tensor of a layer is its own plan on the pool of its weight
type and expert size, so gate, up and down of one type compete for one pool;
the byte budget holds S experts of every tensor. With --provider sycl (the
default) the pools take it in the order the graph meets them,
min((left - scratch) / expert size, n_expert) slabs each, where scratch is the
device scratch the provider holds back for the largest plan met so far (from the
lines' tensor widths; older lines lack them); with --provider vulkan every pool
sizes itself from the whole budget, as that provider does. Hit and ins/tok are
then weighted by bytes. Without them, one pool of
min(S x n_layers, n_expert) (layer, expert) units with one plan per layer is an
upper bound. Like the provider, a pool below 64 slots is not created.

Sessions ('# session=' lines) are replayed in file order and never
interleaved; cache state carries over between sessions as in a long-running
server. Only decode rows (pos >= 0) are scored. The provider also plans the
prompt: before a session's decode rows, dynamic replays the plans of its prompt
calls (from the '# n_prompt=' line, min(n_batch, n_ubatch) tokens each) of at
most --max-batch tokens and 64 ids, a short prompt, a short last call, or a
last layer that routes only the output row, unscored. A recurring expert in
such a plan rides on its fill; only --provider vulkan counts it as a use.

Usage: simulate.py TRACE [TRACE ...] [--profile PROFILE ...] [--budgets ...]
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import OrderedDict, defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field

Step = list[int]


@dataclass
class Session:
    sid: str
    prefill: dict[int, list[tuple[int, Step]]] = field(default_factory=lambda: defaultdict(list))
    decode: dict[int, list[tuple[int, Step]]] = field(default_factory=lambda: defaultdict(list))
    # prompt tokens per decode call, min(n_batch, n_ubatch) from '# n_prompt='; None when the header is absent
    chunk: int | None = None


@dataclass
class Trace:
    sessions: list[Session]
    n_expert: int | None
    widths: dict[int, int]  # routed experts per row, per layer (expert_used_count may vary by layer)
    arch: str | None = None
    n_layer: int | None = None
    router: str | None = None  # '# router_fingerprint=': which routers numbered the experts
    adapters: str | None = None  # '# adapters=': the LoRA adapters and control vectors applied
    # per MoE layer, its expert tensors as (weight type, bytes per expert), from '# expert_tensors='
    tensors: dict[int, list[tuple[str, int]]] = field(default_factory=dict)
    # per MoE layer, each tensor's (n_in, n_out), where the line carries them
    dims: dict[int, list[tuple[int, int]]] = field(default_factory=dict)


@dataclass
class Result:
    hit: float
    inserts_per_step: float


def parse_traces(paths: list[str]) -> tuple[Trace | None, str | None]:
    """Parse one or more trace files; returns (trace, None) or (None, error)."""
    sessions: list[Session] = []
    n_expert: int | None = None
    widths: dict[int, int] = {}
    arch: str | None = None
    n_layer: int | None = None
    router: str | None = None
    adapters: str | None = None
    tensors: dict[int, list[tuple[str, int]]] = {}
    dims: dict[int, list[tuple[int, int]]] = {}
    for path in paths:
        try:
            with open(path, encoding="utf-8") as f:
                lines = f.read().splitlines()
        except OSError as e:
            return None, f"{path}: {e.strerror}"
        current: Session | None = None
        for lineno, raw in enumerate(lines, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                key, _, value = line[1:].strip().partition("=")
                key = key.strip()
                if key == "session":
                    current = Session(sid=f"{path}:{value.strip()}")
                    sessions.append(current)
                elif key == "kind":
                    # e.g. llama-moe-trace --spec-out: predicted ids, not routed ones
                    return None, f"{path}:{lineno}: a '{value.strip()}' trace holds no routing"
                elif key == "n_expert":
                    try:
                        n = int(value)
                    except ValueError:
                        return None, f"{path}:{lineno}: invalid n_expert '{value}'"
                    if n <= 0 or (n_expert is not None and n != n_expert):
                        return None, f"{path}:{lineno}: n_expert {n} conflicts with {n_expert}"
                    n_expert = n
                elif key == "arch":
                    # traces of different models cannot be combined: their layer ids do not line up
                    a = value.strip()
                    if arch is not None and a != arch:
                        return None, f"{path}:{lineno}: arch {a} conflicts with {arch}"
                    arch = a
                elif key == "router_fingerprint":
                    # checkpoints of the same shapes (a fine-tune) number their experts differently
                    fp = value.strip().lower()
                    if len(fp) != 16 or any(c not in "0123456789abcdef" for c in fp) or int(fp, 16) == 0:
                        return None, f"{path}:{lineno}: invalid router_fingerprint '{value.strip()}'"
                    if router is not None and fp != router:
                        return None, (f"{path}:{lineno}: router fingerprint {fp} conflicts with {router}: "
                                      "traces of different models")
                    router = fp
                elif key == "adapters":
                    # a LoRA adapter or a control vector on the router changes the routing
                    a = value.strip()
                    if adapters is not None and a != adapters:
                        return None, f"{path}:{lineno}: adapters '{a}' conflict with '{adapters}'"
                    adapters = a
                elif key == "n_layer":
                    try:
                        n = int(value)
                    except ValueError:
                        return None, f"{path}:{lineno}: invalid n_layer '{value}'"
                    if n <= 0 or (n_layer is not None and n != n_layer):
                        return None, f"{path}:{lineno}: n_layer {n} conflicts with {n_layer}"
                    n_layer = n
                elif key == "expert_tensors":
                    parsed = parse_expert_tensors(value.strip())
                    if parsed is None:
                        return None, f"{path}:{lineno}: invalid expert_tensors '{value.strip()}'"
                    layer, layout, shapes = parsed
                    if tensors.setdefault(layer, layout) != layout or (shapes and dims.setdefault(layer, shapes) != shapes):
                        return None, f"{path}:{lineno}: layer {layer}: expert tensors conflict with an earlier trace"
                elif key == "n_prompt" and current is not None:
                    chunk = parse_prompt_chunk(line[1:])
                    if chunk is None:
                        return None, f"{path}:{lineno}: invalid prompt sizes '{line[1:].strip()}'"
                    current.chunk = chunk
                continue
            if line.startswith("pos,"):
                continue
            if current is None:
                # traces written before the session header: one session per file
                current = Session(sid=path)
                sessions.append(current)
            fields = line.split(",")
            if len(fields) < 3:
                return None, f"{path}:{lineno}: expected pos,layer,id0,... got '{line}'"
            try:
                pos, layer = int(fields[0]), int(fields[1])
                ids = [int(x) for x in fields[2:]]
            except ValueError:
                return None, f"{path}:{lineno}: non-integer field in '{line}'"
            if layer < 0:
                return None, f"{path}:{lineno}: negative layer {layer}"
            if widths.setdefault(layer, len(ids)) != len(ids):
                return None, f"{path}:{lineno}: layer {layer}: {len(ids)} ids, earlier rows of the layer have {widths[layer]}"
            (current.prefill if pos < 0 else current.decode)[layer].append((pos, ids))
    if not sessions:
        return None, "no trace rows found"
    if n_layer is not None:
        # a row past the declared layers would add a layer, and dynamic pool units, to the replay
        for s in sessions:
            for layer in sorted(set(s.prefill) | set(s.decode)):
                if layer >= n_layer:
                    return None, f"session {s.sid}: layer {layer} is outside n_layer {n_layer}"
    for s in sessions:
        for rows in s.prefill.values():
            rows.sort(key=lambda r: -r[0])  # pos = -(p + 1): prompt order
        for rows in s.decode.values():
            rows.sort(key=lambda r: r[0])
    return Trace(sessions=sessions, n_expert=n_expert, widths=widths, arch=arch, n_layer=n_layer, router=router,
                 adapters=adapters, tensors=tensors, dims=dims), None


def parse_prompt_chunk(text: str) -> int | None:
    """'n_prompt=N ... n_batch=B n_ubatch=U' as llama-moe-trace writes it: the tokens of each prompt
    decode call, min(B, U) (one ubatch per call), or None if malformed."""
    sizes: dict[str, int] = {}
    for item in text.split():
        name, sep, value = item.partition("=")
        if sep and name in ("n_batch", "n_ubatch"):
            try:
                sizes[name] = int(value)
            except ValueError:
                return None
    if len(sizes) != 2 or min(sizes.values()) <= 0:
        return None
    return min(sizes.values())


def parse_expert_tensors(value: str) -> tuple[int, list[tuple[str, int]], list[tuple[int, int]]] | None:
    """'LAYER:TYPE/BYTES/N_IN/N_OUT,...' as llama-moe-trace writes it, or the 'LAYER:TYPE/BYTES,...'
    of older traces: (layer, [(type, bytes)], [(n_in, n_out)], empty without the widths), or None
    if malformed."""
    layer_text, sep, rest = value.partition(":")
    if not sep or not rest:
        return None
    try:
        layer = int(layer_text)
    except ValueError:
        return None
    layout: list[tuple[str, int]] = []
    shapes: list[tuple[int, int]] = []
    for item in rest.split(","):
        ty, *fields = item.split("/")
        try:
            numbers = [int(x) for x in fields]
        except ValueError:
            return None
        if not ty or len(numbers) not in (1, 3) or min(numbers) <= 0:
            return None
        layout.append((ty, numbers[0]))
        if len(numbers) == 3:
            shapes.append((numbers[1], numbers[2]))
    if shapes and len(shapes) != len(layout):
        return None  # every entry of a line has the widths, or none
    return (layer, layout, shapes) if layer >= 0 else None


def validate_ids(trace: Trace, n_expert: int) -> str | None:
    for s in trace.sessions:
        for part in (s.prefill, s.decode):
            for layer, rows in part.items():
                for pos, ids in rows:
                    for e in ids:
                        if e < 0 or e >= n_expert:
                            return f"session {s.sid}: layer {layer} pos {pos}: expert id {e} outside [0, {n_expert})"
    return None


def decode_steps(trace: Trace) -> dict[int, list[Step]]:
    """Per-layer decode steps, sessions concatenated in file order."""
    out: dict[int, list[Step]] = defaultdict(list)
    for s in trace.sessions:
        for layer, rows in s.decode.items():
            out[layer].extend(ids for _, ids in rows)
    return out


def session_decode_events(s: Session) -> list[list[tuple[int, Step]]]:
    by_pos: dict[int, list[tuple[int, Step]]] = defaultdict(list)
    for layer in sorted(s.decode):
        for pos, ids in s.decode[layer]:
            by_pos[pos].append((layer, ids))
    return [by_pos[p] for p in sorted(by_pos)]


def decode_events(trace: Trace) -> list[list[tuple[int, Step]]]:
    """Decode steps in file order across layers: per session, per position, (layer, ids)
    for every layer routed there. A session whose layers hold different row counts stays
    aligned by position, unlike the per-layer lists of decode_steps."""
    return [step for s in trace.sessions for step in session_decode_events(s)]


def prompt_plans(s: Session, widths: dict[int, int], layers: set[int], max_batch: int) -> list[list[tuple[int, Step]]]:
    """The provider plans of a session's prompt, one step per prompt decode call of the trace
    (s.chunk tokens), each layer of `layers` that routed rows in it one plan, in layer order, with
    the ids of its rows in prompt order. The last layer of many models routes only the output
    row. A plan of more than max_batch tokens or PROVIDER_PLAN_ROWS_MAX ids bypasses the
    provider and is left out."""
    if s.chunk is None:
        return []
    calls: dict[int, dict[int, list[Step]]] = defaultdict(lambda: defaultdict(list))
    for layer, rows in s.prefill.items():
        if layer in layers:
            for pos, ids in rows:
                calls[(-pos - 1) // s.chunk][layer].append(ids)
    out: list[list[tuple[int, Step]]] = []
    for c in sorted(calls):
        step = [(layer, [e for ids in rows for e in ids]) for layer, rows in sorted(calls[c].items())
                if len(rows) <= max_batch and len(rows) * widths[layer] <= PROVIDER_PLAN_ROWS_MAX]
        if step:
            out.append(step)
    return out


def dynamic_events(trace: Trace, layers: set[int], max_batch: int) -> tuple[list[list[tuple[int, Step]]], list[bool]]:
    """Per session in file order, its prompt plans (prompt_plans) and then its decode events;
    the second list marks the decode events, the ones that are scored."""
    events: list[list[tuple[int, Step]]] = []
    scored: list[bool] = []
    for s in trace.sessions:
        warm = prompt_plans(s, trace.widths, layers, max_batch)
        decode = session_decode_events(s)
        events += warm + decode
        scored += [False] * len(warm) + [True] * len(decode)
    return events, scored


def prompt_steps(s: Session) -> dict[int, list[Step]]:
    """Per-layer prompt steps of one session, in prompt order."""
    return {layer: [ids for _, ids in rows] for layer, rows in s.prefill.items()}


def top_by_freq(steps_by_layer: dict[int, list[Step]], slots: int) -> dict[int, set[int]]:
    resident: dict[int, set[int]] = {}
    for layer, steps in steps_by_layer.items():
        freq: dict[int, int] = defaultdict(int)
        for ids in steps:
            for e in ids:
                freq[e] += 1
        # ties break on the lower expert id, like the C++ profile loader
        ranked = sorted(freq, key=lambda e: (-freq[e], e))
        resident[layer] = set(ranked[:slots])
    return resident


def static_counts(decode: dict[int, list[Step]], resident: dict[int, set[int]]) -> tuple[int, int]:
    hits = total = 0
    for layer, steps in decode.items():
        r = resident.get(layer, set())
        for ids in steps:
            for e in ids:
                hits += e in r
                total += 1
    return hits, total


def sim_static(decode: dict[int, list[Step]], resident: dict[int, set[int]]) -> Result:
    hits, total = static_counts(decode, resident)
    return Result(hits / max(total, 1), 0.0)


def sim_static_prefill(trace: Trace, slots: int) -> Result | None:
    """Per session, top-S from its own prompt, scored on its own decode rows: the pooled prompts
    would choose from later sessions. A session without prompt rows has no residents. None when
    no session has prompt rows."""
    if not any(s.prefill for s in trace.sessions):
        return None
    hits = total = 0
    for s in trace.sessions:
        decode = {layer: [ids for _, ids in rows] for layer, rows in s.decode.items()}
        h, t = static_counts(decode, top_by_freq(prompt_steps(s), slots))
        hits += h
        total += t
    return Result(hits / max(total, 1), 0.0)


def sim_lru(decode: dict[int, list[Step]], slots: int, n_steps: int) -> Result:
    hits = total = inserts = 0
    for steps in decode.values():
        cache: OrderedDict[int, None] = OrderedDict()
        for ids in steps:
            for e in ids:
                total += 1
                if e in cache:
                    hits += 1
                    cache.move_to_end(e)
                    continue
                if len(cache) >= slots:
                    cache.popitem(last=False)
                cache[e] = None
                inserts += 1
    return Result(hits / max(total, 1), inserts / max(n_steps, 1))


def sim_lfu_decay(events: list[list[tuple[int, Step]]], slots: int, alpha: float = 0.95) -> Result:
    """Per-layer decayed frequency, decayed once per decode event of the model, also the events
    where the layer has no row."""
    hits = total = inserts = 0
    scores: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    caches: dict[int, set[int]] = defaultdict(set)
    last: dict[int, int] = {}
    for i, step in enumerate(events):
        for layer, ids in step:
            score, cache = scores[layer], caches[layer]
            decay = alpha ** (i - last.get(layer, i - 1))
            last[layer] = i
            for k in score:
                score[k] *= decay
            for e in ids:
                total += 1
                score[e] += 1.0
                if e in cache:
                    hits += 1
                elif len(cache) < slots:
                    cache.add(e)
                    inserts += 1
                else:
                    victim = min(cache, key=lambda k: (score[k], k))
                    if score[e] >= score[victim]:
                        cache.discard(victim)
                        cache.add(e)
                        inserts += 1
    return Result(hits / max(total, 1), inserts / max(len(events), 1))


def sim_reelect(trace: Trace, slots: int, interval: int, n_steps: int, alpha: float = 0.98) -> Result:
    """Per-layer decayed counts re-elected every `interval` decode events. Sessions run in file
    order: each session's prompt routing joins the counts, and re-elects, when it is reached.
    The clock counts every decode event of the model, also those where a layer has no row."""
    hits = total = inserts = 0
    layers = sorted({layer for s in trace.sessions for layer in s.decode})
    score: dict[int, dict[int, float]] = {layer: defaultdict(float) for layer in layers}
    cache: dict[int, set[int]] = {layer: set() for layer in layers}

    def elect(layer: int) -> set[int]:
        sc = score[layer]
        return set(sorted(sc, key=lambda k: (-sc[k], k))[:slots])

    step = 0
    for i, s in enumerate(trace.sessions):
        for layer in layers:
            prompt = s.prefill.get(layer, [])
            for _, ids in prompt:
                for e in ids:
                    score[layer][e] += 1.0
            if i == 0 or prompt:
                new = elect(layer)
                if i > 0:
                    inserts += len(new - cache[layer])
                cache[layer] = new
        by_pos: dict[int, list[tuple[int, Step]]] = defaultdict(list)
        for layer in layers:
            for pos, ids in s.decode.get(layer, []):
                by_pos[pos].append((layer, ids))
        for pos in sorted(by_pos):
            for layer, ids in by_pos[pos]:
                for e in ids:
                    hits += e in cache[layer]
                    total += 1
                    score[layer][e] += 1.0
            if step % interval == interval - 1:
                for layer in layers:
                    for k in score[layer]:
                        score[layer][k] *= alpha
                    new = elect(layer)
                    inserts += len(new - cache[layer])
                    cache[layer] = new
            step += 1
    return Result(hits / max(total, 1), inserts / max(n_steps, 1))


PROVIDER_INSERTS_PER_PLAN = 8  # GGML_CUDA_MOE_CACHE_INSERTS default, ggml-moe-cache-common.h
PROVIDER_QUEUE_MB = 512        # GGML_CUDA_MOE_CACHE_QUEUE_MB default: a plan fills at most this many MiB
PROVIDER_POOL_SLOTS_MIN = 64   # moe_cache_pool_slots_min, ggml-moe-cache-common.h: a smaller pool is not created
PROVIDER_MAX_BATCH = 8         # moe_cache_batch_max, ggml-moe-cache-common.h: a plan of more tokens bypasses the cache
PROVIDER_PLAN_ROWS_MAX = 64    # moe_cache_node_rows_max and the CPU's MOE_CACHE_MAX_TOPK: ids (tokens x experts) per plan
Q8_1_BLOCK = (32, 36)          # QK8_1 values in a block_q8_1 of 36 bytes: the SYCL provider's activations


def plan(uses: OrderedDict[Hashable, int], units: int, keys: Iterable[Hashable], hot_uses: int,
         inserts_per_plan: int, fill_uses: bool = False) -> tuple[int, int]:
    """One provider plan on one pool (uses: LRU order, head = oldest): it fills at most
    inserts_per_plan of the misses it counted before filling, and it cannot evict a unit it
    already hit or filled (the provider pins those); its other misses run on the CPU and are
    not inserted, including a unit an earlier fill of the plan evicted. A key that recurs
    after its fill in the plan (tokens of a prompt plan routing one expert) is served from
    the fill. The SYCL provider counts no use for it and moves its fills to the LRU tail
    after the plan's hits; the Vulkan provider, whose host-mapped slabs make the fill valid
    at once, counts the use and promotes the fill at once (fill_uses). A plan of more than
    PROVIDER_PLAN_ROWS_MAX ids is refused before it touches the pool: no hit, no insert.
    Returns (hits, inserts)."""
    keys = list(keys)
    if len(keys) > PROVIDER_PLAN_ROWS_MAX:
        return 0, 0
    budget = min(inserts_per_plan, sum(key not in uses for key in keys))
    hits = inserts = fills = 0
    pinned: set[Hashable] = set()
    filled: dict[Hashable, None] = {}  # in fill order
    for key in keys:
        if key in filled and not fill_uses:
            hits += 1
            continue
        if key in uses:
            hits += 1
            uses[key] += 1
            uses.move_to_end(key)
            pinned.add(key)
            continue
        if units <= 0 or fills >= budget:
            continue
        fills += 1  # the provider spends the budget before it looks for a victim
        if len(uses) >= units:
            victim = next((k for k, u in uses.items() if u <= hot_uses and k not in pinned), None)
            if victim is None:
                victim = next((k for k in uses if k not in pinned), None)
            if victim is None:
                continue  # every unit is pinned by this plan
            del uses[victim]
        uses[key] = 0
        pinned.add(key)
        filled[key] = None
        inserts += 1
    if not fill_uses:
        for key in filled:
            uses.move_to_end(key)
    return hits, inserts


def sim_dynamic(events: list[list[tuple[int, Step]]], units: int, hot_uses: int,
                inserts_per_plan: int = PROVIDER_INSERTS_PER_PLAN, scored: list[bool] | None = None,
                fill_uses: bool = False) -> Result:
    """Global LRU pool over (layer, expert) units with the provider's rules, replayed in
    the order of decode_events (or dynamic_events), one plan per (step, layer). Only the
    steps that `scored` marks (default: all) count in hit and ins/tok. An upper bound when a
    layer's expert tensors share a pool: see sim_dynamic_tensors."""
    hits = total = inserts = n_scored = 0
    uses: OrderedDict[Hashable, int] = OrderedDict()
    for k, step in enumerate(events):
        score = scored is None or scored[k]
        n_scored += score
        for layer, ids in step:
            h, i = plan(uses, units, [(layer, e) for e in ids], hot_uses, inserts_per_plan, fill_uses)
            if score:
                hits += h
                inserts += i
                total += len(ids)
    return Result(hits / max(total, 1), inserts / max(n_scored, 1))


def sycl_scratch_bytes(n_in: int, n_out: int) -> int:
    """The SYCL provider's device scratch for a plan of this shape (sycl_moe_scratch_bytes,
    ggml-sycl/moe-cache.cpp): f32 output rows and q8_1 activations for PROVIDER_PLAN_ROWS_MAX ids."""
    return PROVIDER_PLAN_ROWS_MAX * (n_out * 4 + -(-n_in // Q8_1_BLOCK[0]) * Q8_1_BLOCK[1])


def dynamic_pools(tensors: dict[int, list[tuple[str, int]]], layers: Iterable[int], slots: int,
                  n_expert: int, min_slots: int | None = None, shared: bool = True,
                  scratch: dict[int, list[int]] | None = None,
                  events: Iterable[list[tuple[int, Step]]] | None = None) -> dict[tuple[str, int], int]:
    """Slabs of each provider pool, one per weight type and expert size; the byte budget holds S
    experts of every expert tensor of `layers`. shared (the SYCL provider, ggml-sycl/moe-cache.cpp):
    the pools take that budget in the order the provider creates them, at the first plan it accepts
    (the replayed events, prompt plans included; without them, layer order), then tensor order,
    each min((left - scratch) / expert size, n_expert) slabs, where scratch (bytes per layer and
    tensor) is held back as the largest of the accepted plans met so far, the pool's own included.
    A pool no accepted plan meets is not created (0 slabs). Not shared (the Vulkan provider,
    ggml-vulkan-moe-cache.cpp): every pool sizes itself from the whole budget. A pool below
    min_slots is not created: its tensors stay on the CPU and the budget passes on."""
    floor = PROVIDER_POOL_SLOTS_MIN if min_slots is None else min_slots
    layers = list(layers)
    left = sum(slots * t[1] for layer in layers for t in tensors[layer])
    # a plan of more than PROVIDER_PLAN_ROWS_MAX ids is refused before its pool is created
    met = sorted(layers) if events is None else list(dict.fromkeys(
        layer for step in events for layer, ids in step if len(ids) <= PROVIDER_PLAN_ROWS_MAX))
    order: list[tuple[str, int]] = []
    reserved: dict[tuple[str, int], int] = {}  # the scratch held back when the pool is created
    held = 0
    for layer in met:
        for i, t in enumerate(tensors[layer]):
            if shared and scratch:
                held = max(held, scratch[layer][i])
            if t not in order:
                order.append(t)
                reserved[t] = held
    pools: dict[tuple[str, int], int] = {}
    for t in order:
        n = min(max(left - reserved[t], 0) // t[1], n_expert)
        pools[t] = n if n >= floor else 0
        left -= pools[t] * t[1] if shared else 0
    for layer in layers:  # a pool no accepted plan meets is never created: no slabs
        for t in tensors[layer]:
            pools.setdefault(t, 0)
    return pools


def sim_dynamic_tensors(events: list[list[tuple[int, Step]]], tensors: dict[int, list[tuple[str, int]]],
                        pools: dict[tuple[str, int], int], hot_uses: int,
                        inserts_per_plan: int = PROVIDER_INSERTS_PER_PLAN, scored: list[bool] | None = None,
                        fill_uses: bool = False, queue_mb: int = PROVIDER_QUEUE_MB) -> Result:
    """The provider's keys: an entry per (expert tensor, expert), and a plan per MUL_MAT_ID,
    so each expert tensor of a layer is its own plan on the pool of its type and size, in
    the trace's tensor order. A plan fills at most min(inserts_per_plan, queue bytes / expert
    size) experts, as both providers do. Hits are the fraction of routed expert bytes served from the
    pools; inserts are counted in (layer, expert) units of all the layer's tensors. Only the
    steps that `scored` marks (default: all) count."""
    hit_bytes = total_bytes = n_scored = 0
    inserted = 0.0
    state: dict[tuple[str, int], OrderedDict[Hashable, int]] = {t: OrderedDict() for t in pools}
    for k, step in enumerate(events):
        score = scored is None or scored[k]
        n_scored += score
        for layer, ids in step:
            layer_bytes = sum(nbytes for _, nbytes in tensors[layer])
            for ti, t in enumerate(tensors[layer]):
                fills = min(inserts_per_plan, (queue_mb << 20) // t[1])
                h, i = plan(state[t], pools[t], [(layer, ti, e) for e in ids], hot_uses, fills, fill_uses)
                if score:
                    hit_bytes += h * t[1]
                    total_bytes += len(ids) * t[1]
                    inserted += i * t[1] / layer_bytes
    return Result(hit_bytes / max(total_bytes, 1), inserted / max(n_scored, 1))


def skew_lines(decode: dict[int, list[Step]]) -> list[str]:
    freq: dict[tuple[int, int], int] = defaultdict(int)
    for layer, steps in decode.items():
        for ids in steps:
            for e in ids:
                freq[(layer, e)] += 1
    ranked = sorted(freq.values(), reverse=True)
    total = sum(ranked)
    if total == 0:
        return []
    out = []
    for frac in (0.1, 0.25, 0.5):
        k = max(1, int(len(ranked) * frac))
        out.append(f"top {frac:>4.0%} of observed (layer, expert) pairs carry {sum(ranked[:k]) / total:.1%} of decode routing")
    return out


def parse_budgets(text: str) -> tuple[list[float], str | None]:
    try:
        values = [float(x) for x in text.split(",") if x.strip()]
    except ValueError:
        return [], f"invalid --budgets '{text}'"
    if not values or any(not (0.0 < v <= 1.0) or math.isnan(v) for v in values):
        return [], f"--budgets must be fractions in (0, 1], got '{text}'"
    return values, None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", nargs="+", help="trace(s) to evaluate")
    ap.add_argument("--profile", nargs="+", default=[], help="separate trace(s) that select the static pack")
    ap.add_argument("--n-expert", type=int, default=None, help="experts per layer when traces lack '# n_expert='")
    ap.add_argument("--budgets", default="0.0625,0.125,0.25,0.5", help="slots per layer as a fraction of n_expert")
    ap.add_argument("--reelect", type=int, default=32, help="re-election interval in decode steps")
    ap.add_argument("--hot-uses", type=int, default=4, help="dynamic policy hot threshold (GGML_CUDA_MOE_CACHE_HOT_USES)")
    ap.add_argument("--provider", choices=("sycl", "vulkan"), default="sycl",
                    help="dynamic policy: the --moe-cache provider whose pool budget to model (default: sycl)")
    ap.add_argument("--inserts-per-plan", type=int, default=PROVIDER_INSERTS_PER_PLAN,
                    help="dynamic policy fills per layer per step, 1..1024 (GGML_CUDA_MOE_CACHE_INSERTS)")
    ap.add_argument("--queue-mb", type=int, default=PROVIDER_QUEUE_MB,
                    help="dynamic policy: MiB of experts a plan fills at most, 1..1048576 "
                    "(GGML_CUDA_MOE_CACHE_QUEUE_MB); needs the '# expert_tensors=' lines")
    ap.add_argument("--max-batch", type=int, default=PROVIDER_MAX_BATCH,
                    help=f"dynamic policy: tokens of the largest plan the provider takes, 1..{PROVIDER_MAX_BATCH} "
                    "(GGML_CUDA_MOE_CACHE_MAX_BATCH); prompt plans up to it warm the pools")
    ap.add_argument("--slab-mb", type=float, default=None,
                    help="MiB per (layer, expert) gate+up+down; enables the assumed cost columns")
    ap.add_argument("--ram-gbs", type=float, default=None, help="assumed host read bandwidth, GB/s")
    ap.add_argument("--link-gbs", type=float, default=None, help="assumed host-to-device bandwidth, GB/s")
    args = ap.parse_args(argv)

    budgets, err = parse_budgets(args.budgets)
    if err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    if args.reelect <= 0:
        print("error: --reelect must be positive", file=sys.stderr)
        return 2
    if args.hot_uses < 0:
        print("error: --hot-uses must be >= 0", file=sys.stderr)
        return 2
    if not 1 <= args.inserts_per_plan <= 1024:
        print("error: --inserts-per-plan must be in 1..1024", file=sys.stderr)
        return 2
    if not 1 <= args.queue_mb <= 1024 * 1024:
        print("error: --queue-mb must be in 1..1048576", file=sys.stderr)
        return 2
    if not 1 <= args.max_batch <= PROVIDER_MAX_BATCH:
        print(f"error: --max-batch must be in 1..{PROVIDER_MAX_BATCH}", file=sys.stderr)
        return 2
    cost_args = (args.slab_mb, args.ram_gbs, args.link_gbs)
    if any(v is not None for v in cost_args) and not all(v is not None and v > 0 for v in cost_args):
        print("error: --slab-mb, --ram-gbs and --link-gbs must all be given and positive", file=sys.stderr)
        return 2

    trace, err = parse_traces(args.trace)
    if trace is None:
        print(f"error: {err}", file=sys.stderr)
        return 2
    if args.n_expert is not None and trace.n_expert is not None and args.n_expert != trace.n_expert:
        print(f"error: --n-expert {args.n_expert} conflicts with the trace's n_expert {trace.n_expert}", file=sys.stderr)
        return 2
    n_expert = args.n_expert if args.n_expert is not None else trace.n_expert
    if n_expert is None or n_expert <= 0:
        print("error: the trace has no '# n_expert=' line; pass --n-expert", file=sys.stderr)
        return 2
    err = validate_ids(trace, n_expert)
    if err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    profile: Trace | None = None
    if args.profile:
        profile, err = parse_traces(args.profile)
        if profile is None:
            print(f"error: profile: {err}", file=sys.stderr)
            return 2
        if profile.n_expert is not None and profile.n_expert != n_expert:
            print(f"error: profile n_expert {profile.n_expert} differs from {n_expert}", file=sys.stderr)
            return 2
        for what, ours, theirs in (("arch", trace.arch, profile.arch), ("n_layer", trace.n_layer, profile.n_layer),
                                   ("router fingerprint", trace.router, profile.router),
                                   ("adapters", trace.adapters, profile.adapters)):
            if ours is not None and theirs is not None and ours != theirs:
                print(f"error: profile {what} {theirs} differs from the trace's {ours}", file=sys.stderr)
                return 2
        err = validate_ids(profile, n_expert)
        if err:
            print(f"error: profile: {err}", file=sys.stderr)
            return 2
        # packs are chosen from decode routing, like the model's profile loader
        if not decode_steps(profile):
            print("error: profile: no decode rows (pos >= 0) to choose a static pack from", file=sys.stderr)
            return 2

    decode = decode_steps(trace)
    events = decode_events(trace)
    if not decode:
        print("error: no decode rows (pos >= 0) in the evaluated trace", file=sys.stderr)
        return 2
    missing = sorted(set(decode) - set(trace.tensors))
    if trace.tensors and missing:
        print(f"error: layer {missing[0]} routes experts but has no '# expert_tensors=' line", file=sys.stderr)
        return 2

    lo, hi = min(trace.widths.values()), max(trace.widths.values())
    active = str(lo) if lo == hi else f"{lo}-{hi}"
    print(f"trace: {len(trace.sessions)} session(s), {len(decode)} MoE layers, {n_expert} experts, "
          f"{active} active/token, {len(events)} decode steps")
    for line in skew_lines(decode):
        print(line)
    print()

    with_cost = args.slab_mb is not None
    if with_cost:
        # A decimal GB/s is one MB per millisecond; --slab-mb is in binary MiB.
        slab_mb = args.slab_mb * (1024**2 / 1_000_000)
        read_ms = slab_mb / args.ram_gbs
        upload_ms = slab_mb / args.link_gbs
    # routed expert reads per decode step, from the rows themselves: a layer may route on fewer steps
    reads_per_step = sum(len(ids) for step in events for _, ids in step) / len(events)
    # the provider also plans the prompt calls of at most max_batch tokens: they warm the pools unscored
    dyn_events, dyn_scored = dynamic_events(trace, set(decode), args.max_batch)
    # the SYCL provider holds its device scratch back from the pools; its size needs every layer's widths
    scratch = ({layer: [sycl_scratch_bytes(n_in, n_out) for n_in, n_out in trace.dims[layer]] for layer in decode}
               if args.provider == "sycl" and all(layer in trace.dims for layer in decode) else None)
    fill_uses = args.provider == "vulkan"

    hdr = f"{'budget':>7} {'slots':>5} | {'policy':>14} {'hit':>7} {'ins/tok':>8}"
    if with_cost:
        hdr += f" {'miss-ms*':>9} {'up-ms*':>7}"
    print(hdr)
    print("-" * len(hdr))
    for frac in budgets:
        slots = max(1, int(n_expert * frac))
        rows: list[tuple[str, Result | None]] = []
        if profile is not None:
            rows.append(("static", sim_static(decode, top_by_freq(decode_steps(profile), slots))))
        rows.append(("static-oracle", sim_static(decode, top_by_freq(decode, slots))))
        rows.append(("static-prefill", sim_static_prefill(trace, slots)))
        # rates per decode event: a layer may route on fewer steps than the model decodes
        rows.append(("lru", sim_lru(decode, slots, len(events))))
        rows.append(("lfu-decay", sim_lfu_decay(events, slots)))
        rows.append((f"reelect-{args.reelect}", sim_reelect(trace, slots, args.reelect, len(events))))
        # the provider shares one pool per expert size and weight type across all layers and caps
        # it at the creating tensor's n_expert slabs (moe-cache.cpp), whatever the budget
        if trace.tensors:
            pools = dynamic_pools(trace.tensors, decode, slots, n_expert, PROVIDER_POOL_SLOTS_MIN,
                                  shared=args.provider == "sycl", scratch=scratch, events=dyn_events)
            rows.append(("dynamic", sim_dynamic_tensors(dyn_events, trace.tensors, pools, args.hot_uses,
                                                        args.inserts_per_plan, dyn_scored, fill_uses, args.queue_mb)))
        else:
            units = min(slots * len(decode), n_expert)
            units = units if units >= PROVIDER_POOL_SLOTS_MIN else 0
            rows.append(("dynamic", sim_dynamic(dyn_events, units, args.hot_uses, args.inserts_per_plan,
                                                dyn_scored, fill_uses)))
        for name, res in rows:
            if res is None:
                print(f"{frac:>7.4f} {slots:>5} | {name:>14} {'n/a':>7}")
                continue
            line = f"{frac:>7.4f} {slots:>5} | {name:>14} {res.hit:>7.1%} {res.inserts_per_step:>8.2f}"
            if with_cost:
                miss_ms = reads_per_step * (1.0 - res.hit) * read_ms
                up_ms = res.inserts_per_step * upload_ms
                line += f" {miss_ms:>9.2f} {up_ms:>7.2f}"
            print(line)
        print()
    if with_cost:
        print("* assumed cost model from --slab-mb/--ram-gbs/--link-gbs; excludes kernels, "
              "activation transfers, synchronization and compilation")
    print("static-oracle selects residents from the scored trace itself and is optimistic")
    if trace.tensors:
        budget = ("SYCL provider: the pools share one byte budget in the order of the first plan each accepts, "
                  "less the largest device scratch met so far" if args.provider == "sycl"
                  else "Vulkan provider: every pool sizes itself from the whole budget")
        print("dynamic replays each expert tensor as its own plan on the pool of its weight type and size "
              f"({budget}); hit and ins/tok are weighted by bytes")
    else:
        print("dynamic counts one pool unit per (layer, expert): the trace has no '# expert_tensors=' lines, so it is an "
              "upper bound where gate, up and down of one weight type share a pool")
    print("dynamic assumes the --moe-cache provider takes every MoE layer; it leaves on the CPU expert tensors below its "
          "minimum (logged as min-expert=, GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB) and unsupported weight types, which the "
          "replay does not apply")
    if trace.tensors and args.provider == "sycl" and scratch is None:
        print("dynamic: the '# expert_tensors=' lines carry no tensor widths (older traces), so the SYCL provider's "
              "device scratch is not held back: an upper bound near the 64-slot pool minimum")
    chunks = sorted({s.chunk for s in trace.sessions if s.chunk is not None and s.prefill})
    if chunks:
        print(f"dynamic replays the prompt plans of at most {args.max_batch} tokens (the trace's prompt calls of "
              f"{'/'.join(map(str, chunks))} tokens) before each session's decode rows; they warm the pools "
              "and are not scored")
    blind = sum(1 for s in trace.sessions if s.chunk is None and s.prefill)
    if blind:
        print(f"dynamic: {blind} session(s) without a '# n_prompt=' line start their decode from the previous "
              "session's state: their prompt calls are unknown, so their prompt plans are not replayed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
