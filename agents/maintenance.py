"""Case-base maintenance policies and feedback (miscoding) models.

Used by agents/longrun.py (agent runs) and by the replay scripts (no language model), so that a
policy or a noise model has exactly one implementation.

Maintenance policies (applied when the case base exceeds its budget B):
    fifo         evict the oldest record
    compress     merge duplicates, then evict the oldest (released reflect arms)
    importance   evict the lowest  uses + 2 * support  (released support-aware arms)
    weighted     evict the lowest  uses + w * support   (w = support_weight; w=0 is use-only LFU
                 on records, w = inf ranks by support first, uses second)
    lru          evict the least recently retrieved record
    lfu          evict the least often retrieved record (never the record just written)
    rc           competence-preserving deletion: lowest relative coverage
                 (Smyth & McKenna, 2001)
    posterior    evict the lowest expected number of future correct recalls,
                     (uses + 1) * P(label correct | support s, miscoding rate p_hat),
                 P(correct | s) = 1 / (1 + (p/(1-p)) * rho^-(s-1)),  rho = (1-p)(K-1)/p,
                 where K is the number of valid (component, mode) solutions of the machine.
                 A record is wrong only if its first confirmation and all s-1 merges into it were
                 miscoded to the same wrong solution, each with probability p/(K-1) instead of
                 1-p. With p_hat -> 0 the policy reduces to LFU on records.
    dsupport     decayed support (LRFU-style frequency-recency rule, Lee et al., 2001): every
                 confirmation (including the write) adds 1, and the sum decays by lam per episode;
                 the record with the lowest decayed support leaves (never the record just written)
    oracle_cpd   headroom reference with ground truth: evicts, by the CPD score, among records that
                 were never correctly confirmed, and applies CPD only when there are none

Feedback models (the confirmation that enters the case base after an episode):
    iid          each confirmation miscoded with probability p to a uniformly drawn other valid
                 solution of the same machine (released arms; consumes the rng exactly as
                 agents.memory.apply_operator does)
    fault        miscoding rate depends on the true failure mode: a seeded half of the modes of
                 each machine at 1.5 p, the other half at 0.5 p
    burst        technician state follows a two-state Markov chain (bad: min(1, 2.5 p), good: chosen so
                 that the mean rate is p, i.e. 0.25 p for p <= 0.4; stationary share 1/3 for the bad
                 state; mean dwell 10 episodes in the bad state)
    echo         self-reinforcing errors: a confirmation is miscoded with probability p, and a miscoded
                 confirmation repeats the system's top-ranked recalled solution when that solution is
                 wrong (automation bias), otherwise a uniformly drawn other valid solution
    systematic   each true solution has one fixed, seeded confusion target; a miscoded
                 confirmation always names that target (a consistent, repeated error)
Delay: with delay d the confirmation of episode t is written after episode t + d.
"""

from __future__ import annotations

import math
import random

from agents.memory import MemoryStore

INF = float("inf")


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


class MaintainedStore(MemoryStore):
    """MemoryStore with the policies listed in the module docstring; recall and writes unchanged."""

    NATIVE = ("fifo", "compress", "importance")

    def __init__(self, budget_entries: int = 100, policy: str = "fifo", k: int = 3,
                 support_weight: float = 2.0, p_hat: float = 0.2, n_solutions: dict | None = None,
                 tau: float = INF, ga_decay: float = 0.995, mb_gain: float = 1.0, refresh: str = "any",
                 tie: str = "support", tie_seed: int = 0, lam: float = 0.99):
        super().__init__(budget_entries=budget_entries,
                         policy=policy if policy in self.NATIVE else "fifo")
        self.mpolicy = policy
        self.k = k
        self.w = support_weight
        self.p_hat = p_hat
        self.n_solutions = n_solutions or {}
        self.clock = 0
        self.tau = tau  # evidence time constant (episodes) of the drift-aware rules; INF = stationary
        self.ga_decay = ga_decay  # Generative Agents recency decay per episode
        self.mb_gain = mb_gain    # MemoryBank strength gained per recall (original: 1)
        self.refresh = refresh    # "any": age restarts on confirmation, write or recall; "conf": not on recall
        self.tie = tie            # retrieval tie-breaking among equal symptom overlap: "support" or "random"
        self._tie_rng = __import__("random").Random(tie_seed)
        self.lam = lam            # per-episode decay of the decayed-support rule
        self.next_truthful = None  # oracle only: whether the confirmation being written is correct
        self.decay_evictions = 0  # CPD evictions, and those in which the age factor changed the victim
        self.decay_changed = 0

    # ---- recall -----------------------------------------------------------
    def recall(self, machine_id, symptoms, k=None):
        if self.tie == "random":
            sset = set(symptoms)
            scored = [(len(sset & set(e["symptoms"])), self._tie_rng.random(), e) for e in self.entries
                      if e["machine_id"] == machine_id and sset & set(e["symptoms"])]
            scored.sort(key=lambda x: (-x[0], x[1]))
            top = [e for _, _, e in scored[:self.k if k is None else k]]
            for e in top:
                e["uses"] += 1
        else:
            top = super().recall(machine_id, symptoms, self.k if k is None else k)
        self.clock += 1
        for e in top:
            e["last"] = self.clock
        return top

    def add(self, machine_id, symptoms, component, mode, merge=False):
        for e in self.entries if merge else ():
            if (e["machine_id"] == machine_id and set(e["symptoms"]) == set(symptoms)
                    and e["component"] == component and e["mode"] == mode):
                e["t_conf"] = self.clock
                break
        if self.mpolicy == "dsupport":
            for e in self.entries if merge else ():
                if (e["machine_id"] == machine_id and set(e["symptoms"]) == set(symptoms)
                        and e["component"] == component and e["mode"] == mode):
                    e["ds"] = self.dsupport(e) + 1.0
                    e["ds_t"] = self.clock
                    break
        super().add(machine_id, symptoms, component, mode, merge)

    def dsupport(self, e) -> float:
        """Decayed support: sum over the record's confirmations of lam ** (episodes since it)."""
        return e.get("ds", 1.0) * self.lam ** (self.clock - e.get("ds_t", e.get("t_in", self.clock)))

    def freshness(self, e) -> float:
        """exp(-age / tau), age = episodes since the record was last confirmed, written or recalled."""
        if self.tau == INF:
            return 1.0
        last = 0 if self.refresh == "conf" else e.get("last", 0)
        age = self.clock - max(e.get("t_conf", 0), last, e.get("t_in", self.clock))
        return math.exp(-age / self.tau)

    def predict(self, machine_id, symptoms):
        top = MemoryStore.recall(self, machine_id, symptoms, k=1)
        return (top[0]["component"], top[0]["mode"]) if top else None

    # ---- scores -----------------------------------------------------------
    def p_correct(self, e) -> float:
        p = self.p_hat
        if p <= 0:
            return 1.0
        if p >= 1:
            return 0.0
        k = max(2, self.n_solutions.get(e["machine_id"], 2))
        rho = (1 - p) * (k - 1) / p
        return 1.0 / (1.0 + (p / (1 - p)) * rho ** (-(e["count"] - 1)))

    def p_correct_comp(self) -> list:
        """Posterior that each record names the true solution of its problem, given the supports of all
        records of the same problem (machine, symptom set): rho**s_i / (sum_j rho**s_j + K - m)."""
        p = self.p_hat
        groups = {}
        for i, e in enumerate(self.entries):
            groups.setdefault((e["machine_id"], tuple(sorted(e["symptoms"]))), []).append(i)
        out = [1.0] * len(self.entries)
        for (mid, _), idx in groups.items():
            k = max(2, self.n_solutions.get(mid, 2), len(idx))
            rho = (1 - p) * (k - 1) / p
            ls = [self.entries[i]["count"] * __import__("math").log(rho) for i in idx]
            mx = max(ls + [0.0])
            den = sum(__import__("math").exp(x - mx) for x in ls) + (k - len(idx)) * __import__("math").exp(-mx)
            for i, x in zip(idx, ls):
                out[i] = __import__("math").exp(x - mx) / den
        return out

    def _relative_coverage(self) -> list:
        ents = self.entries
        reach = [0] * len(ents)
        covers = [[] for _ in ents]
        for i, a in enumerate(ents):
            sa = set(a["symptoms"])
            for j, b in enumerate(ents):
                if (a["machine_id"] == b["machine_id"] and (a["component"], a["mode"]) ==
                        (b["component"], b["mode"]) and sa & set(b["symptoms"])):
                    covers[i].append(j)
                    reach[j] += 1
        return [sum(1 / reach[j] for j in covers[i]) for i in range(len(ents))]

    # ---- eviction -----------------------------------------------------------
    def _enforce_budget(self) -> None:
        if self.mpolicy in self.NATIVE:
            return super()._enforce_budget()
        newest = None
        for e in self.entries:
            if "t_in" not in e:
                e["t_in"] = self.clock
                newest = e
        while len(self.entries) > self.budget:
            pol = self.mpolicy
            if pol == "lru":
                victim = min(self.entries, key=lambda e: max(e.get("last", 0), e["t_in"]) + (e is newest) * 1e9)
            elif pol == "lfu":
                victim = min((e for e in self.entries if e is not newest), key=lambda e: e["uses"])
            elif pol == "rc":
                rc = self._relative_coverage()
                victim = self.entries[min(range(len(rc)), key=lambda i: rc[i])]
            elif pol == "weighted":
                if self.w == INF:
                    victim = min(self.entries, key=lambda e: (e["count"], e["uses"]))
                else:
                    victim = min(self.entries, key=lambda e: e["uses"] + self.w * e["count"])
            elif pol == "posterior":
                victim = min(self.entries, key=lambda e: (e["uses"] + 1) * self.p_correct(e))
            elif pol == "rcpost":
                # expected competence of correct cases: relative coverage x P(label correct | support)
                rc = self._relative_coverage()
                victim = self.entries[min(range(len(rc)), key=lambda i: (rc[i] * self.p_correct(self.entries[i]),
                                                                         self.entries[i]["uses"]))]
            elif pol == "rcpost_decay":
                # expected coverage of correct and still-current cases: RC x P(correct | s) x exp(-age / tau)
                rc = self._relative_coverage()
                victim = self.entries[min(range(len(rc)), key=lambda i: (
                    rc[i] * self.p_correct(self.entries[i]) * self.freshness(self.entries[i]), self.entries[i]["uses"]))]
                v0 = self.entries[min(range(len(rc)), key=lambda i: (
                    rc[i] * self.p_correct(self.entries[i]), self.entries[i]["uses"]))]
                self.decay_evictions += 1
                self.decay_changed += v0 is not victim
            elif pol == "rcpost_comp_decay":
                rc = self._relative_coverage()
                pc = self.p_correct_comp()
                victim = self.entries[min(range(len(rc)), key=lambda i: (
                    rc[i] * pc[i] * self.freshness(self.entries[i]), self.entries[i]["uses"]))]
            elif pol == "rc_decay":
                rc = self._relative_coverage()
                victim = self.entries[min(range(len(rc)), key=lambda i: (
                    rc[i] * self.freshness(self.entries[i]), self.entries[i]["uses"]))]
            elif pol == "rcpost_tielru":
                rc = self._relative_coverage()
                victim = self.entries[min(range(len(rc)), key=lambda i: (
                    rc[i] * self.p_correct(self.entries[i]), max(self.entries[i].get("last", 0), self.entries[i]["t_in"])))]
            elif pol == "memorybank":
                # MemoryBank (Zhong et al., AAAI 2024): retention R = exp(-t/S), S = 1 + recalls,
                # t = time since the last recall (or insertion); the least retained record leaves
                victim = min(self.entries, key=lambda e: (
                    -(self.clock - max(e.get("last", 0), e["t_in"])) / (1 + self.mb_gain * e["uses"]) + (e is newest) * 1e9,
                    e["uses"]))
            elif pol == "genagents":
                # Generative Agents (Park et al., UIST 2023) without the query-dependent relevance term:
                # min-max normalised recency 0.995**age + min-max normalised importance (support here)
                ages = [self.clock - max(e.get("last", 0), e.get("t_conf", 0), e["t_in"]) for e in self.entries]
                rec = [self.ga_decay ** a for a in ages]
                imp = [e["count"] for e in self.entries]
                nz = lambda v: [(x - min(v)) / (max(v) - min(v)) if max(v) > min(v) else 0.0 for x in v]
                sc = [a + b for a, b in zip(nz(rec), nz(imp))]
                victim = self.entries[min(range(len(sc)), key=lambda i: (sc[i], self.entries[i]["uses"]))]
            elif pol == "post_decay":
                victim = min(self.entries, key=lambda e: ((e["uses"] + 1) * self.p_correct(e) * self.freshness(e)))
            elif pol == "dsupport":
                victim = min((e for e in self.entries if e is not newest),
                             key=lambda e: (self.dsupport(e), e["uses"]))
            elif pol == "oracle_cpd":
                rc = self._relative_coverage()
                wrong = [i for i, e in enumerate(self.entries)
                         if e.get("tc", 0) == 0 and not (e is newest and self.next_truthful)]
                pool = wrong or range(len(rc))
                victim = self.entries[min(pool, key=lambda i: (
                    rc[i] * self.p_correct(self.entries[i]) * self.freshness(self.entries[i]), self.entries[i]["uses"]))]
            elif pol == "conflict":
                # support share among records of the same problem (machine, symptom set): a record
                # whose problem is mostly confirmed with another solution is evicted first
                tot = {}
                for e in self.entries:
                    kk = (e["machine_id"], tuple(e["symptoms"]))
                    tot[kk] = tot.get(kk, 0) + e["count"]
                victim = min(self.entries, key=lambda e: (
                    e["count"] / tot[(e["machine_id"], tuple(e["symptoms"]))], e["count"], e["uses"]))
            else:
                raise ValueError(f"unknown policy: {pol}")
            self.entries.remove(victim)
            self.evictions += 1

    def enn_edit(self, k_enn: int = 3) -> int:
        """Wilson's ENN over the records; support counts act as instance multiplicities."""
        drop = []
        for i, a in enumerate(self.entries):
            if a["count"] >= k_enn:
                continue
            scored = [(jaccard(a["symptoms"], b["symptoms"]), j, b) for j, b in enumerate(self.entries)
                      if j != i and b["machine_id"] == a["machine_id"]]
            scored.sort(key=lambda x: (-x[0], -x[2]["count"], x[1]))
            nbrs = [b for sim, _, b in scored if sim > 0]
            votes, need = {}, k_enn - (a["count"] - 1)
            same = a["count"] - 1
            for b in nbrs:
                if need <= 0:
                    break
                w = min(b["count"], need)
                votes[(b["component"], b["mode"])] = votes.get((b["component"], b["mode"]), 0) + w
                need -= w
            if need > 0:
                continue
            if (same + votes.get((a["component"], a["mode"]), 0)) * 2 < k_enn:
                drop.append(i)
        for i in reversed(drop):
            self.entries.pop(i)
        return len(drop)


class FeedbackModel:
    """Turns a ground-truth (component, mode) into the recorded confirmation."""

    def __init__(self, model: str, p: float, plausible: dict, seed: int = 7, struct_seed: int = 1234):
        self.model, self.p, self.plausible, self.struct_seed = model, p, plausible, struct_seed
        self.rng = random.Random(seed)
        srng = random.Random(struct_seed)
        self.rate = {}      # fault model: (machine, component, mode) -> rate
        self.target = {}    # systematic model: (machine, component, mode) -> fixed wrong solution
        for mid, pairs in sorted(plausible.items()):
            pairs = [tuple(x) for x in pairs]
            order = pairs[:]
            srng.shuffle(order)
            for idx, pr in enumerate(order):
                self.rate[(mid,) + pr] = min(1.0, (1.5 if idx % 2 == 0 else 0.5) * p)
                others = [o for o in pairs if o != pr]
                self.target[(mid,) + pr] = srng.choice(others) if others else None
        self.bad = False
        self.p_hi = min(1.0, 2.5 * p)
        self.p_lo = 1.5 * p - 0.5 * self.p_hi   # mean (2/3) p_lo + (1/3) p_hi = p; 0.25 p for p <= 0.4
        self.to_bad, self.to_good = 0.05, 0.10   # stationary bad share 1/3, mean bad dwell 10

    def __call__(self, machine_id: str, gt: dict, suggestion=None):
        comp, mode = gt["component"], gt["failure_mode"]
        others = [tuple(a) for a in self.plausible.get(machine_id, []) if tuple(a) != (comp, mode)]
        if self.model == "echo":
            if self.p and self.rng.random() < self.p and others:
                if suggestion is not None and tuple(suggestion) != (comp, mode):
                    comp, mode = tuple(suggestion)
                else:
                    comp, mode = self.rng.choice(others)
            return comp, mode, None
        if self.model == "iid":
            if self.p and self.rng.random() < self.p:
                if others:
                    comp, mode = self.rng.choice(others)
                else:
                    comp = comp + "_misdiagnosed"
            return comp, mode, None
        if self.model == "burst":
            r = self.rng.random()
            self.bad = (r < self.to_bad) if not self.bad else (r >= self.to_good)
            rate = self.p_hi if self.bad else self.p_lo
        elif self.model == "fault":
            rate = self.rate.get((machine_id, comp, mode), self.p)
        elif self.model == "systematic":
            rate = self.p
        else:
            raise ValueError(f"unknown feedback model: {self.model}")
        if rate and self.rng.random() < rate and others:
            if self.model == "systematic":
                k = (machine_id, comp, mode)
                if self.target.get(k) is None:  # solution absent from the manual: fixed seeded target
                    self.target[k] = random.Random(f"{self.struct_seed}|{machine_id}|{comp}|{mode}").choice(sorted(others))
                comp, mode = self.target[k]
            else:
                comp, mode = self.rng.choice(others)
        return comp, mode, None


def write(operator: str, store: MemoryStore, machine_id: str, symptoms: list, component: str,
          mode: str, validator=None) -> None:
    """Write an already-recorded confirmation with a write operator (no noise applied here)."""
    if operator == "frozen":
        return
    if validator is not None and not validator(component, mode):
        return
    if operator == "append":
        store.add(machine_id, symptoms, component, mode, merge=False)
    elif operator == "reflect":
        store.add(machine_id, symptoms, component, mode, merge=True)
    elif operator == "gated":
        if store.predict(machine_id, symptoms) != (component, mode):
            store.add(machine_id, symptoms, component, mode, merge=True)
    else:
        raise ValueError(f"unknown operator: {operator}")
