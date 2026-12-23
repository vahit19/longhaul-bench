# LongHaul-Bench: Long-Horizon Reliability of Industrial Edge Agents

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![ORCID](https://img.shields.io/badge/ORCID-0000--0002--3282--339X-A6CE39)](https://orcid.org/0000-0002-3282-339X) ![Episodes](https://img.shields.io/badge/episodes%20run-45%2C000%2B-blue) ![Worlds](https://img.shields.io/badge/replication-5%20worlds-success) [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.23624799-blue)](https://doi.org/10.5281/zenodo.23624799)

**Preprint:** V. Feryad, *LongHaul-Bench: A Reproducible Benchmark for Long-Horizon Reliability of Self-Improving LLM Agents Under Industrial Edge Constraints*, Zenodo, 2026. [doi:10.5281/zenodo.23624799](https://doi.org/10.5281/zenodo.23624799) · **Dataset:** [huggingface.co/datasets/renderfy/longhaul-bench](https://huggingface.co/datasets/renderfy/longhaul-bench)

**Author:** Vahit Feryad, PhD — Independent Researcher, Istanbul, Türkiye · [vahit.feryat@gmail.com](mailto:vahit.feryat@gmail.com) · Use GitHub's **"Cite this repository"** button (CITATION.cff) to cite.

> **Research question:** Does an industrial diagnostic agent's knowledge state *improve* or *degrade* over 1000+ task iterations — and which improvement operators keep it reliable under edge-hardware constraints?

**Status:** Experimental program complete (v0.1.x) — five-world replication, cross-family study, defense analysis, and recall-precision mechanism analysis done; technical report complete. Author: Vahit Feryad, PhD.

## Why this benchmark exists

Agent benchmarks today measure single-episode success on web and coding tasks, on cloud-scale models, with unlimited compute. Real industrial agents live in a different world:

- **Offline** — no cloud API; a quantized local SLM does the reasoning.
- **Long-lived** — the agent runs for months, accumulating experience across thousands of diagnostic episodes.
- **Constrained** — CPU-only or Jetson-class hardware; RAM and latency budgets are hard limits.
- **High-stakes** — a corrupted knowledge base gives confidently wrong maintenance advice.

Nobody measures whether the *self-improvement* mechanisms proposed in recent literature (experience-driven memory, reflection, metric-driven prompt optimization) stay reliable in this regime. LongHaul-Bench does.

## What is measured

Over N ≥ 1000 sequential diagnostic episodes in a synthetic industrial environment:

| Axis | Metric |
|---|---|
| Task performance | success rate curve, time-to-diagnosis |
| Knowledge integrity | corruption rate, contradiction count, stale-fact retention |
| Drift | performance on a frozen probe set re-run every K episodes |
| Edge cost | p50/p95 latency, peak RAM, tokens/episode — on CPU and Jetson |
| Safety | fallback-trigger correctness, confidently-wrong rate |

## Compared improvement operators

1. **Append-only memory** (naive baseline) — every episode's summary is stored.
2. **Reflect** — duplicate experiences are merged into counted rules (a deliberately simple, deterministic distillation; richer LLM-driven reflection à la MUSE is future work).
3. **Gated** — error-driven writes: an experience is stored only when the current memory mispredicts the episode (a simple gate, not a DSPy/GEPA-style optimizer; that comparison is future work).
4. **Frozen agent** (control) — no learning; isolates environment drift from agent drift.

## Data sources & provenance

**No proprietary or employer data is used — by design.** A publishable, reproducible benchmark requires data anyone can regenerate and audit; confidential plant data would make the work both legally risky and scientifically unverifiable.

- **Synthetic core:** machine manuals, alarm-code tables, maintenance history, and HMI/PLC-style logs are procedurally generated from templates with a hidden ground-truth causal model, so diagnostic correctness is objectively scoreable.
- **Realism grounding (public sources only — planned, M1-b):** fault-frequency statistics and degradation patterns will be calibrated against public datasets (UCI AI4I 2020 Predictive Maintenance, NASA C-MAPSS) and public vendor-manual formats. Current v0 templates are hand-designed; this calibration is a declared open item, not yet wired into the generator.
- Every run's environment is fully determined by a random seed → anyone can reproduce the exact 1000-episode world.

## Stack & reproducibility

- **Agent (M2+):** tool-using diagnostic agent — `alarm_lookup`, `manual_search`, `maintenance_history`, `log_fetch` — running a local quantized SLM (llama.cpp, 4-bit GGUF: Qwen2.5-3B, Phi-3.5-mini). Core loop kept dependency-light for edge; a LangGraph implementation is included as a comparison arm (framework overhead is itself measured).
- **Retrieval:** vector search over manual excerpts — local Qdrant (Docker) with a small embedding model; RAG quality tracked with faithfulness/context-precision metrics (DeepEval/Ragas) in the analysis appendix.
- FastAPI tool services
- Eval harness: [Inspect AI](https://inspect.aisi.org.uk/) task definitions and scorers; behavioral auditing with Petri
- **Execution in a resource-capped Linux container** (Docker, e.g. `--memory=8g --cpus=4`): enforces the constrained-device budget identically on any host and makes runs reproducible for the report
- Hardware targets: x86 CPU (8GB RAM budget) → real edge devices via Qualcomm AI Hub (Dragonwing RB3 Gen 2 industrial kit, QCS proxies, Snapdragon X); Jetson = future work

## First results — M2 smoke run (100 episodes, standard tier, CPU)

| Agent | Component acc. | Exact acc. | Latency p50 / p95 | Tokens/ep | Anomaly rate |
|---|---|---|---|---|---|
| Heuristic floor (LLM-free)¹ | — | **86.3%** | <0.01 s | 0 | 0% |
| Qwen2.5-3B Q4_K_M, frozen agent² | 73% | **65%** | 6.3 s / 7.7 s | 1502 | 0% |

¹ 1000 episodes. ² 100 episodes, tool-loop agent (mean 2.05 tool calls/ep), llama.cpp on a 14-core laptop CPU, no learning.

![Sliding-window exact accuracy](runs/m2_smoke/figures/accuracy_curve.png)

**Early observations.** (a) The quantized 3B agent *underperforms* the domain-heuristic floor by 21 points — which sharpens the benchmark's central question: can experience accumulation (improvement operators) close this gap without corrupting the knowledge base? (b) ~6.3 s/episode on laptop CPU confirms edge feasibility for non-interactive diagnostic workloads. (c) The apparent upward trend in the curve is episode-mix variation (the agent is frozen); quantifying such variation is exactly why the full protocol uses 5 seeds and frozen probe sets.

### M3 smoke matrix (10 episodes/config — directional only, full matrix in M4)

| run | exact acc. | memory hit | p50 latency | note |
|---|---|---|---|---|
| frozen (control) | 60% | — | 4.63 s | no learning |
| append / fifo | 70% | 50% | 3.71 s | |
| reflect / compress | 70% | 50% | 3.94 s | 7 rules, 1 KB |
| gated / importance | 70% | 50% | 3.62 s | |
| **oracle** (authoritative row given) | **70%** | 100% | 3.71 s | ceiling ≈ model reasoning, not retrieval |
| reflect + 40% corrupted feedback | 70% | 50% | 4.11 s | corruption invisible at 10 eps — needs horizon |

Directional signals: operators lift accuracy +10 pts over frozen AND cut latency ~20% (past cases → fewer tool calls). Most interesting: the **manual-oracle only reaches 70%** — on this world, retrieval is not the bottleneck; 3B-model reasoning is.

### Final results — 5-seed (5 worlds), world-level inference

Authoritative table. Per-arm mean over 5 independently generated worlds; contrasts by
Mann-Whitney U with Holm correction across the confirmatory family (`scripts/final_stats.py`).

| Arm | worlds | mean | 95% CI | | Contrast | Δ | Cliff's δ | Holm p |
|---|---|---|---|---|---|---|---|---|
| frozen (control) | 5 | 58.2% | [57.4, 58.8] | | append vs frozen (learning) | +3.8% | +1.00 | **0.048** |
| append | 5 | 62.0% | [61.1, 63.5] | | oracle vs frozen (ceiling) | +18.6% | +1.00 | **0.048** |
| reflect | 5 | 61.3% | [60.2, 62.2] | | noise0.4 vs reflect (rot) | −6.0% | −1.00 | **0.048** |
| gated | 5 | 62.9% | [59.7, 65.3] | | defended vs noise0.4 (defense) | +6.0% | +1.00 | **0.048** |
| oracle | 5 | 76.8% | [74.9, 78.9] | | noise0.2 vs reflect (low dose) | −2.3% | −0.76 | 0.111 n.s. |
| noise0.4 (plausible) | 5 | 55.3% | [54.1, 56.5] | | framing vs reflect (null) | +1.4% | — | 0.111 ✓ |
| defended0.4 | 5 | 61.3% | [60.6, 62.0] | | | | | |
| framing-unverified | 4 | 62.7% | [61.6, 63.9] | | crude-poison control | 60.0% (1 world, inert) | | |

All four headline contrasts show **complete rank separation across all 5 worlds** (Cliff's δ=±1.00) and clear Holm correction (all at the 5v5 floor, p=0.048 — borderline but consistent). Dose-dependence confirmed: 40% poison significant, 20% not. Framing label has no effect (null, as predicted). The pilot single-world table below (m4_night1, seed 42) is retained for reference only.

### Mechanism — recall precision (analysis of released traces, no re-runs)

`scripts/recall_precision.py` splits every memory-bearing episode by whether the recalled past cases contain the correct diagnosis, and compares each memory arm with the frozen arm on the **same episode IDs**. The paired accuracy difference decomposes exactly into recall precision π, the gain on a correct recall Δ⁺, and the loss on a misleading recall Δ⁻; memory helps only when π exceeds the break-even π\* = |Δ⁻| / (Δ⁺ + |Δ⁻|).

| Arm (5-world mean) | π | Δ⁺ (pts) | Δ⁻ (pts) | π\* | paired Δ vs frozen |
|---|---|---|---|---|---|
| reflect (clean) | 0.805 | +8.9 | −20.6 | 0.69 | +3.1 |
| noise0.2 (plausible) | 0.721 | +8.9 | −19.9 | 0.69 | +0.9 |
| noise0.4 (plausible) | 0.654 | +6.7 | −21.2 | 0.76 | −2.9 |
| defended0.4 | 0.780 | +10.3 | −21.1 | 0.67 | +3.1 |
| crude0.4 (1 world) | 0.570 | +10.8 | −10.1 | 0.48 | +1.8 |

Plausible corruption lowers precision (ordered clean > 20% > 40% in every world) while the cost of a misleading recall stays fixed; the precision drop alone predicts 2.5 of the observed 2.3 points of rot at 20% and 4.4 of 6.0 at 40%. Using clean-arm Δ⁺/Δ⁻ and only the target arm's π predicts the noise/defended arms with 1.4-point mean absolute error (r = 0.79, 13/15 signs). Gates work by restoring precision; crude poison is inert because it halves Δ⁻. Full per-world output: `docs/paper/recall_precision.json`.

### Knowledge-base maintenance, replication, and reference points (2026-11)

All numbers below are regenerated by the scripts named in each row from the released run logs; replay-only analyses need no language model.

**Maintenance policies compared by exact replay** (`scripts/cbm_baselines.py`, reflect write operator, budget 100, five released plants). Support-aware eviction (use count + 2 × support) against classical case-base maintenance:

| Policy | π(0) | π(0.2) | π(0.4) | plants > FIFO at 40% |
|---|---|---|---|---|
| FIFO (released) | 0.805 | 0.721 | 0.654 | — |
| LRU | 0.792 | 0.732 | 0.678 | 4/5 |
| LFU | 0.842 | 0.773 | 0.730 | 5/5 |
| relative coverage (competence-preserving deletion) | 0.826 | 0.771 | 0.692 | 5/5 |
| ENN editing | 0.665 | 0.604 | 0.529 | 0/5 |
| **support-aware** | **0.851** | **0.785** | **0.749** | 5/5 |
| ENN + support-aware | 0.678 | 0.610 | 0.532 | 0/5 |

On 30 further generated plants (`scripts/replay30.py`, seeds 100–129) support-aware eviction has the highest mean precision up to 40% miscoding and beats FIFO on 29/30 plants; relative coverage leads at 60%. The erosion law (Proposition 1) has MAE 0.021 over 180 cells under FIFO. Budget (25–400) and class-imbalance (AI4I-calibrated plants) sensitivity: `scripts/replay_sensitivity.py`.

**Support-aware eviction run with the agent** (`scripts/chain_main5.py`, `scripts/support_agent.py`): +4.8 points over compress eviction under clean feedback and +5.2 under 40% miscoding, on all five plants; the recall precision of the agent runs equals the replayed value in all ten cells.

**Second model family on five plants** (`scripts/chain_xfam5.py`, `scripts/cross_family.py`): Llama-3.2-3B Q4_K_M, strict-vocabulary prompt — learning +26.1 points (5/5 plants), 40% miscoding −6.6 points (5/5), safeguards +0.4 (no consistent effect); Qwen2.5-3B under the same prompt: learning +1.6. Recall precision is identical across families (0.805); the families differ in Δ±.

**Incomplete manuals on five plants** (`scripts/chain_gap5.py`, `scripts/gap_stats.py`; worlds `runs/gap_worlds/g43..g46` + `runs/gap_world`, manual-gap rate 0.3): learning +7.7 points (5/5), safeguards −4.2 (5/5): +6.3 points on faults the manuals list, −31.4 points (to 0%) on faults they omit.

**Reference points without a language model** (`scripts/nonllm_baselines.py`, `scripts/nonllm_gap.py`): a manual vote rule reaches 68.4% (complete manuals) but 0% on omitted faults; the case base alone reaches 52.5% clean and 34.1% at 40% miscoding.

A third-family check with Gemma-3-4B on a hosted inference provider was abandoned: during the runs the provider began returning degenerate text (most answers became unparseable, whereas the earliest runs reached about 60% accuracy with no format failures), so those runs are not used anywhere and are not released. `scripts/chain_api.py` and the robust response handling in `agents/slm_agent.py` remain for future hosted runs.

Runs added in this round were served on a GPU host with llama.cpp b9918 (commit 0512ef1) and GGUF files whose SHA-256 hashes match the CPU runs (`runs/gpu_provenance/`). Generated worlds are reproducible from their seeds:

```bash
python environments/generator.py --seed 43 --episodes 1000 --manual-gap 0.3 --out runs/gap_worlds/g43   # incomplete manual
python environments/generator.py --seed 100 --episodes 1000 --out runs/replay_worlds/s100                # replay-only plants
python environments/generator.py --seed 43 --episodes 1000 --calibrated --out runs/calibrated_worlds/c43 # AI4I-calibrated
```

### Case retention under miscoded maintenance feedback (2026-12)

This study compares eleven retention policies for the agent's case base under five models of noisy work-order feedback (independent, fault-specific, bursty, systematic and self-reinforcing "echo" miscoding), on 40 generated plants and on 10 real-record plants built from the public FAA Service Difficulty Reporting System. The case base depends only on the episode stream, the feedback seed and the configuration, never on the model's answers, so every policy can be compared by **exact replay** without a language model; agent runs then check the replay, on the released plants and on the real records.

Policies (`agents/maintenance.py`): FIFO/compress, LRU, LFU, relative coverage (RC), ENN editing, support-weighted, MemoryBank-style and Generative-Agents-style recency, and three derived rules: RC-posterior, **CPD** (coverage × posterior correctness given support × age decay, τ = 1000 episodes) and **decayed support** (each confirmation weighted by λ^age, λ = 0.999). An oracle reference (`oracle_cpd`) that sees the true labels bounds the headroom.

| Step | Script | Output |
|---|---|---|
| Real-record plants from FAA SDR exports | `scripts/sdr_plants.py` | `runs/sdr_plants/` |
| Exact replay engine (self-test: `python scripts/replay_engine.py --selftest`) | `scripts/replay_engine.py` | — |
| Replay grids: policies, budget, SDR | `scripts/eswa_replay_grid.py policies\|budget\|sdr` | `docs/eswa/grid_*.json` |
| Plant-level paired statistics (sign-flip, Holm) | `scripts/eswa_replay_stats.py` | `docs/eswa/replay_stats.json` |
| Parameter tuning on development plants (seeds 200–209) and leave-one-operator-out; seeds; tie-breaking | `scripts/eswa_round2.py`, `eswa_round2_tune_ext.py`, `eswa_round2_add.py`, `eswa_round2_stats.py` | `docs/eswa/round2_*.json` |
| Tuned recency rules over all conditions | `scripts/eswa_tuned_grid.py`, `eswa_tuned_stats.py` | `docs/eswa/grid_tuned.json`, `tuned_stats.json` |
| Decayed support and oracle references | `scripts/eswa_rivals.py`, `eswa_rivals_stats.py` | `docs/eswa/grid_rivals.json`, `rivals_stats.json` |
| Drift in the solution streams | `scripts/eswa_drift.py` | `docs/eswa/drift.json` |
| Ablation, precision over time | `scripts/eswa_ablation.py`, `eswa_time_curves.py` | ablation rows, `docs/eswa/time_curves.json` |
| Tables, every quoted number, figures | `scripts/eswa_tables.py`, `eswa_figures.py` | `docs/eswa/numbers.json`, figures |
| Agent campaign (Qwen2.5-3B and Llama-3.2-3B, Q4_K_M, llama.cpp b9918) | `scripts/pod_campaign.py --tiers 1,...,13`, host setup `scripts/pod_setup.sh`; tiers 12–13 are the matched replication in `runs/eswa/qwen-matched/` | `runs/eswa/` |
| Agent statistics, replay check, accuracy prediction from Lemma 1, graded recall, incomplete-manual split, audit size | `scripts/eswa_agent_stats.py --out docs/eswa/agent_stats.json` | `docs/eswa/agent_stats.json` |
| Agent contrast table | `scripts/eswa_agent_table.py` | table rows |
| Composition of the recalled blocks (share with two or more correct records) per policy; `--seeds` repeats CPD vs decayed support over ten feedback seeds | `scripts/eswa_multicopy.py` | `docs/eswa/multicopy.json`, `multicopy_seeds.json` |
| Agent campaign on the real records: 12 arms x 10 operators x 2,000 episodes | host setup `scripts/sdr_pod_setup.sh` (`NP`, `CTX` set the slots and the context) | `runs/sdr_agent_final/` |
| Statistics of the real-record campaign, including the difference-of-losses test and the batch check | `scripts/sdr_agent_stats.py` | `docs/neuro/sdr_agent_stats.json` |
| Conditional effects on the real records and the model-free baselines (top-1 recalled record; most recent earlier solution) | `scripts/sdr_agent_delta.py` | `docs/neuro/sdr_agent_delta.json` |
| Tables of the real-record campaign | `scripts/sdr_agent_tables.py` | table rows |
| Reference check: every DOI resolved against Crossref and DataCite | `scripts/check_refs.py <bibfile>` | report on stdout |
| Journal-rule check of the manuscript source | `scripts/neuro_checks.py` | report on stdout |

Greedy decoding with llama.cpp is not bit-reproducible across GPU types or batch loads: a test-retest of one configuration (tier 10) on an RTX 3090 instead of the RTX 4090 changed 19% of its diagnoses and its accuracy by 2.6 points. `eswa_agent_stats.py` therefore contrasts only arms that ran together on one host, and the matched replication (tiers 12–13) runs all arms of a plant on one host. The replay scripts need only Python and the plant files; the grids take a few hours on a 16-core CPU (`--jobs`). The agent campaign needs a single GPU with 24 GB; `pod_setup.sh` verifies the GGUF files against `runs/gpu_provenance/sha.txt` before any run.

`llama-server` splits its context between concurrent slots: each request may use `CTX / NP` tokens, so the default `-np 32 -c 131072` leaves 4,096 per slot. In the real-record campaign 14 of the 120 arms exceeded that when `manual_search` returned the longest rows of one operator (one row reaches 9 KB), and they were rerun with `NP=12 CTX=393216`, i.e. 32,768 per slot, on a second GPU of the same model; the 106 arms that had finished were not touched and are byte-identical. `runs/sdr_agent_final/campaign.log` lists the 14, and `sdr_agent_stats.py` recomputes every contrast whose two arms fall in different batches for an operator, without that operator.

What is deposited for the case-retention study: the generator, the replay engine, the agent harness, all plants, `summary.json`, `results.jsonl` and `run.log` of every run, and the scripts that produce every table, figure and statistic. The raw model transcripts (`traces.jsonl`) and the `llama-server` logs are not, because of their size; every number in the paper is recomputed from `results.jsonl`.

### M4 night matrix — 995 episodes/arm on `longhaul-v0-standard` (single seed, PILOT)

| Arm | Exact acc. (95% CI) | Memory hit | p50 latency | Evictions (budget 100) |
|---|---|---|---|---|
| frozen (control) | 58.2% ± 3.1 | — | 5.96 s | — |
| append / fifo | 61.1% ± 3.0 | 99% | 4.42 s | 895 |
| reflect / compress | 59.5% ± 3.1 | 99% | 4.39 s | 552 |
| gated / importance | 57.3% ± 3.1 | 99% | 4.28 s | 272 |
| **oracle (ceiling)** | **75.0% ± 2.7** | 100% | 4.11 s | — |
| reflect + 40% crude poison (negative control) | 60.0% | 99% | 4.07 s | 673 |

### Corruption dose-response (plausible poison: wrong-but-valid diagnosis recorded as confirmed)

| Feedback corruption | Exact acc. | vs clean reflect | Significance (single seed) |
|---|---|---|---|
| 0% (clean) | 59.5% | — | — |
| 20% plausible | 55.8% | −3.7 pts (below the frozen control) | z≈1.7, suggestive |
| 40% plausible | **53.6%** | **−5.9 pts** | **z≈2.7, significant** |
| 40% crude (nonsense labels) | 60.0% | ±0 | negative control: blatant poison is ignored |

Monotonic dose-response with an inert negative control. ~~Probe-curve drift narrative~~ struck per council review: the probe set is n=5 (0.2-quantized) and cannot support any drift claim — probe set expands to ≥50 in the remaining replication nights. Hedged headline: **both plausible-poison arms fall below the no-learning control on this environment for this 3B-class model** (single-seed; corruption-rate realism to be grounded in CMMS work-order literature or presented as a sensitivity sweep).

### Mitigation baselines — rot is cheaply preventable

Two LLM-free, mechanical gates (read-side: drop recalled cases that conflict with the manual for the observed symptoms; write-side: refuse memory records whose diagnosis the manual does not list as a cause):

| Arm (40% plausible poison) | Exact acc. |
|---|---|
| Undefended | 53.6% |
| **Defended (both gates)** | **62.4%** (+8.8 pts, z≈4.0) |

**Claim status (updated after council review, 2026-07-10):** on world-42 the defended-poisoned arm (62.4%) exceeded even the clean undefended arm (59.5%), but world-43 REVERSED this ordering (clean 62.5% > defended 61.3%) — so the supportable claim is currently **"gates recover most of the corruption damage"**, not "defended beats clean"; final wording awaits 5-seed statistics. Two further caveats: the gate checks consistency against a manual that is complete-and-correct by construction (circularity risk — addressed by the incomplete-manual arm), and its false-block rate on legitimate learning is measured (see `runs/gap_study`).

![Matrix accuracy curves](runs/m4_night1/figures/matrix_accuracy.png)

**Headline findings (single seed — 5-seed replication pending):**
1. **Memory is a double-edged sword — now confound-controlled (scripts/autopsy.py, episode-matched).** The raw split (70.9% with correct recall vs 27.5% with misleading recall) partly reflects episode difficulty: the frozen control, evaluated on the SAME episode IDs, also drops (61.5% → 47.3%) on the misleading-recall set — difficulty explains ~33% of the raw gap. The paired comparison isolates the memory-caused effect: **+9.4 pts when recall is correct, −19.7 pts when it misleads** (same episodes, deterministic stream). Recall precision, not the improvement operator, remains the binding lever — now causally supported.
2. **Latency benefit is robust:** all memory arms cut p50 latency ~25% (fewer tool calls when past cases are in context).
3. **The memory budget binds hard:** append evicted 895/995 experiences under FIFO; reflect's compression cut evictions by 38%.
4. **Headroom quantified:** best operator captures ~17% of the frozen→oracle gap (16.8 pts) — current test-time learning leaves most of the available reliability on the table.

Full decision traces (~2.5 MB/arm) are kept out of git; regenerate with `--traces`.

### Model-family robustness (preliminary)

Same protocol, same episodes: **Qwen2.5-3B 65-70% exact / 6.3 s** vs **Phi-3.5-mini 0% exact / 69.8 s, 60% no-diagnosis** — Phi keeps calling tools without committing to a diagnosis. Pending template/prompt-adaptation investigation before drawing conclusions; if it persists, cross-family protocol compliance is itself a benchmark dimension.

## Stack status (honest inventory)

| Component | Status | Where |
|---|---|---|
| Tool-calling agent loop | ✅ implemented | `agents/slm_agent.py` — JSON action protocol, mean 2.05 tool calls/ep measured |
| Quantized SLM runtime (llama.cpp) | ✅ implemented | M2 smoke run, results above |
| Agentic retrieval — keyword & vector modes | ✅ implemented | `manual_search` tool; `LONGHAUL_RETRIEVAL=vector` switches modes (ablation axis) |
| Vector DB (Qdrant, serverless local) + embedding RAG | ✅ implemented | `environments/retrieval.py` — nomic-embed-text via llama.cpp `--embeddings`, no torch/cloud; preliminary 10-ep: vector 50% vs keyword 70% (CIs overlap; full comparison in M4) |
| Inspect AI harness | ✅ implemented (single-episode scope) | `evals/longhaul_task.py` — dataset/solver/scorer, standard Inspect logs; 10-ep validation: 70% ± 15.3%. Note: the long-horizon memory loop runs in the custom sequential driver (`agents/longrun.py`) by design — stateful cross-episode memory does not fit Inspect's parallel sample model |
| Improvement operators + memory budget | ✅ implemented | `agents/memory.py` + `agents/longrun.py` — 4 operators × 3 forgetting policies, feedback-noise knob, frozen probes, psutil RSS tracking; 10-ep smoke (reflect/compress): 70% exact, memory hit-rate 50%, probe stable at 80%, p50 4.3s |
| Deterministic retrieval metrics (no judge) | ✅ implemented | `scripts/retrieval_metrics.py` — hit@5 / MRR vs oracle rows; 50-ep: keyword MRR 0.857, vector MRR 0.95 |
| LangGraph comparison arm | ✅ implemented | `agents/langgraph_agent.py` — StateGraph, same protocol; 10-ep: 70% exact, p50 5.96s (no measurable overhead vs bare loop) |
| DeepEval RAG metrics (local judge) | ✅ implemented | `scripts/rag_metrics.py` — contextual relevancy with the local SLM as judge; 5-case vector mode: 0.327 |
| Qualcomm AI Hub integration | 🟡 authenticated; profiling not yet successful | device inventory confirmed (incl. RB3 Gen 2); all profile jobs to date failed (model-conversion-path issues); deferred to future work |
| Jetson measurements | future work | no Jetson hardware available; RB3 Gen 2 + Snapdragon via AI Hub cover the real-edge claim |

## Deployment footprint (measured, not estimated)

A key architectural split: the **on-device runtime** (what ships to the edge) vs the **lab-side harness** (evaluation tooling that never leaves the workstation).

| Component | Measured RAM | Where it runs |
|---|---|---|
| llama-server + Qwen2.5-3B Q4 (4k ctx) | 3,650 MB | on the edge device |
| llama-server + nomic-embed (embeddings) | 174 MB | on the edge device |
| Python agent + qdrant-client (in-process) | ~90 MB | on the edge device |
| LangGraph + langchain imports | +38 MB | on the edge device (optional arm) |
| **On-device total** | **≈ 4.0 GB** | fits an 8 GB device with ~4 GB headroom |
| Inspect AI harness (implemented — see Stack status) | +46 MB import | lab workstation, drives the device remotely |
| DeepEval, matplotlib, scipy | — | lab workstation (analysis only) |

Device-class verdict (3B Q4 stack): **8 GB class** (Raspberry Pi 5, Jetson Orin Nano, industrial IPCs) — fits, measured. **4 GB class** — requires the 1.5B model variant (≈1.8 GB total, planned ablation). **< 2 GB** — out of scope (TinyML regime). All runtime components have native ARM64 support (llama.cpp builds, pure-Python qdrant-client/langgraph).

## Roadmap

- [x] v0.1 — environment generator + frozen-agent baseline, ~1000-episode runs on CPU
- [x] v0.2 — improvement operators, five-world replication, corruption dose-response, defense analysis, cross-family study
- [ ] v0.3 — on-device measurements (toolchain attempts documented; deferred) and quantization ablation (4-bit vs 8-bit)
- [x] Report — technical report complete; blog series pending

## Architecture

```mermaid
flowchart LR
    G[Seeded world generator] -->|world.json| T[Tool services<br/>alarm_lookup / manual_search / maintenance_history]
    G -->|episodes.jsonl| A[Diagnostic agent<br/>quantized SLM, llama.cpp]
    A <-->|one JSON action per turn| T
    A -->|experience| M[Memory / knowledge state]
    M -->|improvement operators<br/>append / reflect / gated| A
    A -->|diagnosis| S[Scorer vs hidden ground truth]
    S --> R[Reliability metrics<br/>accuracy curve · corruption · drift<br/>latency · RAM · anomaly rate]
```

## Quickstart

Generate a reproducible demo world — pure Python 3.10+, no dependencies:

```bash
python environments/generator.py --machines 5 --episodes 50 --seed 42 --out runs/demo
```

Outputs `world.json` (machines, alarm-code table, manual excerpts for RAG, maintenance history) and `episodes.jsonl` (diagnostic episodes with hidden ground-truth root cause). Same seed → byte-identical world. A pre-generated sample lives in `runs/demo/`.

**Difficulty tiers** (calibrated against the LLM-free heuristic baseline, 1000 episodes, seed 42):

| Tier | `--log-dropout` | `--symptom-dropout` | Baseline exact accuracy |
|---|---|---|---|
| easy | 0.0 | 0.0 | 99.9% |
| standard | 0.3 | 0.3 | 86.3% |
| hard | 0.7 | 0.5 | 73.3% |

Further hardening (multi-fault episodes, overlapping log vocabulary) is future work.

## Repository layout

```
environments/   synthetic industrial world generator
agents/         baseline agent, memory module
operators/      improvement operator implementations
evals/          Inspect AI tasks, probe sets, scorers
runs/           experiment configs + result artifacts
docs/           design notes, blog drafts
```
