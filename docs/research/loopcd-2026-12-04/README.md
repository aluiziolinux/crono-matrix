# LoopCD on ternary Bonsai 2.5 27B PTQ1_0: a negative transfer result

**Chrono Matrix research — December 3–4, 2026.** Local experiment by Aluizio Linux ([@aluiziolinux](https://github.com/aluiziolinux)). This is a technical report of local experiments, not a peer-reviewed paper or an official PrismML evaluation.

[Português](README.pt-BR.md) · [Source reports](reports/) · [Selected numeric results (CSV)](results.csv)

## Abstract

We ported the v3.1 recurrent adapter and LoopCD-Hidden to the conventional Prism X99 GGML/CUDA engine for ternary Bonsai 2.5 27B PTQ1_0. The aim was to improve reasoning and agentic reliability while keeping the original model weights unchanged. The initial paired pilot showed regressions in semantic and operational correctness, despite improved coverage of causal experiments. Depth/contrast calibration, numerical fidelity corrections, outlier protection, thinking masks and mixed precision recovered some lost capabilities, but did not establish consistent superiority over the original model. A separate six-item programming subset of the published Hard-18 yielded identical successes and failures, with 55.5% higher inference time for the recurrent candidate. The recurrent configuration was therefore not promoted.

## Environment and model identity

- NVIDIA RTX 3060 12 GB (GA106, SM 8.6), Xeon E5-2682 v4, 32 GB ECC RAM, PCIe 3.0, CachyOS.
- Conventional Prism X99 derived from commit `910442b0ce1128ef85d7730cbcae835cce60cdd4`, with the local Native Chat patch.
- Original GGUF: 851 tensors, 5,993,834,848 bytes, SHA-256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`.
- Experimental GGUF: 1,533 tensors, 6,245,317,664 bytes, SHA-256 `fb725d1cad1a795944edf4237ba3cf48345220c74b006d09ac3793f85d78e566`; all 851 original tensors unchanged, plus 682 adapter tensors (F32).
- Main CAARE tests: 40,960-token context, Q4_0 KV cache; full GPU offload; frozen prompts, samplers, seeds and oracles; synthetic tool broker. No MTP or DSpark in the conventional comparison.

The recurrent core reuses layers 24–39 (inclusive); T1 executes the original 64 blocks, T2 executes 80, T3 executes 96. The additional passes have independent KV/GDN/convolution state. WorkspaceEntry, CrossPassMixer, conditional LoRA and contrastive orientation run in the native graph. See the source reports for exact configuration.

## Main paired pilot

| Metric | Conventional T1 | T2, omega 0.10 |
|---|---:|---:|
| Semantic correctness | 42/48 | 36/48 |
| Operational correctness | 36/48 | 28/48 |
| C99 operational | 10/12 | 8/12 |
| C++17 operational | 6/12 | 2/12 |
| Causal operational | 8/12 | 6/12 |
| Causal investigation coverage | 8/12 | 12/12 |
| Autonomy operational | 12/12 | 12/12 |
| Reasoning tokens | 156,898 | 130,410 |
| Time per operational success | 116.3 s | 180.1 s |
| Prefill / decode | 405.1 / 42.7 tok/s | 325.8 / 30.3 tok/s |
| Peak process VRAM | 7,540 MiB | 8,858 MiB |

96 generations, 48 paired executions, but only 24 distinct scenarios: the two generation budgets produced identical responses and scores. No inference infrastructure errors or truncation in this pilot. This is not 48 statistically independent scenarios. No tool failure occurred, so the autonomy result does not measure error recovery.

## Engineering findings and subsequent tests

- Calibration on six previously regressed cases: 42 new generations plus 12 reused controls; T3 omega 0.10 reached 5/6 semantic and 4/6 operational versus T1's 6/6 and 5/6. This selected subset cannot demonstrate semantic superiority over the ceiling-scoring baseline.
- Correcting the adapter's learned RMSNorm epsilon from 1e-6 to 1e-5 brought the observed WorkspaceEntry and CrossPassMixer outputs within 8.40e-8 relative L2 error of the F64 operator oracle and restored semantic correctness to 6/6; operational correctness remained 4/6.
- A guard at 8 times RMS preserved dominant channels; the best composition (T3, omega 0.10, corrected epsilon, guard, no thinking mask) scored 4/4 semantic, 3/4 operational and 2/2 causal coverage on four selected tasks versus T1's 4/4, 3/4 and 1/2. Time per operational success was 232.0 s versus 141.6 s for T1. These are equal aggregate operational scores with different successes, not equivalence.
- Mixed F16/F32 precision converted 370 matrices and retained 312 tensors in F32. The four task outcomes were unchanged; peak process VRAM fell by 100–110 MiB, but fixed-trajectory prefill/decode did not improve (367.69/24.85 versus 365.15/24.76 tok/s). The mixed candidate used 14.8% more reasoning tokens on these four tasks.
- The most promising published ternary profile, T2 omega 0.25 without guard and with corrected epsilon, scored 5/6 semantic and 4/6 operational versus 6/6 and 5/6 for T1. It used 48% fewer reasoning tokens with essentially equal time per operational success (131.6 versus 131.5 s), but gained one operational success and lost two.
- Same-token, same-geometry checkpoint restoration and tested request isolation were exact. Changing microbatch partitioning changed logits; the 31 versus 15+16 comparison used the same attention MMA specialization. No historical MTP-like state corruption was reproduced in these controls. This does not certify all geometries or establish the cause of every numerical difference.

## Independent Hard-18 transfer subset

Preselected three LiveCodeBench v6 and three HumanEval+ items from the published indices, before either arm generated outputs. GPQA and AIME were excluded because the exact original local dataset ordering could not be established. Both arms used greedy generation, thinking enabled, XHigh, original per-item output caps (5,120/4,096) and the same evaluator. No MTP/DSpark.

| Metric | T1 | T2 omega 0.25, no guard |
|---|---:|---:|
| Correct | 2/6 | 2/6 |
| Reasoning tokens | 17,559 | 19,480 |
| Total inference time | 433.5 s | 674.3 s |
| Time per success | 216.8 s | 337.1 s |
| Peak process VRAM | 7,526 MiB | 8,670 MiB |

Paired outcomes: both correct 2; both wrong 4; T1-only 0; T2-only 0. Three outputs in each arm exhausted the cap without a final answer. T2 used 10.9% more reasoning tokens and 55.5% more time, with 1,144 MiB more peak process VRAM. One evaluator uses exact textual comparisons despite a numeric tolerance in the task; the examined failing T2 output also had an independent algorithmic error exceeding the tolerance.

The original author reported 8/18 to 9/18 for T2 omega 0.25 in the full ternary Hard-18. Their MLX environment used different tokenization/template and MTP. Our test is a limited transfer evaluation, not a full reproduction or a refutation of their published score.

## Decision and limitations

No tested recurrent profile established a consistent net advantage over the conventional Bonsai in the local workloads. Improved causal investigation coverage is a genuine local gain; it did not offset the observed losses in operational correctness or efficiency. The evidence does **not** prove LoopCD is ineffective on all models, backends, or tasks. Selected regression cases, small independent programming subset, truncation, and engine/quantization/sampling differences limit generalization. Timings are hardware- and workload-specific, not universal throughput promises.

The researcher reports that the local laboratory was closed and 12.129 GiB recovered, with 507 protected paths unchanged and conventional X99 and MTP Build B smoke tests passing. The local Zstandard archive retains the adapter checkpoint, patches and evidence. Those closure artifacts were not uploaded to this publication and have not been independently verified here.

Future work is separate: native prefill/decode optimization, DSpark compatibility with Bonsai 2.5 (not yet established), and isolated NVDRIVER tests. No speed or quality claim is made for untested configurations.

## Evidence and reproducibility status

The eight final reports and two interim revisions below are the supplied Markdown reports, exported as text. Original local artifact paths and references are preserved for provenance; some links point to laboratory files or documentation not present in this GitHub publication. No weights, executable binaries, raw logit dumps, patch archive, raw result streams or private credentials are included. Full independent reproduction requires the archived source patches, exact runtime and raw manifests retained by the researcher. The summary and CSV are derived from the reports, not new measurements.

1. [Conventional pilot](reports/VALIDACAO_CONVENCIONAL.md)
2. [Regression calibration and neural audit](reports/AUDITORIA_REGRESSOES_LOOPCD.md)
3. [State and checkpoint audit](reports/AUDITORIA_ESTADOS_X99.md)
4. [Adapter fidelity and isolated interventions](reports/FIDELIDADE_ADAPTADOR_V31.md)
5. [Controlled composition](reports/COMPOSICAO_ADAPTADOR_V31.md)
6. [Mixed precision](reports/PRECISAO_MISTA_ADAPTADOR_V31.md)
7. [Published profile transfer and source audit](reports/REPRODUCAO_LOOPCD_PUBLICADO.md)
8. [Independent Hard-18 subset](reports/VALIDACAO_HARD18_X99.md)
9. [Interim revisions](reports/revisions/)

Upstream references: [loopedqwen pinned source](https://github.com/jasontitus/loopedqwen/tree/3a33fb49e9c5d08047de74299d9c49439a1d7e27), [v3.1 adapter card](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B/blob/689aa0f7a9ed2e07dae9e56843da45991111a3fa/README.md), [LiveCodeBench v6](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/819a13a5c0347c1bd2f5600a35bc9ac9695d461b/test6.jsonl), [HumanEval+](https://huggingface.co/datasets/evalplus/humanevalplus/tree/d32357cf319e50e9c8d8dab5ea876c72b0fd321b). No claim of endorsement by these upstream authors.
