<p align="left"><img src="lab/mark.svg" width="64" alt="KernelDarwin branching K mark"></p>

# KernelDarwin

Compare kernel implementations by their paired timing samples, correctness checks and independent confirmation. The public LAB opens a recorded **CPU control**. The CUDA/Triton path requires a supported NVIDIA system and a separately collected record.

[Inspect the recorded CPU comparison](https://nazeeh111.github.io/KERNELDARWIN/#overview) · [Replay a CPU control](#reproduce-the-numerical-checks) · [CUDA validation status](docs/validation.md) · [Methodology](docs/methodology.md) · [Releases](https://github.com/nazeeh111/KERNELDARWIN/releases)

**Recorded CPU control · softmax 128 × 1024.** The 43.5% median latency reduction compares NumPy implementations in the retained arm64 run's 40-pair confirmation. CUDA performance is unmeasured in this example.

![Recorded arm64 CPU control for softmax, showing its paired timing evidence and verification ledger](docs/assets/v0.2.1/lab-desktop.png)

**v0.2.1 is a research preview.** The development host is an Apple M4. The release includes CPU controls, a fitted CPU intervention selector and a prepared CUDA/Triton execution path. See the [validation status](docs/validation.md) for the available CPU and CUDA evidence.

## Correct does not mean faster

The retained **softmax 128×1024** record separates three discovery comparisons from a selected candidate's independent 40-pair confirmation. The retained **sum 32×31** record passes the numerical gates for every candidate and still reports **no improvement**. These are the original 26 October 2026 CPU controls, not new measurements or GPU results.

<picture>
  <source media="(max-width: 600px)" srcset="docs/presentation/gates-mobile.png">
  <img src="docs/presentation/gates.png" alt="All 280 individual paired timing ratios and seven paired-bootstrap intervals share one speedup axis. Softmax has a separate selected-candidate confirmation. Sum passes numerical checks but none of its three candidates improves on the reference.">
</picture>

[Inspect and reopen the complete reader](docs/presentation/README.md) · [Download the source-bearing reader](https://raw.githubusercontent.com/nazeeh111/KERNELDARWIN/34adcf929d210f9766f642040c796badec2f0133/docs/presentation/kerneldarwin-cpu-reader.zip) · [Actual LAB](docs/presentation/workbench-desktop.png) · [Phone selection](docs/presentation/workbench-mobile.png)

A discovery interval clearing the 1.03 threshold does not by itself promote a candidate: selection must be followed by independent numerical and timing confirmation. The reference and candidates use their declared CPU implementations and precision contracts. These workload-specific timings establish neither a GPU gain nor added learned-selector benefit. The original negative results remain visible below and in the full retained dataset.

## One investigation, all the evidence

The shipped controls compare a higher-precision NumPy reference with batched float32-intermediate implementations within declared tolerances. They exercise the same record, correctness, paired timing, confirmation and learning components used by the CUDA path. They are **CPU software controls**, not evidence of GPU optimization.

The reproducible suite contains **24 workloads, 72 attempted interventions, four operation families and six shapes**, including strided inputs and no-improvement cases. Historical fused controls used a float32 reference despite their float64 labels; see the results erratum. Raw measurements, failed decisions, source identities and a trained model live in [the evidence directory](evidence/cpu-2026-10-26/). [Read the measured result and its limits](docs/results.md).

In the LAB, select an attempt to inspect its raw timing samples, correctness gates and source diff. Compare candidates on a shared speedup axis with their recorded uncertainty and measurement phase. Export unrounded timing CSVs, share a record and view, or press **⌘/Ctrl K** to search. [Design and verification scope](docs/lab-refinement.md).

![All recorded candidate intervals and linked selection](docs/assets/v0.2.1/evidence-comparison-1440.png)

The LAB lets you follow the useful questions: what was measured, which explanation remains plausible, what changed, and what passed independent confirmation? GPU timelines, utilization and rooflines stay unavailable when their required measurements are absent.

<p><a href="docs/assets/v0.2/workbench.mp4"><img src="docs/assets/v0.2/lab-desktop.png" alt="Watch the recorded CPU-control workbench demonstration" width="800"></a></p>

[Watch the v0.2 workbench recording](docs/assets/v0.2/workbench.mp4). The [original v0.1 demo](docs/demo/brag.mp4) is preserved. The v0.2 workbench introduced a redesigned interface with paired-sample inspection, linked candidate selection, accessible lineage, and source comparison. CPU control playback remains labeled; it is not live GPU optimization.

## Try the laboratory

Python 3.11 or later. Basic installation has no runtime dependencies or model-provider credentials.

```bash
git clone https://github.com/nazeeh111/KERNELDARWIN.git
cd KERNELDARWIN
python -m pip install .
kd doctor
kd lab
# Open http://127.0.0.1:8765
```

The public LAB is static and reads recorded JSON. It never compiles or executes uploaded code. Import a record or inspect the bundled controls. No public GPU execution service is exposed.

For actual local CPU controls:

```bash
python -m pip install '.[control]'
# Four current controls yield at least 12 observations across two families.
kd control --family softmax --shape 32 31 --store .runs/current
kd control --family softmax --shape 128 257 --store .runs/current
kd control --family sum --shape 32 31 --store .runs/current
kd control --family sum --shape 128 257 --store .runs/current
kd train --store .runs/current --device-kind cpu --output .runs/cpu-model.json
python -m unittest discover -s tests -v
```

CPU models cannot be used to choose CUDA interventions. [CLI and Python API →](docs/usage.md)

## Reproduce the numerical checks

A timing record has two kinds of evidence. You can regenerate the NumPy inputs
and compare every output again. You can also recompute the decision from the
saved timing pairs. Only a new measurement can tell you how fast this computer
runs the workload now.

After installing `.[control]` from this checkout, run a strided CPU control and
pass the printed `record` path to `kd replay-control`. This shell example
captures that path automatically.

```sh
record=$(kd control --family softmax --shape 19 17 --stride 2 --seed 13 \
  --repeats 20 --store .runs/current |
  python -c 'import json, sys; print(json.load(sys.stdin)["record"])')
kd replay-control "$record"
```

Each of three row batches faces the same six inputs. A selected candidate also
faces a fresh input generated from its recorded seed. In the report, inspect
`attempts` for the actual maximum errors, `confirmation` for the held-out input
digest when present and `recorded_pairs_reanalyzed` for the sample count. A
matching replay can still say `no_improvement`. It takes **zero new timings**.

The October archive predates these input digests. Keep its results separate
from current controls. [How replay works and how to open older records](docs/usage.md#replay-a-cpu-control).

## Run the CUDA path

**Requires Linux, an NVIDIA GPU with compute capability 8.0 or newer, a compatible driver, PyTorch and Triton. This path has not been executed on the release host.** Optional dependencies are version-bounded; inspect `kd doctor` and your platform's PyTorch installation requirements.

```bash
python -m pip install '.[cuda]'
kd doctor
kd investigate --family softmax --shape 128 1024 --max-candidates 6 --trace --store .runs
kd validate .runs/RECORD_ID.json
# Export only after correctness + discovery + independent confirmation pass:
kd export .runs/RECORD_ID.json --output optimized.py
```

The authored templates cover these finite-input, two-dimensional workloads:

| Family | Declared semantics | Initial configuration search |
|---|---|---|
| `sum` | Last-dimension reduction | Row block size and warp count |
| `softmax` | Stable row softmax | Row block size and warp count |
| `layernorm` | Row normalization, population variance, configurable epsilon, no affine parameters | Row block size and warp count |
| `fused` | `relu(float32(x) * 1.5 + 0.25)`, cast to input dtype | Element tile size and warp count |

Supported dtypes: float32, float16, bfloat16. Positive strides, nonempty shapes, at most 8,192 columns. No autograd/backward contract, arbitrary CUDA source, matmul optimizer or whole-model replacement is claimed. These are inference adapters. The exported callable enforces the verified shape, dtype, strides, device and source identity.

GPU timing uses warmup, synchronization, randomized paired baseline/candidate ordering, and repeated CUDA events. Compilation/first dispatch is reported separately. Promotion requires reference correctness, a bootstrap lower speedup bound above 1.03, then a fresh-input confirmation. `torch.compile` is measured separately when available. Memory safety remains unverified until independently checked with the supported [sanitizer procedure](docs/usage.md#memory-safety-and-profiling). A constrained subprocess runs only finite authored templates, with a timeout and an environment allowlist; it is not a hostile-code sandbox.

[An attention application benchmark](examples/attention.py) integrates an exported softmax into `QKᵀ → softmax → V` and compares eager, compiled and optimized application paths. It requires a real accepted CUDA export. **No application-level GPU result has been collected.**

## From hypothesis to intervention

![Implemented experiment workflow and future causal evidence boundary](docs/assets/workflow.svg)

The current selector is a compact contextual ridge model with an uncertainty bonus. It learns from recorded rewards, failure outcomes and experiment costs. Offline evaluation holds out whole families and shapes, compares random selection, fixed rules and sequential Gaussian-process Bayesian selection, and ablates workload context and uncertainty. CPU replay results do not establish the GPU research question. Standard Triton autotuning and existing agent baselines still require an actual matched CUDA study.

Hypotheses preserve evidence, missing measurements and falsifiers. The preview does not update them into proven causes merely because one candidate is faster. Diagnosis-conditioned learning, profiler-feature ablations and hardware holdouts remain research work. [Prior art and licensing →](docs/prior-art.md)

## Build on it

- [Install, CLI/API, export and troubleshooting](docs/usage.md)
- [Benchmark credibility and semantic contracts](docs/methodology.md)
- [Research question, comparisons and limits](docs/research.md)
- [Selector features, training and evaluation](docs/selector.md)
- [Architecture](docs/architecture.md) and [contributing](CONTRIBUTING.md)
- [License](LICENSE), [citation](CITATION.cff), [release notes](CHANGELOG.md)

CPU CI validates contracts and distributions. GPU validation is a manual workflow requiring an explicitly provisioned trusted self-hosted runner; this project supplies no paid compute. Open an issue with a reproducible record, workload specification and environment when reporting a problem. Do not include private data or credentials.

Apache-2.0 · Copyright 2026 Nazeeh Abdul-Hadi

### Promotion evidence

`kd promotion path/to/record.json` reports recomputed candidate eligibility. CUDA
promotion now requires passing candidate correctness, both eager **and correct
compiled** paired comparisons during discovery, and fresh held-out correctness
and comparisons against both alternatives after selection. Missing or incorrect
compiled evidence is inconclusive, not an eager-only accepted winner. Legacy
accepted CUDA records without this evidence cannot validate or export under this
policy; their original files are not rewritten. CPU controls retain only their
explicit named-reference scope and never export CUDA kernels.

The public `kerneldarwin.promotion.promotion_decision(record, candidate_id)` is
CPU-testable and does not mutate inputs. It recomputes statistics, checks fresh
seeds/layouts, and checks typed workload/configuration/device/environment/source
and evaluator-implementation bindings. JSON consistency does **not** authenticate
execution or make externally supplied measurements trustworthy. Eligibility does
not imply sanitizer validation, generalization, application speedup or safety.
Records and callable exports publish complete bytes without overwriting an
existing path. Failed staging can be retried; a post-publication cleanup warning
means the complete final exists and names the owned leftover staging file.

Current main remains the CUDA/Triton investigation product. PR 1's Metal/MLX
workload studies are a separate branch, not included or validated by these CPU
checks. Compiler presence on a Mac does not provide the main CUDA evaluator.
