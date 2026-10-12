# Universal weight interpretation for static tensor analysis

Research findings from [#56](https://github.com/RedHatResearch/aibom-security/issues/56) (Oct 2026): does a universal weight interpreter exist — or parts to assemble one from — for passive, weight-level provenance verification, and how do two arbitrary checkpoints compare?

**Short answer: no product provides it, but the design has converged, and the parts are assemblable.** Eight independent implementations land on the same architecture: a canonical role vocabulary plus per-family name→role mapping tables. What none publishes is that mapping as standalone, validated data — filling that gap is the work. For the pairwise question: canonicalize both checkpoints to role-keyed FP32 arrays and climb a cost-ordered ladder of checks; mixed formats are the normal case, and the output is a tagged verdict or an abstention.

## The problem

Weight signals for provenance need tensors addressed by *role* — q/k/v, gate/up/down, norms, router — not by checkpoint-specific names. Today every tool hand-writes that mapping per family. For a passive verifier (no torch, no full download, safetensors headers + HTTP Range fetches), the question is whether the mapping layer can be data instead of code.

## The convergent design (8 instances, read from source)

| Implementation | Form | License | Notes |
|---|---|---|---|
| [transformers](https://github.com/huggingface/transformers) v5 `conversion_mapping.py` | dict keyed by `model_type`, bidirectional by construction (`reverse_op` on every converter) | Apache-2.0 | ≈2.2k lines, ~85–90% pure rename data; ~30+ MoE model_types aliased onto ≈3 stacking patterns; high churn — pin a release, record the commit |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) [`tensor_mapping.py`](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/tensor_mapping.py) | alias lists per role | MIT | ~157 arches, ~600 roles; MoE-complete (`FFN_GATE_INP` router, `FFN_*_EXP`/`FFN_*_SHEXP`, MLA roles); duplicate raw names across roles need arch filtering; family↔alias links only in comments |
| [vLLM](https://github.com/vllm-project/vllm) `WeightsMapper` | rename + stack/unstack | Apache-2.0 | imports HF's `WeightRenaming` directly — literal convergence |
| [SGLang](https://github.com/sgl-project/sglang) `stacked_params_mapping` | dict | Apache-2.0 | |
| [TRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) `BaseWeightMapper` (`_torch/models/checkpoints/`) | weight-mapper classes | Apache-2.0 | replaced the older `tllm_to_externel_key_dict` mechanism |
| [exllamav2](https://github.com/turboderp/exllamav2) keymaps (`architecture.py`) | (old, new) pair lists | AGPL-3.0 | |
| [mergekit](https://github.com/arcee-ai/mergekit) `_data/architectures/*.json` | declarative JSON (100+ files) | Apache-2.0 | pre-layer/repeated/post-layer enumeration; roles target merging semantics |
| [modelDNA](https://github.com/AwaisAdilKhokhar/modelDNA) `arch/canonical.py` | regex tuples | Apache-2.0 | 8.7 KB, stdlib-only deps; MoE-blind; also serves GGUF names; its `io/gguf.py` is the passive-GGUF existence proof |

The vocabulary is stable across all of them: attention q/k/v/o, MLP gate/up/down, norms, embed/lm_head, and — where MoE is handled — router, experts, shared experts.

## What config.json determines vs what is only convention

The framing question — mapping as data vs code — resolves to a boundary:

| Determined by config.json / GGUF KVs | Only in converter/loader code or convention |
|---|---|
| family identity (`model_type`, `general.architecture`) → which table applies | fused-QKV split order (concat vs per-head interleave) |
| dims: hidden, layers, heads, kv-heads, intermediate, vocab, expert counts → expected shapes | gate/up interleave |
| norm type, RoPE presence | llama-family q/k permute (not recorded in-file; llama.cpp `conversion/llama.py:permute`, modelDNA un-permutes on read) |
| | tied vs duplicated lm_head serialization |
| | opt-in fusion flags, e.g. llama.cpp `--fuse-qkv` (Sep 2026) producing fused `attn_qkv` tensors with no file-level marker |

In practice the mapping is ~85–90% data (renames keyed by `model_type`); the residual is op-encoding entries plus conventions not recorded anywhere in the artifact, which must be carried as per-family metadata with provenance. This residual is why "universal interpreter" products keep shipping heuristics instead of tables — and why per-family validation against reference checkpoints is load-bearing.

## GGUF as a first-class input

The GGUF header carries lineage fields (`general.base_model.{id}.name/author/repo_url/doi`, `general.source.repo_url`), arch/dims/expert counts, and per-tensor offsets. modelDNA's `io/gguf.py` demonstrates passive comparison end-to-end: ranged reads plus numpy dequantization for F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K/Q2_K/Q3_K.

[MXFP4 and NVFP4](https://arxiv.org/abs/2606.09686) are now first-class 2026 formats (≥1,000 Hugging Face repos each, llama.cpp types 39/40; bit-exact conformance vectors exist), so they belong in scope rather than deferred. IQ* stays deferred.

Three caveats:

- The llama-family q/k interleave is converter convention (above).
- A gguf-py block-size bug (Q8_1, fixed Sep 2026) is a further argument for vendored, validated decode tables.
- [*Mind the Gap*](https://arxiv.org/abs/2505.23786) shows a full-precision model can be crafted to look benign while its GGUF-quantized derivative misbehaves. Quantized artifacts are therefore compared with per-quant-type error semantics and explicit uncertainty bands, never naive tolerance.

GGUF lineage KVs are untrusted leads, never evidence.

## Population: what the weights actually look like (Oct 2026)

Method: full census over the [cfahlgren1/hub-stats](https://huggingface.co/datasets/cfahlgren1/hub-stats) snapshot (2026-10-11, 3.14M repos, text-generation scope) — every repo classified by `config.json` `model_type`, with fallback to the parsed GGUF header architecture; naming schemes ground-truthed by reading safetensors headers of canonical bases. One caveat bounds every metadata count: declared lineage has 97.2% precision but only 68.5% recall ([Chen et al., ICSE 2026](https://chenbihuan.github.io/paper/icse26-chen-model-supply-chain.pdf), 378-model manual audit) — visible `base_model` tags are a lower bound on true derivation.

**Which base models get used.** The lineage graph's in-degree — which checkpoints are claimed as parents — is the demand signal for verification, because every child is a potential claim to check. Most-claimed parents of text-generation children (snapshot 2026-10-11):

| parent base model | children claiming it |
|---|---|
| [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 7,309 |
| [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | 3,424 |
| [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | 3,387 |
| [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 3,279 |
| [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 2,465 |
| [Gensyn/Qwen2.5-0.5B-Instruct](https://huggingface.co/Gensyn/Qwen2.5-0.5B-Instruct) | 2,159 |
| [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) | 1,891 |
| [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | 1,841 |
| [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | 1,827 |
| [meta-llama/Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B) | 1,599 |
| [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | 1,536 |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 1,494 |
| [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | 1,420 |
| [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it) | 1,416 |
| [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | 1,373 |
| [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 1,372 |
| [meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) | 1,230 |
| [mistralai/Mistral-7B-v0.1](https://huggingface.co/mistralai/Mistral-7B-v0.1) | 1,074 |
| [Qwen/Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) | 973 |
| [Qwen/Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B) | 973 |
| [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | 929 |

Version specificity lives in the parent, not the child: a Llama-3.1-8B-Instruct fine-tune has `model_type: llama`, which it shares with Llama 1, 2, and 3. Claims concentrate: of 196,279 documented first-parent claims (27,262 distinct parents), the top 25 parents carry 24.2% and the top 100 carry 43.2%. They are overwhelmingly llama-style architectures: one shared `model.layers.N.self_attn.{q,k,v,o}_proj` / `mlp.{gate,up,down}_proj` naming scheme, ground-truthed across `llama`, `mistral`, `qwen2`, `qwen3`, `gemma2/3/4`, `granite`, and `olmo2` headers (gemma adds pre/post-feedforward norms; qwen3 adds q/k norms — same table with additions).

**Counts by family** (`model_type`, GGUF-architecture fallback included; 2026-10-11/12):

| family | repos | verification subjects (documented children) |
|---|---|---|
| llama | 114,259 | 42,614 |
| qwen2 | 52,544 | 28,290 |
| qwen3 | 34,184 | 18,743 |
| mistral | 29,437 | 14,353 |
| gpt2 | 33,395 | 7,300 |
| gemma (2, 3, 3_text, 4, and v1) | 22,976 | 13,242 |
| qwen3_5 (all variants) | 8,536 | 7,106 |
| gpt_neox | 8,118 | 1,499 |
| phi3 | 4,112 | 1,565 |
| mixtral | 2,861 | 706 |
| gpt_oss | 1,938 | 1,060 |
| qwen3_moe | 1,779 | 1,035 |

The published studies agree on the shape. The [ATOM report](https://arxiv.org/abs/2604.07190) (~1.5k mainline models, download-weighted) finds Qwen's share of new fine-tunes rising from 1% (Jan 2024) to 69% (Feb 2026) while Meta's fell from 44% to 11% — the in-degree table above is the repo-count version of the same shift. [Hugging Face's State of Open Models, Summer 2026](https://huggingface.co/blog/state-of-open-models-summer-2026) counts 151,448 Qwen derivatives (2.6× Meta's footprint), 180–210 new Qwen-derivative repos per day, and gguf-library growth of +464% in 2026 — and warns that attention and downloads are different economies: 85.6% of models have fewer than 200 lifetime downloads, and 1.5% of repos carry 99.2% of downloads. This page reports repo counts and download mass separately for that reason.

**The dispatch gap, quantified.** After the GGUF-header fallback, the residual that cannot be dispatched on any family signal is small: in text-generation, ~10.5k repos with a config but no `model_type` or architecture, and ~0.4k with nothing at all. The large remaining "unclassifiable" bucket (39,954 repos, 34,791 of them parented) is **adapter-only repos** — LoRA/PEFT deltas, not checkpoints — which a weight-level verifier abstains on by design (`adapter_only`), not a mapping failure. GGUF mirrors are largely covered: their family lives in the GGUF header (`general.architecture`), readable in the first kilobytes. That is why GGUF as input (above) is a first-class requirement, not an edge case.

Context: 888,376 repos (28.3%) document a parent (finetune 40%, adapter 37%, quantized 21%, merge 2%); chains are shallow (67% depth-1); all relations are self-reported. Registry priority follows the table unit with demand weighting: the shared llama-style table plus GGUF-header dispatch covers the top of the in-degree table and the mirror fan-out; phi3 (fused `qkv_proj`/`gate_up_proj`) and the MoE families (mixtral `block_sparse_moe.experts.N.w{1,2,3}`, qwen3_moe `mlp.experts.N.*`, gpt_oss blocked MXFP4 with `router.bias`) are the next tables. The [sibling-similarity caution](https://arxiv.org/abs/2508.06811) and the 68.5% lineage-recall bound both argue for weight-level verification over metadata trust.

## Nobody escapes the mapping layer

A thesis that circulates in survey reports — that spectral/AWM/modelDNA-style methods "bypass naming entirely" — does not survive primary-source reading. [AWM](https://arxiv.org/abs/2510.06738) runs UCKA on role-identified `W_Q`/`W_K` and Hungarian/LAP alignment on `W_emb`; the spectral formulation indexes components $c \in \{Q,K,V,O,\dots\}$; modelDNA's sampling seed hashes the canonical role string. The 2026 direction-recovery literature is the same: [Witness Overlap](https://arxiv.org/abs/2609.31784) orients parent–child at ~95% using a third same-family witness — over role-aligned projection blocks. These methods bypass *parameter-space symmetry*, not role identification. Every solution contains the mapping layer, usually buried in inherited torch model code.

On the product side, [cisco-ai-defense/model-provenance-kit](https://github.com/cisco-ai-defense/model-provenance-kit) (Apr 2026, Apache-2.0) is the most mature comparable: 8 signals, a ~150-model reference DB, precomputed fingerprints, and a provenance constitution distinguishing identity/descent/merge/transform. Its role identification is heuristic (name-substring and regex) — the same mapping problem at the heuristic end, and further evidence that no one publishes the mapping as standalone validated data. Hugging Face's own Model Tree (2026) is relation-typed lineage metadata, self-declared and unverified: the claim layer, not the evidence layer.

## Comparing two arbitrary models

The pairwise use case — two arbitrary Hugging Face model IDs, decide whether B derives from A — resolves to: canonicalize both sides to role-keyed FP32 arrays, then run a cost-ordered comparison ladder:

1. **Identity guard** — sampled byte/value equality ⇒ rehost/identity match (cheapest decisive signal; LSB-level perturbations are a known functional-equivalence channel, [arXiv:2610.04319](https://arxiv.org/abs/2610.04319), so exact bytes are sufficient but not necessary).
2. **Block-0 / role-canonical value compare** — exact match on early-layer tensors; mismatch is expected for fine-tunes and never alone means no-match.
3. **Gate statistics** — per-role moment/spectral curves. Necessary, never sufficient: same-architecture independent training passes gates.
4. **Fine-structure distance** — ℓ_FT-style bands, sign-agreement, column-norm correlation: the discriminator between fine-tune deltas (small, structured) and independent training (large, white). The [sibling-similarity finding](https://arxiv.org/abs/2508.06811) warns the overlap band is real.
5. **Direction and structure** — [witness-based orientation](https://arxiv.org/abs/2609.31784) (needs a third same-family checkpoint), requantization-identity test (deterministic quantizers make direct derivation bit-exactly testable), MoE router Gram with expert alignment.

Verdicts carry transform tags and confidence bands: `match` (`quant`, `finetune`, `layer_pruned`, `upcycled`, `vocab_extended`, `tokenizer_swapped`, …), `no-match` (only with calibrated independence evidence), `related-uncertain` (siblings, unresolved direction, heavy-modification overlap band), `abstain` (reason code). **Abstain is not a pass** — only a positive verdict feeds a lineage entry. When role sets or shapes disagree outright — the common case for two arbitrary checkpoints — the early path is `no-match` on structural grounds or `abstain`, not best-effort matching.

| Divergence | Resolution |
|---|---|
| Different model_types | structural no-match or abstain — the first case an arbitrary pair hits |
| Quantized mirror | dequantize; per-quant-type error semantics; requantization-identity test |
| Pruned/extended layers | layer alignment over per-layer similarity; untouched anchors (embed, norms) |
| Width-pruned | subset matching over head blocks / row-column selection |
| Vocab extension | compare rows `[0, V_min)`; projections untouched |
| Token-ID permutation / different tokenizer | Hungarian recovery on shared-vocab rows / weight-only signal set |
| Fused QKV (incl. GGUF `attn_qkv` from `--fuse-qkv`), interleaved gate/up | split by head layout; ambiguous split convention → downgrade |
| Transposed weights | explicit detection before element-wise signals (silent breaker otherwise) |
| Dense→MoE upcycle | attention stack compares fully; experts vs parent FFN; router excluded |
| Same-architecture independent training | gate statistics do not separate; fine structure is the discriminator |

The adversary's constraint: a functioning derived model must preserve weight content up to architectural symmetries (permutation, paired sign/scale — published recoveries exist for each) and the storage error band. The irreducible ambiguities are the error bands and the heavy-modification band; those produce `related-uncertain`, not guesses.

## Limitations

- The verifier checks a *claimed* base; it does not discover undeclared lineage (corpus-side parent search is a different operating point — modelDNA's atlas and Cisco MPK's scan mode occupy it).
- Weight-level signals cannot see distillation-only derivation.
- Crafted mimicry — training an independent model into a target's fingerprint bands — is an open problem.
- Unsupported formats/quant types and low-confidence role mappings abstain with reason codes; an abstained pair is unverified, not cleared.

## Design direction

Vendored role tables harvested from upstream mapping sources, each entry carrying `source_commit`; role vocabulary = the converged set above plus MoE router/expert/shared-expert roles. Validation is per-family and load-bearing: a reference checkpoint's names must resolve every expected role exactly once with config-consistent shapes; anything else abstains with a diagnostic (transformers [#47031](https://github.com/huggingface/transformers/issues/47031) — a shape heuristic silently loaded transposed MoE experts — is the counterexample that rules out inference-from-shape). Family coverage is prioritized by `model_type` population. Formats: safetensors + GGUF (incl. MXFP4/NVFP4); pickle is refused as a security boundary. The loader-layer scope decision is still open on #56 — this page is the survey it rests on.

## Sources

Primary, read directly:

- [transformers](https://github.com/huggingface/transformers) `conversion_mapping.py` + issues [#47031](https://github.com/huggingface/transformers/issues/47031), [#47404](https://github.com/huggingface/transformers/issues/47404)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) `gguf-py/gguf/tensor_mapping.py`, `conversion/llama.py`; [GGUF spec](https://github.com/ggml-org/ggml) (ggml-org/ggml)
- Loader sources: [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang), [TRT-LLM](https://github.com/NVIDIA/TensorRT-LLM), [exllamav2](https://github.com/turboderp/exllamav2); [mergekit](https://github.com/arcee-ai/mergekit) `_data/architectures/`
- [modelDNA](https://github.com/AwaisAdilKhokhar/modelDNA) (code + [arXiv:2607.10617](https://arxiv.org/abs/2607.10617)); [Cisco MPK](https://github.com/cisco-ai-defense/model-provenance-kit) repo + docs
- [AWM](https://arxiv.org/abs/2510.06738) · [Mind the Gap](https://arxiv.org/abs/2505.23786) · [Witness Overlap](https://arxiv.org/abs/2609.31784) · [GrayShield](https://arxiv.org/abs/2610.04319) · [Anatomy of a 2M-model ecosystem](https://arxiv.org/abs/2508.06811) · [GGUF conformance vectors](https://arxiv.org/abs/2606.09686)
- Hugging Face `model_type` filter counts (2026-10-12) and [hub-stats](https://huggingface.co/datasets/cfahlgren1/hub-stats) snapshot (2026-10-11)

Triangulation: Chen et al., ["A First Look at Model Supply Chain"](https://chenbihuan.github.io/paper/icse26-chen-model-supply-chain.pdf) (ICSE 2026, DOI 10.1145/3744916.3773171; June 2025 snapshot, 540,838 relations) · [ATOM report](https://arxiv.org/abs/2604.07190) · [Hugging Face State of Open Models, Summer 2026](https://huggingface.co/blog/state-of-open-models-summer-2026)
