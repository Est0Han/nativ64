# Cooperative wave64 on subgroup32

`io::prepare_stage_wave` first keeps the existing translation when its exchanges are
already proved converged. The fallback handles wave64 compute and mesh programs whose
first-lane reads or scalar branch votes occur in divergent regions. A subgroup-local
operation would see only half of the console wave; putting a workgroup barrier directly
in that region could leave another console wave waiting on a different path.

The fallback restores scalar, wave-wide control flow and executes one console wave at a
time. Every workgroup invocation follows the selected wave's scalar path, including its
loops and returns. Its launched lanes supply cross-lane values; dormant waves participate
in the barriers. An additional selected-wave guard limits observable vector effects even
when the program changes EXEC to all ones. `LocalInvocationIndex / 64` and `% 64` identify
console waves and lanes. No physical subgroup lane ordering or independent subgroup
forward-progress assumption is used.

## Why the barriers converge

The stage supplies workgroup-uniform user data and compute group IDs. Mesh wave info uses
the uniform scheduler index. Scalar memory loads elect one invocation's complete result.
Vector-to-scalar lane reads exchange the selected wave's value. Mask SCC is resolved to a
scalar vote before copies or phis can hide its provenance. Thus every scalar branch and
loop iteration has the same decision in every participating invocation. Branch promotion
also recomputes vector guards: a formerly lane-wise branch cannot leave a stale EXEC proof.

For groups larger than 64, the gate excludes device-memory stores, atomics and all LDS
accesses except register swizzles. No wave in such a program can observe a write by another
wave or wait for it through memory, so executing the waves successively is valid. Explicit
console barriers in this restricted read-only program carry no communication and can be
removed. Mesh exports stay in per-invocation private output variables; their existing
workgroup rendezvous and `OpSetMeshOutputsEXT` remain after all console waves finish.
The selected wave's leader writes the allocation word. Groups of at most 64 need no
inter-wave scheduling restriction and retain their console barriers.

## ISA operations

| Operation | Cooperative result |
|---|---|
| `v_readfirstlane_b32` | First set EXEC bit in console order; lane zero's source for empty EXEC. |
| `s_cbranch_execz/execnz`, `s_cbranch_vccz/vccnz` | Selected wave's full-mask vote, followed by the instruction's polarity. |
| `s_ff1_i32_b64` | First bit in the reconstructed low/high words, or `0xffffffff` for zero. |
| `s_bcnt1_i32_b64` | Sum of the two reconstructed word popcounts. |
| `v_readlane_b32` | Source at the console address's low six bits, including EXEC-disabled lanes. |
| Proved integer reduction/scan | Selected wave's 64 source values, with the operation's identity and console prefix bounds. |

Full-mask consumers (selectors, scalar operations and branches) must read the low and high
words of the same original mask. Dword copies may relocate the words, but mixing masks,
swapping halves or replacing one half with a constant is refused. Paired phis must preserve
this relationship on every incoming edge. Proved register spill slots retain the exact
scalar source written into each slot. Operations that explicitly reconstruct each
console word for a ballot retain their separate word provenance checks. The scheduler's
selected-wave predicate guards vector instructions; scalar EXEC save/write operations keep
all 32 bits of untyped SGPR results.

Mask consumers must retain canonical console low/high word provenance. Half-word votes,
mask ranks, absent-lane reads, reductions in partial waves and unproved floating point
reassociation remain refused. The existing pixel/vertex partial-wave model and other
subgroup widths are unchanged. The RDNA2 opcode contracts above agree with the execution
model described in the local `xcl-mirror/docs/wave64-on-wave32.md`; no reference code was
copied.

## Storage and validation

The cooperative scratch is one reusable source dword per workgroup invocation and two mask
words: **`4 * workgroup_lanes + 8` bytes**, at most 4104 bytes for 1024 invocations. The
scheduler adds one private dword per invocation. Tests inspect the emitted array sizes
through 1024 invocations; these are static storage measurements, not GPU memory or timing
measurements. Barriers retire readers before arrays are reused, including successive
first-lane reads on the existing exchange path. The fallback repeats scalar work for each
console wave and adds barriers; its performance has not been measured.

Validation uses synthetic LLVM-assembled instructions, the CPU wave evaluator, `spirv-val`
and llvmpipe. Cases include high-only and empty masks, lanes 0/31/32/63, an empty `s_ff1`
feeding `v_readlane`, both EXEC/VCC branch polarities, scalar SCC, loops with different wave
inputs, integer reductions and prefixes (including signed extremes and overflow), quad/row
addressing and conservative stage gates. Workspace tests, stable rustfmt and all-target
clippy with `-D warnings` pass.

The full corpus is checked with `nativ64-shader --spirv --stats --subgroup 32`, in sorted,
sequential batches of at most 600, under `nice -n 19`. Validation uses a distinct temporary
directory per run to avoid scratch-file collisions with other workers. Coverage figures
below compare `af494a4` with the cooperative lowering.

| First dependence of refused programs | Before | After |
|---|---:|---:|
| mesh: first active lane | 363 | 11 |
| mesh: wave-wide branch | 217 | 0 |
| cs: first active lane | 84 | 16 |
| cs: read of another lane | 18 | 3 |
| cs: wave-wide branch | 10 | 0 |
| cs: reduction over the wave | 9 | 5 |
| cs: lane count of a mask | 7 | 3 |
| cs: first lane of a mask | 2 | 0 |
| **Total** | **710** | **38** |

These count the first dependence of a refused program, rather than individual instructions.
The remaining mesh refusals need mask-word/SCC provenance beyond the current proof. Compute
also retains programs requiring inter-wave memory communication or floating point
reassociation. Removing a wave refusal can expose a separate unsupported instruction;
it does not by itself establish a newly validated translation.

| Stage | Validated before | Validated after | Change |
|---|---:|---:|---:|
| cs | 1228 | 1295 | +67 |
| mesh | 5877 | 6360 | +483 |
| ps | 4143 | 4143 | 0 |
| vs | 1117 | 1117 | 0 |
| **Total** | **12365** | **12915** | **+550** |

Measured over all 19101 blobs in 32 batches. Each batch retains the same IR/structured
counts and loses no stage's validated translations. Translated and validated stage counts
are equal throughout; `spirv-val` reports no invalid standalone, synthetic-pair or real-pair
module in either run. The decrease of 672 wave refusals yields 550 additional validated
translations; the others expose unrelated translation gaps. This is compiler/validation
coverage, not a runtime test of corpus shaders. Vulkan execution tests use synthetic inputs.
