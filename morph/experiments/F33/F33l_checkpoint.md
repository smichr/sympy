# F33l — Retain prefixes only where repeated use justifies the cost

2026-12-20. AI-assisted GPT-6.2. Standalone research prototype; no
production SymPy modifications or public API changes.

## Question and provenance

Continue from published F33k code on smichr/sympy:morph
2a5115f7aec03ea4aed427a9920cbef551cb167f (f33k.py blob
91a8c824370b788d307c47ad29a78249146a5afc) and smichr/ChatGPT:main
c99c408fded095f925c9c8087fb2b7bbae1de292. Same reconciled source package,
SymPy 1.15.0.dev0+g842f2ae, tree d0c9c62c19c456cfaf284a66cf0ec4b942c9ad65,
Python 3.13.5. Actual F33k split-prefix is the reference, not a rewritten
baseline. Its audit rerun is byte-identical to the published F33k_audit.log
(blob 5c3eca087b057644e6f68a42921312ecb904c996).

F33k shared a single exact immutable prefix across provisional, shape and
resolved native key spellings within a map. Can its first hash and copying
also be avoided across maps? Retention must pay for itself, especially when
the targets change; narrow terms should not be required to pay a per-term
tax for an optimization they cannot use.

## Representation and proof

A term's retained flat factors depend only on the acquired immutable source
term and the exact positions deleted by the current outer substitutions.
Neither numerical replacement values nor child Add results belong to this
certificate. F33i's exact sparse seek still establishes the current
positions every time (the binary-probe bound is unchanged). Apply the
current numerical powers/coefficient, including zero short-circuit, before
consulting retention. A tuple of integer positions compares exactly; hash
equality is never proof. Different local/global key sets can delete
identical positions, in which case the same prefix is valid. Dense cases
decline this optimization and follow F33k. This proof does not assume
that changing a child keeps its shape.

A node gains an optional dictionary only upon actual demand: at most one
entry per visited source term with a successful inherited SplitKey
certificate, holding (exact deletion positions, immutable K.Prefix or None).
No global interning, per-factor index, retained child expression, value,
result, or history of multiple views. Candidate scope requires source flat
width >= K.WIDTH-1, Add children, and F33i's sparse-seek bound. K's actual
split eligibility and inherited Add certification are unchanged. The width
gate is a conservative heuristic, not a mathematically optimal crossover.
A matching prefix is borrowed with a separate tail list. If a child
collapses to a singleton, inserts factors, or otherwise changes shape,
join the exact prefix with the actual remainder for the original full
normalization fallback. A short certified key after tail collapse uses
the ordinary tag. Only successful demanded splits can update an entry.
Zero, strict full coverage, fallback, dense or uncertified demands do not
replace a prior entry; the next sparse demand always rechecks exact
positions. Counters distinguish borrowing from borrowing all the way to
a SplitKey (first-prefix hash avoided), and source span copies avoided
from ordinary publication or loss of inherited shape.

Policies:

- split-prefix: unmodified actual F33k.
- transient: F33l control, same outer path and split spelling, never stores
  or probes a retained prefix.
- retain: store on first successful certified demand. A changed edit tuple
  replaces the previous entry, never grows the number of entries.
- repeat: first successful demand for positions leaves a small marker only.
  Second matching successful demand promotes to a Prefix; subsequent demands
  borrow it. A changed successful demand replaces the prefix with a marker.
  This is "consecutive successful certified demand", not every call.
- adaptive: remain on the actual K.Session.run until a completed map has
  both sparse outer seeks and split prefix hash establishments. Then use
  repeat on future maps. This coarse demand signal can be a false positive
  for eligible same-term prefix retention; it is only policy selection,
  never a proof. All individual entries still pass the exact certificate
  gates. No graph walk, no added per-term dispatch on narrow sessions
  that never promote. First wide map intentionally cannot retain a prefix,
  second can record markers, third can retain, fourth can borrow. This
  trades one more demand for avoiding any retained entries on a one-map
  session and avoiding the experimental path on non-promoted sessions.

Session run and sparse outer routines are copied experimentally to compare
real baseline behavior and the control, not a proposal to duplicate them
in production.

## Verification

Random verification: 600 + 600 + 150 sets (last cache disabled), 6,200 +
6,200 + 1,550 maps per policy. All 55,800 comparisons structurally match
actual K split-prefix across four F33l policies. Per policy: 1,880 strict
and 12,070 partial maps; no fallback in the random sets. Public ordinary
subs: 55,780 structural matches and 20 exact QQ-polynomial-equivalent
relaxed differences (five distinct maps). Source srepr is unchanged.
100 wider sets, 713 maps each, 2,852 more structural comparisons with
both K and ordinary subs: 58,652 combined random/wide comparisons with K.
Focused audit 441 maps per policy, 1,764 structural comparisons against
both references in each cache state. Direct temporal oracle 18 maps per
policy per cache state, with exact retained tuple and hash validation for
all live prefix entries; includes same deletions with different local
keys, changing edits, outer zero, child zero, collapse/singleton,
dense decline, strict coverage, re-entry after old edit, bounded slots,
alternating edits without retained tuples, and non-promoting narrow
sessions. The baseline key oracle is the unmodified K audit. Unsupported
mappings, evaluate/distribute false, constructor postprocessor and
unsupported source fallback checked. No full SymPy suite.

## Timing

Full map-sequence median milliseconds. Clear caches, rotate policy order
on each repeat. Cold includes acquisition; retained starts with first
map untimed then clears caches/counters. Every timed map structurally
matches K and ordinary subs. The original core comparisons were performed
before introducing adaptive; explicitly select the four core modes to
reproduce them. Adaptive has its own interleaved control runs. All widths
and map counts are synthetic stress tests except the reported example;
do not generalize these gains to arbitrary public subs.

### Core cold, five medians

| Workload | split-prefix | transient | retain | repeat |
|---|---:|---:|---:|---:|
| reported/partial/12 | 23.0509 | 24.1598 | 24.6695 | 27.3506 |
| tiny/60/2/12 | 24.2804 | 25.9605 | 26.8652 | 24.8063 |
| nested/500/12 | 8.2730 | 8.9940 | 9.0862 | 9.3147 |
| cancel/500/12 | 7.0275 | 7.6381 | 7.2944 | 8.1041 |
| pair/500/12 | 16.7619 | 16.2247 | 16.8001 | 15.6925 |
| survive-sparse/500/12 | 4.8723 | 4.7956 | 4.9268 | 5.0487 |
| factor-width/8/24/12 | 8.3968 | 8.5583 | 9.0437 | 8.2474 |
| factor-width/128/24/1 | 7.6059 | 8.8613 | 6.5306 | 7.3627 |
| factor-width/128/24/2 | 9.5520 | 8.1714 | 7.9602 | 12.2775 |
| factor-width/128/24/12 | 17.8425 | 18.3269 | 17.0515 | 16.5285 |
| factor-tail/128/24/12 | 26.3320 | 25.8239 | 21.4020 | 22.5850 |
| factor-edit/128/24/12 | 22.9276 | 25.4074 | 23.3748 | 23.9848 |
| factor-changing/128/24/12 | 27.9716 | 24.3590 | 26.7903 | 24.7864 |
| factor-alternate/128/24/12 | 25.4360 | 24.5065 | 23.2142 | 23.5260 |
| factor-mixed/128/24/12 | 24.4812 | 25.0859 | 25.7072 | 25.3229 |
| factor-dense/24/8/6 | 3.2173 | 2.4597 | 2.4904 | 3.5538 |

### Core retained, five medians

| Workload | split-prefix | transient | retain | repeat |
|---|---:|---:|---:|---:|
| reported/partial/12 | 19.3247 | 20.5019 | 21.4694 | 21.3535 |
| tiny/60/2/12 | 21.0127 | 26.3838 | 24.5439 | 25.1321 |
| nested/500/12 | 1.7920 | 1.8838 | 1.9118 | 1.8896 |
| cancel/500/12 | 0.4604 | 0.4519 | 0.4518 | 0.5291 |
| pair/500/12 | 0.8514 | 0.9417 | 0.8681 | 0.8195 |
| survive-sparse/500/12 | 0.7830 | 0.7919 | 0.9227 | 1.0936 |
| factor-width/8/24/12 | 8.6712 | 8.1239 | 9.1955 | 10.6414 |
| factor-width/64/24/12 | 10.5612 | 11.8021 | 8.8500 | 12.0970 |
| factor-width/128/24/12 | 12.9593 | 14.1664 | 13.6626 | 10.7594 |
| factor-width/256/24/12 | 16.8553 | 26.3983 | 21.2526 | 13.8699 |
| factor-tail/128/24/12 | 18.9086 | 20.0256 | 17.0871 | 18.1164 |
| factor-tail/256/24/12 | 25.4088 | 25.1660 | 17.7016 | 17.7849 |
| factor-edit/128/24/12 | 14.9490 | 15.4876 | 14.3896 | 12.8306 |
| factor-changing/128/24/12 | 18.5290 | 17.8816 | 14.4812 | 21.0415 |
| factor-alternate/128/24/12 | 16.0876 | 16.8414 | 16.3967 | 16.9814 |
| factor-mixed/128/24/12 | 16.8804 | 18.5866 | 16.3449 | 20.6663 |
| factor-early/128/24/12 | 13.6902 | 14.6244 | 12.2413 | 10.0709 |
| factor-diverse/128/24/12 | 14.6486 | 13.4220 | 10.7914 | 11.9367 |
| factor-dense/24/8/6 | 1.3245 | 1.2792 | 1.2945 | 1.3331 |

### Core retained recheck, nine medians

| Workload | split-prefix | transient | retain | repeat |
|---|---:|---:|---:|---:|
| reported/partial/12 | 19.1667 | 20.4409 | 19.0978 | 19.7231 |
| tiny/60/2/12 | 20.9813 | 20.8520 | 19.7731 | 19.4059 |
| factor-width/128/24/12 | 13.6057 | 14.8304 | 11.1371 | 11.4837 |
| factor-tail/128/24/12 | 21.1430 | 19.2458 | 18.8221 | 17.9731 |
| factor-edit/128/24/12 | 13.9665 | 14.4632 | 11.9981 | 11.3881 |
| factor-changing/128/24/12 | 14.1629 | 14.7096 | 13.5918 | 15.3211 |
| factor-alternate/128/24/12 | 15.3188 | 14.8236 | 14.8798 | 14.6906 |
| factor-mixed/128/24/12 | 14.9937 | 16.1251 | 14.1794 | 15.8025 |
| factor-diverse/128/24/12 | 15.3489 | 14.8448 | 11.5716 | 10.2024 |
| factor-dense/24/8/6 | 1.8638 | 1.7682 | 1.5516 | 1.4812 |

## Work avoided

Profiles start with the first map untimed, then clear counters; adaptive
can promote in that first map but has not yet established any retained
prefix. Profile counts are not wall-clock evidence. Width 128 one-tail:

| Policy | Total calls | Primitive calls | Basic.__hash__ calls | Basic.compare calls | First prefix hashes | First prefix factors hashed | Cross-map borrows |
|---|---:|---:|---:|---:|---:|---:|---:|
| split-prefix | 111349 | 107816 | 39552 | 9312 | 288 | 37152 | 0 |
| transient | 112213 | 108680 | 39552 | 9312 | 288 | 37152 | 0 |
| retain | 74197 | 70664 | 2400 | 9312 | 0 | 0 | 288 |
| repeat | 77491 | 73958 | 5496 | 9312 | 24 | 3096 | 264 |
| adaptive | 80767 | 77234 | 8592 | 9312 | 48 | 6192 | 240 |

Retain avoids 37,152 first prefix hash factor visits and source-span
copies, repeat 34,056, adaptive 30,960. All modes still establish an
exact native key digest for each tail and perform ordinary expression
publication; 9,312 comparisons unchanged. Immediate retention reduces
all profiled calls by 33.4% versus K and Basic.__hash__ calls by 93.9%.
Adaptive reduces all calls by 27.5% and Basic hash calls by 78.3%.
Actual transient and K have identical Basic hash/compare counts,
isolating the benefit of retention from the experimental code layout.
On changing-target width128, K has 288 first prefix hashes, retain
264 (24 borrows from repeating the untimed first map), repeat/adaptive
288 (zero borrows). Exact retained prefix proof does not speculate
about future views, and neither repeat policy caches multiple edited
variants. The changing-target profile confirms extra marker work
without a hash benefit. Narrow #22240 Basic hash/compare counts stay
18,470/6,992; adaptive never promotes and invokes the actual K kernel.
The adaptive dispatch overhead is per map, not per visited term.

## Memory

Prebuilt source, incremental retained/peak KiB after three repetitions,
same measurement procedure as K (GC and cache clear before measurement
and when sampling retained state). Entry census is taken after the memory
measurement, and is (slots, live Prefix objects referenced by slots,
factor references in them). Counts of references do not imply copies of
immutable Basic objects.

| Workload | split-prefix | transient | retain | repeat | adaptive |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 134.26/447.03 | 134.26/444.93 | 134.23/444.91 | 134.20/444.88 | 134.26/446.51 |
| factor-width/8/24/12 | 87.17/281.09 | 87.12/281.89 | 87.11/281.88 | 87.11/281.88 | 87.18/281.16 |
| factor-width/128/24/1 | 323.39/433.12 | 323.36/433.18 | 353.30/435.91 | 325.81/435.88 | 323.40/433.18 |
| factor-width/128/24/2 | 323.37/450.96 | 323.36/451.22 | 353.40/454.04 | 353.30/453.95 | 325.83/453.72 |
| factor-width/128/24/12 | 324.12/561.93 | 324.14/562.79 | 354.15/565.61 | 354.12/565.61 | 354.12/565.47 |
| factor-width/256/24/12 | 569.12/914.90 | 569.14/916.04 | 623.15/918.59 | 623.12/918.55 | 623.13/918.66 |
| factor-tail/128/24/12 | 380.16/724.25 | 380.18/725.02 | 410.19/727.59 | 410.16/727.59 | 410.16/727.74 |
| factor-edit/128/24/12 | 324.12/563.02 | 324.14/564.16 | 355.10/567.82 | 355.07/567.82 | 355.08/566.65 |
| factor-changing/128/24/12 | 324.18/563.50 | 324.20/564.40 | 355.14/568.21 | 327.84/568.18 | 327.82/567.00 |
| factor-alternate/128/24/12 | 324.18/563.46 | 324.20/564.38 | 355.13/568.18 | 327.84/568.15 | 327.82/566.97 |
| factor-mixed/128/24/12 | 329.05/558.02 | 329.08/558.87 | 359.59/561.88 | 335.66/561.88 | 335.67/561.52 |
| factor-diverse/128/24/12 | 329.02/554.14 | 329.05/554.91 | 359.06/557.45 | 359.03/557.42 | 359.04/557.52 |

Width128 one map: 323.39 -> 353.30 KiB retained with immediate
retention (24 live prefixes, 3,096 factor references), repeat 325.81
(24 markers, zero prefixes); adaptive 323.40 (no entries). Two maps:
repeat already holds 24 prefixes, adaptive has only markers.
Twelve identical outer-edit maps: 324.12 -> 354.12 KiB adaptive
(+9.3% retained, +0.6% peak), like repeat and retain, with 24 Prefix
objects and 3,096 factor references. Changing or alternating targets:
324.18 -> 327.82 KiB adaptive (+1.1% retained), while retain keeps
24 wide prefixes (355.14 KiB changing, 355.13 alternating). Mixed
targets: 3 live prefixes out of 24 slots for repeat/adaptive vs 24
for retain; adaptive 335.67 vs K 329.05 KiB. Narrow #22240: 134.26 KiB
retained for K and adaptive, no slots/prefixes. Marker slots can remain
until another certified demand or until session destruction; this is
bounded by demanded terms, not currently affected terms.

## Adaptive control results

### Cold, nine medians

| Workload | split-prefix | retain | repeat | adaptive |
|---|---:|---:|---:|---:|
| reported/partial/12 | 29.1226 | 31.9842 | 30.9749 | 31.6017 |
| tiny/60/2/12 | 27.9428 | 33.6724 | 33.5892 | 29.1523 |
| factor-width/8/24/12 | 10.6605 | 11.9142 | 11.0453 | 10.7182 |
| factor-width/128/24/1 | 8.5371 | 9.9788 | 9.0420 | 9.3764 |
| factor-width/128/24/2 | 9.9760 | 9.7040 | 9.8811 | 10.9934 |
| factor-width/128/24/12 | 21.1115 | 21.3881 | 19.4101 | 19.9089 |
| factor-tail/128/24/12 | 28.7935 | 25.6685 | 24.9504 | 24.4300 |
| factor-changing/128/24/12 | 26.3123 | 27.3804 | 26.4442 | 28.1352 |
| factor-alternate/128/24/12 | 26.7553 | 23.5424 | 24.0971 | 27.4185 |
| factor-mixed/128/24/12 | 26.9360 | 29.7264 | 29.4824 | 27.1803 |

### Retained, nine medians

| Workload | split-prefix | retain | repeat | adaptive |
|---|---:|---:|---:|---:|
| reported/partial/12 | 22.2395 | 23.2985 | 22.8412 | 21.6504 |
| tiny/60/2/12 | 22.5267 | 22.9485 | 26.9701 | 21.7075 |
| nested/500/12 | 1.9851 | 1.9184 | 2.0446 | 2.0086 |
| cancel/500/12 | 0.4628 | 0.5521 | 0.4807 | 0.5941 |
| factor-width/8/24/12 | 9.2226 | 8.7881 | 7.6084 | 8.0936 |
| factor-width/128/24/12 | 15.7551 | 11.5075 | 10.8981 | 11.5991 |
| factor-width/256/24/12 | 17.5617 | 12.6556 | 14.0513 | 13.3912 |
| factor-tail/128/24/12 | 19.9819 | 17.3834 | 19.3735 | 18.4787 |
| factor-tail/256/24/12 | 29.1575 | 17.0165 | 20.5669 | 20.8080 |
| factor-edit/128/24/12 | 14.9484 | 11.2294 | 12.1322 | 12.0311 |
| factor-changing/128/24/12 | 15.1065 | 17.3279 | 16.6955 | 15.5162 |
| factor-alternate/128/24/12 | 16.8702 | 14.8124 | 16.5719 | 15.4719 |
| factor-mixed/128/24/12 | 16.4116 | 16.8448 | 17.4606 | 18.9815 |
| factor-diverse/128/24/12 | 15.3712 | 10.8692 | 10.8376 | 11.1915 |

Separate public comparison, retained, five medians: reported/partial/12,
ordinary 942.8122 ms, xreplace 42.7720 ms, K 19.9066 ms, adaptive
20.2311 ms (46.6x ordinary, 2.11x xreplace). Not a new gain on the
original report; K and adaptive take the same unpromoted K path.

## Decision and limitations

Core recheck: one-tail width128 13.6057 -> 11.1371 retain and
11.4837 repeat (1.22x/1.18x). Two-tail 21.1430 -> 18.8221/17.9731.
Repeated outer edit 13.9665 -> 11.9981/11.3881. Changing targets
14.1629 -> 13.5918/15.3211: no consistent win, extra marker work with
no borrows. Adaptive retained recheck: width128 one tail 15.7551 ->
11.5991 (1.36x); width256 17.5617 -> 13.3912 (1.31x); width256
two tails 29.1575 -> 20.8080 (1.40x); repeated edit width128 14.9484 ->
12.0311 (1.24x); diverse width128 15.3712 -> 11.1915 (1.37x).
Two-tail width128 improvement smaller (19.9819 -> 18.4787).
Changing and mixed targets 15.1065 -> 15.5162 and 16.4116 -> 18.9815:
do not claim universal improvement. Cold adaptive width128 12 maps
21.1115 -> 19.9089, two-tail 28.7935 -> 24.4300; single/two maps no
clear gain. Narrow results fluctuate, including 8.5% cold regression
on original reported example in this run and slight retained regression
in separate public comparison. Adaptive declines promotion for narrow
sessions and adds only a small per-map wrapper; measured timings do
not establish a statistically significant zero-overhead claim.
Repeated five- and nine-median core measurements varied considerably
(e.g. width256 retain vs repeat), so prefer the work counters and
interleaved rechecks to any one speedup. Neither elapsed timings nor
memory values are measured on production code or user's Windows
machine. No whole-package test run.

The evidence justifies considering demand-based retention as an
optional optimization for repeated wide-factor work, not universally
retaining every prefix. Prefer adaptive repeat as the conservative
candidate, and retain as the upper bound on saved work. Exact deletions
rather than whole local-key sets give the useful reusable proof.
The cost of a wrong retention *guess* is memory and work, not
mathematical correctness. For F33m, shift emphasis back to narrow and
real non-test call sites, and locate the dominant remaining cost on
the original reported expression before growing the prefix machinery.
The current reported workload is already around 47x ordinary subs, but
there is no claim here that wider admission or production performance
has been established.

## Reproduction

Run with the same reconciled package and earlier F32/F33 scripts plus
issue22240 input. Commands below select the actual policy controls used.

```sh
export PYTHONPATH=/path/to/r_rebased
PYTHONHASHSEED=1 python3.13 f33k.py audit
PYTHONHASHSEED=1 python3.13 f33l.py audit
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33l.py audit
PYTHONHASHSEED=1 python3.13 f33l.py verify --n 600 --seed 3412
PYTHONHASHSEED=2 python3.13 f33l.py verify --n 600 --seed 6412
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33l.py verify --n 150 --seed 9412
PYTHONHASHSEED=2 python3.13 f33l.py wide --n 100 --seed 3412
PYTHONHASHSEED=1 python3.13 f33l.py profile --select factor-width/128/24/12
PYTHONHASHSEED=1 python3.13 f33l.py profile --select reported/partial/12
PYTHONHASHSEED=1 python3.13 f33l.py profile --select factor-changing/128/24/12
PYTHONHASHSEED=1 python3.13 f33l.py bench --reps 5 --modes split-prefix transient retain repeat --select reported/partial/12 tiny/60/2/12 nested/500/12 cancel/500/12 pair/500/12 survive-sparse/500/12 factor-width/8/24/12 factor-width/128/24/1 factor-width/128/24/2 factor-width/128/24/12 factor-tail/128/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-alternate/128/24/12 factor-mixed/128/24/12 factor-dense/24/8/6
PYTHONHASHSEED=2 python3.13 f33l.py bench --warm --reps 5 --modes split-prefix transient retain repeat --select reported/partial/12 tiny/60/2/12 nested/500/12 cancel/500/12 pair/500/12 survive-sparse/500/12 factor-width/8/24/12 factor-width/64/24/12 factor-width/128/24/12 factor-width/256/24/12 factor-tail/128/24/12 factor-tail/256/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-alternate/128/24/12 factor-mixed/128/24/12 factor-early/128/24/12 factor-diverse/128/24/12 factor-dense/24/8/6
PYTHONHASHSEED=2 python3.13 f33l.py bench --warm --reps 9 --modes split-prefix transient retain repeat --select reported/partial/12 tiny/60/2/12 factor-width/128/24/12 factor-tail/128/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-alternate/128/24/12 factor-mixed/128/24/12 factor-diverse/128/24/12 factor-dense/24/8/6
PYTHONHASHSEED=1 python3.13 f33l.py memory --reps 3 --select reported/partial/12 factor-width/8/24/12 factor-width/128/24/1 factor-width/128/24/2 factor-width/128/24/12 factor-width/256/24/12 factor-tail/128/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-alternate/128/24/12 factor-mixed/128/24/12 factor-diverse/128/24/12
PYTHONHASHSEED=1 python3.13 f33l.py bench --reps 9 --modes split-prefix retain repeat adaptive --select reported/partial/12 tiny/60/2/12 factor-width/8/24/12 factor-width/128/24/1 factor-width/128/24/2 factor-width/128/24/12 factor-tail/128/24/12 factor-changing/128/24/12 factor-alternate/128/24/12 factor-mixed/128/24/12
PYTHONHASHSEED=2 python3.13 f33l.py bench --warm --reps 9 --modes split-prefix retain repeat adaptive --select reported/partial/12 tiny/60/2/12 nested/500/12 cancel/500/12 factor-width/8/24/12 factor-width/128/24/12 factor-width/256/24/12 factor-tail/128/24/12 factor-tail/256/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-alternate/128/24/12 factor-mixed/128/24/12 factor-diverse/128/24/12
PYTHONHASHSEED=2 python3.13 f33l.py bench --warm --reps 5 --modes ordinary xreplace split-prefix adaptive --select reported/partial/12
```
