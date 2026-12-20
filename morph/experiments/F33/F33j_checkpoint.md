# F33j — Transient tuple hash reuse and certified common-prefix comparison

2026-12-19. AI-assisted GPT-6.2. Research only. No production SymPy
source edits or public API changes.

## Source and question

F33i committed on smichr/sympy:morph at
1fd622c46b87704f49ba56113382ee4be888d280; journal
smichr/ChatGPT:main 116fd1a59b7fc9795b76326a473cb643db92424d.
Continue from actual F33i suffix, whose wide profile had 300,480
Basic.__hash__ and 36,084 Basic.compare calls for 288 parent products
over 12 maps. Do not reinterpret hash equality as factor equality.

Environment restored from the saved F33i checkpoint and the user-supplied
sympy-morph-base(1).zip. Reconciled the package against the exact F33i
tree d0c9c62c19c456cfaf284a66cf0ec4b942c9ad65 (all 1,606 Git
blob hashes matched after CRLF normalization and fetching the two updated
utilities/iterables.py and utilities/tests/test_iterables.py).
Generated only the missing archive version metadata
sympy/_version.py with __version__ = "1.15.0.dev0+g842f2ae" and
__commit_id__ = "g842f2ae", as in the prior restored development
environment. Python 3.13.5. Actual F33i audit rerun.

## Exact experiments

- suffix: actual F33i baseline, not simulated. Unchanged source and
  admission, strict complete-coverage path, fallback, sparse outer seek,
  exact source-difference proof, local product certificate, child
  materialization and sparse retained merge.
- hash: transient cached-hash tuple subclasses for keys with inherited
  one- or multiple-Add suffix certificates and at least 32 total
  factors, and matching coarse grouping signature tuples of at least
  32 factors. The first hash invocation computes tuple.__hash__ exactly;
  further calls borrow that value. No equality override: dict lookup
  across equal ordinary, tagged and cached tuples remains valid; hash
  collisions still require tuple equality. Pending DeltaAdd factors
  have identity hash which does not change when their ordinary
  expression is materialized. Stable immutable factors never change
  hash. A resolved suffix creates a new key, as before; its hash is
  established independently, never copied from a mathematically
  different key. A cached key may be used by several local map
  operations, but is discarded at expression publication (convert
  to exact tuple, including on sparse publication). No retained
  prefix-index, interning table, CPython-specific hash algorithm or
  cache across maps. Does not optimize the strict path or wide flat
  keys; the intended case here is changing Add tails.
- prefix: final dense nonflat receiver sort only. Borrow the existing
  certificate to record the certified flat-prefix end (including
  rational coefficient if present) of each newly published wide Mul.
  Exact Basic.compare first compares class and length. Only compare
  two certified wide Mul of equal argument count using this shortcut.
  Compare leading factor by Basic.compare, then compare blocks of up
  to 32 certified flat factors by tuple equality. A matching exact
  block establishes zero comparison for those factors. If not equal,
  compare each factor in that block using Basic.compare and stop at
  first nonzero; remaining suffix compared normally. This preserves
  the actual comparison order, not sorting by hash or arbitrary IDs.
  Only use this comparator if at least two emitted products have
  certificates. Uncertified, retained, short or sparse-publication
  cases use original sort/comparison. Map of expression identity to
  end index lives only during the receiver sort; no permanent index.
- both: hash and prefix together, otherwise unchanged.

Width = 32 and block = 32 are experimental heuristics rather than optimal
crossovers. Cached tuple subclasses require per-key Python instance
metadata; prefix blocks still copy references and compare actual
factors. No persistent data on SymPy objects or monkey-patching.
The experiment copies the receiver boundary functions to isolate the
new policies from the unmodified F33i control; this is research code,
not a proposed production duplication of core routines. Flat keys
and uncertified contributions keep their prior behavior.

## Verification

Two 600-set runs and a 150-set cache-disabled run: 6,200+6,200+1,550
maps per new policy, 41,850 structural comparisons against F33i
suffix, all matched. Per policy, 1,795 strict and 12,155 partial
maps. Public ordinary subs: 41,835 structural matches and 15 exact
QQ-polynomial-equivalent relaxed differences (five distinct maps).
All new results structurally match F33i, including its already
relaxed cases. No random fallback; source srepr unchanged.

Separate 80 wide sets, 570 maps per policy: 1,710 structural matches
to both F33i and ordinary subs. Mixed bases and powers, changing
target positions, zero/rational substitutions, dense-scan fallback,
duplicate/reordered/collapsed Add tails. Focused audit, 441 maps per
policy / 1,323 comparisons per cache state, all structurally exact.
Includes sparse retained collision and cancellation, multiple Add
tails, wide edits, early/diverse prefix shapes, and fallback checks.
Direct oracles, each cache state: 3,000 exact hash/cross-dictionary
lookup checks, 4,000 exact Basic.compare sign checks; cached wrapper
never in ordinary published Basic.args on hash-active test paths.
No full SymPy test suite.

## Performance

Full map-sequence median ms. Each run interleaves the actual F33i
suffix baseline with F33j policies in rotating order, checks structural
agreement against F33i and ordinary subs (exact QQ equality if the
already-relaxed path requires it). Cold includes acquisition,
retained starts with first map untimed and clears cache/counters before
timed maps. All timed results structural. Workloads as F33i plus
factor-early/n/24/12 (same wide mixed outer run, independent
early-sorting bare symbol) and factor-diverse/n/24/12 (vary sampled
outer bases from a pool of twice the width; poor common-prefix sharing).
These are synthetic stress/negative controls, not representative
population measurements.

### Cold: seed 1, five medians

| Workload | suffix | hash | prefix | both |
|---|---:|---:|---:|---:|
| reported/partial/12 | 18.1293 | 18.6339 | 19.6979 | 19.4552 |
| tiny/60/2/12 | 18.5655 | 22.5983 | 18.9547 | 19.5808 |
| nested/500/12 | 7.6353 | 7.8557 | 8.1903 | 8.0137 |
| cancel/500/12 | 6.6330 | 5.8932 | 6.0011 | 6.1002 |
| pair/500/12 | 14.0387 | 12.5773 | 15.1138 | 15.0465 |
| survive-sparse/500/12 | 4.8975 | 5.4936 | 5.1579 | 5.0157 |
| factor-width/8/24/12 | 10.8135 | 10.8165 | 9.4174 | 12.6820 |
| factor-width/128/24/12 | 29.2293 | 23.6899 | 30.5984 | 22.2051 |
| factor-tail/128/24/12 | 39.9593 | 32.9562 | 39.4946 | 31.8565 |
| factor-edit/128/24/12 | 36.6315 | 25.9135 | 35.6782 | 24.9845 |
| factor-changing/128/24/12 | 35.9058 | 30.1265 | 32.7216 | 26.2162 |
| factor-early/128/24/12 | 33.5667 | 23.4939 | 32.4274 | 25.8072 |
| factor-diverse/128/24/12 | 34.6985 | 24.4419 | 33.6453 | 28.9544 |
| factor-dense/24/8/6 | 2.0642 | 1.8795 | 1.9200 | 1.9110 |

### Retained: seed 2, five medians

| Workload | suffix | hash | prefix | both |
|---|---:|---:|---:|---:|
| reported/partial/12 | 17.6050 | 17.3431 | 16.8723 | 17.3396 |
| tiny/60/2/12 | 22.2796 | 20.1216 | 19.7237 | 18.4264 |
| nested/500/12 | 1.5774 | 1.6969 | 1.5061 | 1.5414 |
| cancel/500/12 | 0.3986 | 0.3877 | 0.4118 | 0.3879 |
| pair/500/12 | 0.8818 | 0.7662 | 0.7338 | 0.7470 |
| survive-sparse/500/12 | 0.7487 | 0.9321 | 0.9378 | 0.7522 |
| factor-width/8/24/12 | 6.5096 | 7.3946 | 7.5326 | 7.2556 |
| factor-width/64/24/12 | 15.6397 | 11.9007 | 14.9655 | 12.9819 |
| factor-width/128/24/12 | 23.2006 | 16.6457 | 22.7055 | 17.3936 |
| factor-width/256/24/12 | 37.6706 | 29.3845 | 35.9290 | 22.3329 |
| factor-tail/128/24/12 | 26.6797 | 24.4201 | 25.4030 | 23.5281 |
| factor-tail/256/24/12 | 47.6289 | 38.9748 | 44.4634 | 31.6767 |
| factor-edit/128/24/12 | 25.0267 | 17.8515 | 26.2616 | 17.6741 |
| factor-changing/128/24/12 | 25.3619 | 19.4635 | 25.3253 | 18.7661 |
| factor-early/128/24/12 | 22.1385 | 13.9301 | 25.0949 | 14.8594 |
| factor-diverse/128/24/12 | 23.0580 | 15.3745 | 24.8485 | 15.8857 |
| factor-dense/24/8/6 | 1.2621 | 1.3255 | 1.2448 | 1.2918 |

### Retained recheck: seed 2, nine medians

| Workload | suffix | hash | prefix | both |
|---|---:|---:|---:|---:|
| reported/partial/12 | 17.7422 | 18.9344 | 18.1895 | 19.2376 |
| factor-width/128/24/12 | 23.9998 | 16.1198 | 22.6521 | 15.6064 |
| factor-tail/128/24/12 | 27.8123 | 23.1971 | 27.3635 | 21.9067 |
| factor-edit/128/24/12 | 25.0781 | 16.6549 | 24.2610 | 16.2745 |
| factor-changing/128/24/12 | 24.9184 | 16.3694 | 24.8984 | 16.3763 |
| factor-early/128/24/12 | 21.9680 | 14.5095 | 22.7769 | 14.2254 |
| factor-diverse/128/24/12 | 22.5872 | 15.3254 | 23.1637 | 15.4369 |
| factor-dense/24/8/6 | 1.2270 | 1.2240 | 1.4970 | 1.2939 |

### Separate public comparison: retained, seed 2, five medians

| Workload | ordinary subs | xreplace | suffix | hash | both |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 838.6744 | 35.6560 | 18.5864 | 17.6780 | 17.6190 |

## Work avoided and limitations

Width 128 one Add, nine-median recheck: 23.9998 -> 16.1198 ms
hash (1.49x) -> 15.6064 both (1.54x vs F33i). Two Add factors:
27.8123 -> 21.9067 both (1.27x); repeated outer edit:
25.0781 -> 16.2745 (1.54x); changing target:
24.9184 -> 16.3763 (1.52x). Early difference 21.9680 -> 14.2254
both, diverse 22.5872 -> 15.3254 hash (1.47x); prefix-only
22.7769 and 23.1637 respectively, showing no consistent advantage
when prefix equality fails early. Width 256 one-Add retained
five medians 37.6706 -> 22.3329 both (1.69x); two-Add
47.6289 -> 31.6767 (1.50x). Cold width128 29.2293 -> 22.2051
both (1.32x), including acquisition. Small/short controls remain
overhead-sensitive. In particular #22240 recheck 17.7422 ->
19.2376 both; cold 18.1293 -> 19.4552. No improvement claim
on that original example (neither new width gate fires).
Public comparison is noisy between runs, but same-run both
17.6190 ms vs ordinary 838.6744 (47.6x) and xreplace 35.6560
(2.02x), excluding initial experimental acquisition.

Wide profiled calls:

| Counter | suffix | hash | prefix | both |
|---|---:|---:|---:|---:|
| All calls | 416235 | 235278 | 361496 | 178619 |
| Primitive calls | 379114 | 198157 | 359979 | 177102 |
| Basic.__hash__ | 300480 | 113856 | 300480 | 113856 |
| Basic.compare | 36084 | 36084 | 9312 | 9312 |

Both: 576 newly made wide cached contribution keys (288 provisional,
288 resolved), 288 cached grouping signatures, 2,304 calls to
cached-key __hash__ (most can return existing value); 288 comparison
certificates, 12 prefix sorts, 276 prefix pair comparisons, 26,496
exact equal flat factors skipped. 276 unequal blocks delegated to
ordinary comparisons. These counts are instrumented, not wall-clock
proof. Hash work reduced by 62%; recursive Basic.compare calls by 74%.
The three distinct key spellings still establish independent hashes;
neither policy shares a prefix hash across distinct tuples. Exact
block equality still copies references and compares actual factors.
For the reported example no new wide keys/certificates, hash call
count 18,470 and compare call count 6,992 unchanged; overhead of
the experimental dispatch can increase total calls.

## Memory

Three medians: incremental retained/peak KiB, prebuilt source,
after GC and caches cleared for retained measurement. Includes
counters, not total source or per-operation allocation.

| Workload | suffix | hash | prefix | both |
|---|---:|---:|---:|---:|
| reported/partial/12 | 134.26/447.40 | 134.26/447.10 | 134.23/446.50 | 134.20/446.46 |
| factor-width/128/24/12 | 323.92/569.03 | 323.97/584.11 | 323.98/571.58 | 324.05/584.09 |
| factor-tail/128/24/12 | 379.90/743.11 | 379.94/761.98 | 379.97/744.36 | 380.06/763.48 |
| factor-edit/128/24/12 | 323.87/570.00 | 323.93/584.57 | 323.96/572.25 | 324.05/584.61 |
| factor-changing/128/24/12 | 323.90/570.43 | 323.99/585.03 | 324.02/572.70 | 324.12/585.06 |
| factor-diverse/128/24/12 | 328.84/557.89 | 328.93/573.38 | 328.87/560.31 | 328.96/573.38 |

At width128, both peak 569.03 -> 584.09 KiB (2.65% increase),
two-Add peak 743.11 -> 763.48 KiB (2.74% increase); retained
increases only 0.13/0.16 KiB, consistent with temporary keys and
comparison certificates rather than a new lasting index.

## Next decision

The strongest robust effect is reusing the exact full tuple hash
within a receiver. Both is strongest when very long common prefixes
really are present, but prefix comparison on dissimilar/short
products does not warrant a universal policy. Keep the hash policy
and compare both as an additional option. F33k could investigate
whether native grouping and contribution keys can borrow the same
immutable flat prefix *across* provisional, signature and resolved
spellings. The remaining ~113,856 Basic.__hash__ calls are consistent
with repeated first hashing of distinct wide tuples: do not implement
a CPython-dependent tuple hash by hand. Instead, evaluate an exact
native prefix/suffix key with a shared immutable prefix hash and
compatible equality/normalization across both tagged and untagged
receivers; only the ordinary-expression boundary should require a
flattened tuple. The added index/representation must be justified
by measured work/memory, and digest equality alone never proves
mathematical identity. Do not broaden math admission.

## Reproduction

Run from the experiments directory with the adjacent F32/F33
scripts and exact issue22240 expression; same reconciled package
as F33i.
```sh
export PYTHONPATH=/path/to/r_rebased
PYTHONHASHSEED=1 python3.13 f33i.py audit
PYTHONHASHSEED=1 python3.13 f33j.py audit
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33j.py audit
PYTHONHASHSEED=1 python3.13 f33j.py verify --n 600 --seed 3401
PYTHONHASHSEED=2 python3.13 f33j.py verify --n 600 --seed 6401
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33j.py verify --n 150 --seed 9401
PYTHONHASHSEED=2 python3.13 f33j.py wide --n 80 --seed 3400
PYTHONHASHSEED=1 python3.13 f33j.py profile --select reported/partial/12
PYTHONHASHSEED=1 python3.13 f33j.py profile --select factor-width/128/24/12
PYTHONHASHSEED=1 python3.13 f33j.py bench --reps 5 --select reported/partial/12 tiny/60/2/12 nested/500/12 cancel/500/12 pair/500/12 survive-sparse/500/12 factor-width/8/24/12 factor-width/128/24/12 factor-tail/128/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-early/128/24/12 factor-diverse/128/24/12 factor-dense/24/8/6
PYTHONHASHSEED=2 python3.13 f33j.py bench --warm --reps 5 --select reported/partial/12 tiny/60/2/12 nested/500/12 cancel/500/12 pair/500/12 survive-sparse/500/12 factor-width/8/24/12 factor-width/64/24/12 factor-width/128/24/12 factor-width/256/24/12 factor-tail/128/24/12 factor-tail/256/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-early/128/24/12 factor-diverse/128/24/12 factor-dense/24/8/6
PYTHONHASHSEED=2 python3.13 f33j.py bench --warm --reps 9 --select reported/partial/12 factor-width/128/24/12 factor-tail/128/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-early/128/24/12 factor-diverse/128/24/12 factor-dense/24/8/6
PYTHONHASHSEED=2 python3.13 f33j.py bench --warm --reps 5 --modes ordinary xreplace suffix hash both --select reported/partial/12
PYTHONHASHSEED=1 python3.13 f33j.py memory --reps 3 --select reported/partial/12 factor-width/128/24/12 factor-tail/128/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-diverse/128/24/12
```
