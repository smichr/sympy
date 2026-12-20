# F33k — Share exact immutable flat prefixes across native key spellings

2026-12-19. AI-assisted GPT-6.2. Research only; no production SymPy
changes or new public API.

## Source and question

F33j committed and verified on smichr/sympy:morph
48f26102ca8e2ce62cc6b1129cba07a5ff0333f7 (sixteen exact added blobs).
Journal smichr/ChatGPT:main 351d1901f10210a1213fc0b33fa5d2888e5702f0.
Continue from actual F33j hash/both controls, on the same exact reconciled
SymPy 1.15.0.dev0+g842f2ae package, tree
d0c9c62c19c456cfaf284a66cf0ec4b942c9ad65, Python 3.13.5. Prior
restoration and version metadata as F33j. Actual F33j audit rerun.

F33j avoided repeated hashing of the same tuple within each receiver,
but distinct provisional, shape-signature and resolved key spellings
still independently hashed the same long flat factor prefix. Can an
exact native key borrow that prefix across spellings without depending
on CPython's tuple-hash implementation or weakening equality?

## Shared representation and contract

A Prefix is an immutable NamedTuple with the exact flat factor tuple
and its ordinary tuple hash (digest). A SplitKey has immutable slots
for Prefix, exact tail tuple, a proof tag if established, and a
cached native hash of (prefix.digest, tail). It does not claim equality
or compatible hash with ordinary full tuples. Hash equality is never
a proof: compare exact tails and exact prefix contents (or shared
Prefix identity). Tag is not part of equality. Test forced digest
collision between unequal keys.

Deterministic conversion: any key of length >=32 with a nonempty
trailing run of ordinary Add, DeltaAdd or private F33f shape tokens
uses a split at the start of that run, independent of its proof tag.
All other keys are ordinary tuples. FlatKey is guaranteed to have no
such suffix. Certified AddKey/AddTailKey can create the exact same
partition directly from their known suffix. Normalize every eligible
ordinary dictionary input (including generic resolution, conventional
Mul reconstruction, signature keys and ordinary retained-key lookup).
In sparse candidate matching compare exact tuple slices rather than
equating native and ordinary hashes. No split key enters a flat-only
delta or node lookup. Ordinary publication joins the actual prefix
and tail into a plain tuple, also on the sparse retained path. The
prototype has private dictionary-boundary adapters; does not change
Basic, tuple hashing, or mathematical admission/strict/fallback paths.

For certified keys, shape transformation changes only the known tail;
reuse Prefix on shape signature and resolved tail. Multiple Add suffix
certification can keep the original SplitKey when suffix already
canonical; if reorder required create a new suffix on the exact same
prefix. Duplicate bases still require ordinary Mul. Uncertified prefix
may itself contain arbitrary factors; translate for dictionary
compatibility but do NOT borrow it through a transformation whose
proof is absent. Shape computation and resolution for such keys are
ordinary full-factor algorithms. Exact certified equal-prefix check
also permits F33f equal_key to compare only its tails in a shape bucket.
No source-difference proof, blocked-group policy, representative
preference, or mathematical merge semantics changed.

Policies:
- hash and both: actual F33j controls; both includes exact-block prefix
  comparison in final dense nonflat publication.
- split-fresh: same native split shape, transformations re-establish
  prefix hash for each different spelling even though its exact tuple
  is already available. This isolates representation overhead vs sharing.
- split: borrow the actual immutable prefix across certified spellings.
- split-prefix: split plus F33j's unchanged certified final comparator.

A key is scoped to one map and receiver; no permanent prefix table,
global interning or cross-map memo. The width gate is a heuristic,
not a measured optimal crossover. First prefix hash still linear in
width, ordinary tuple publication still copies all factor references.
No assumption that hashes compose like CPython tuple hashing; the
native hash is intentionally a separate, internally consistent
domain. As in F33j, boundary routines are copied experimentally to
isolate baseline code rather than proposing production duplication.

## Verification

Random suite: 600+600+150 sets (last cache disabled), 6,200+6,200+
1,550 maps per policy. 41,850 comparisons structurally identical to
actual F33j hash across all three split policies. Per policy 1,846
strict and 12,104 partial; no random fallback. Public ordinary subs
41,841 structural matches and 9 exact QQ-polynomial-equivalent
relaxed differences (three distinct maps). Source srepr unchanged.
Additional 100 wide sets, 713 maps per policy: 2,139 comparisons
structural with both F33j and ordinary subs. Focused audit 441 maps
per policy (1,323 comparisons each cache enabled/disabled), all
structural with both references. Direct oracles each cache state:
2,000 exact native/ordinary translations including tagged and untagged
dict lookup, 2,000 signature reuse checks, 1,000 generic prefix
signature checks, forced digest collision and immutable-key checks.
The wider suite varies exact outer edits, zero/rational maps, repeated
powers, multiple Add factors, shape collisions, and source/receiver
fallback. Focused tests include retained exact collision/cancellation,
sparse publication and exact ordinary expression argument types:
ordinary tuples or original F33h markers, never a split key. No full
SymPy test suite.

## Performance

Full map-sequence median ms, same-run actual F33j hash/both baseline,
interleaved rotated order. Cold includes acquisition; retained starts
with first map untimed, clears caches/session counters before timed
maps. Verify structural agreement against actual F33j and ordinary
subs (QQ equality only when relaxed path necessary; all timed maps
structural). Width/early/diverse workloads as F33j. Split-fresh is the
same representation with independent prefix hash establishment before
each certified tail transformation; comparison with split isolates
the benefit of borrowing the prefix. Synthetic widths are stress
tests, not population or general public subs performance claims.

### Cold: seed 1, five medians

| Workload | hash | both | split-fresh | split | split-prefix |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 21.7523 | 20.7647 | 22.2395 | 23.7825 | 21.2343 |
| tiny/60/2/12 | 23.2673 | 25.2694 | 28.1136 | 29.8732 | 24.7756 |
| nested/500/12 | 9.5829 | 8.6403 | 9.8119 | 10.3528 | 10.4599 |
| cancel/500/12 | 8.7475 | 7.2709 | 7.0569 | 7.4855 | 7.2932 |
| pair/500/12 | 12.8580 | 14.8000 | 14.9698 | 17.2775 | 13.5728 |
| survive-sparse/500/12 | 4.7973 | 4.5323 | 4.7721 | 5.3359 | 4.8616 |
| factor-width/8/24/12 | 9.1073 | 8.9032 | 9.5969 | 9.8063 | 8.6643 |
| factor-width/128/24/12 | 22.4136 | 22.9506 | 28.8286 | 22.1742 | 21.3343 |
| factor-tail/128/24/12 | 35.1460 | 30.7743 | 28.1590 | 23.1988 | 21.8891 |
| factor-edit/128/24/12 | 25.0621 | 25.0544 | 26.9062 | 20.7926 | 20.9423 |
| factor-changing/128/24/12 | 29.2655 | 33.9773 | 29.7475 | 23.8568 | 23.3048 |
| factor-early/128/24/12 | 26.0717 | 25.7798 | 24.7450 | 22.4331 | 22.5668 |
| factor-diverse/128/24/12 | 25.0361 | 27.3550 | 25.4139 | 21.7742 | 21.9688 |
| factor-dense/24/8/6 | 2.3267 | 2.5988 | 2.5575 | 2.7300 | 2.8805 |

### Retained: seed 2, five medians

| Workload | hash | both | split-fresh | split | split-prefix |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 18.3044 | 17.6734 | 18.6697 | 19.9225 | 18.7978 |
| tiny/60/2/12 | 20.9764 | 19.4152 | 23.6530 | 21.4024 | 20.4558 |
| nested/500/12 | 2.0428 | 1.6557 | 1.6818 | 1.7753 | 1.5743 |
| cancel/500/12 | 0.4945 | 0.4160 | 0.4296 | 0.4216 | 0.4275 |
| pair/500/12 | 0.9100 | 0.8767 | 0.7849 | 0.8955 | 0.7881 |
| survive-sparse/500/12 | 0.8040 | 0.9576 | 0.8928 | 0.8327 | 0.7699 |
| factor-width/8/24/12 | 7.3515 | 7.6300 | 7.3145 | 7.2607 | 7.5746 |
| factor-width/64/24/12 | 14.7697 | 12.0639 | 12.6403 | 10.5814 | 10.4761 |
| factor-width/128/24/12 | 17.2625 | 17.6267 | 17.2387 | 15.2835 | 13.8872 |
| factor-width/256/24/12 | 32.9154 | 24.5178 | 29.2259 | 21.2514 | 17.8245 |
| factor-tail/128/24/12 | 27.9919 | 28.0564 | 24.7996 | 19.0621 | 20.1550 |
| factor-tail/256/24/12 | 39.6637 | 34.7704 | 32.4086 | 23.9732 | 18.3098 |
| factor-edit/128/24/12 | 17.1578 | 19.2686 | 18.6075 | 16.0554 | 16.6122 |
| factor-changing/128/24/12 | 20.0586 | 22.3637 | 20.0952 | 15.9641 | 17.7420 |
| factor-early/128/24/12 | 16.9579 | 17.8587 | 16.1973 | 12.6047 | 16.0732 |
| factor-diverse/128/24/12 | 20.7092 | 16.3015 | 22.2486 | 14.3246 | 17.5657 |
| factor-dense/24/8/6 | 1.6274 | 1.6184 | 1.6718 | 2.3198 | 1.4715 |

### Retained recheck: seed 2, nine medians

| Workload | hash | both | split | split-prefix |
|---|---:|---:|---:|---:|
| reported/partial/12 | 19.8808 | 20.2956 | 21.7105 | 21.4174 |
| factor-width/128/24/12 | 17.8885 | 18.6284 | 14.4793 | 14.7135 |
| factor-tail/128/24/12 | 31.2311 | 30.6007 | 24.5222 | 19.1360 |
| factor-edit/128/24/12 | 17.6704 | 17.6713 | 15.6964 | 13.2254 |
| factor-changing/128/24/12 | 17.7405 | 18.3423 | 14.5257 | 13.5999 |
| factor-early/128/24/12 | 15.3112 | 15.8516 | 10.9387 | 11.1059 |
| factor-diverse/128/24/12 | 16.0694 | 15.2089 | 12.2822 | 11.4459 |
| factor-dense/24/8/6 | 1.3274 | 1.2195 | 1.4647 | 1.2403 |

### Separate public comparison: retained, seed 2, five medians

| Workload | ordinary | xreplace | hash | both | split | split-prefix |
|---|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 844.3667 | 43.3206 | 20.7556 | 17.1155 | 18.6622 | 17.0016 |

## Work avoided and limitations

Width 128 nine-median recheck: actual F33j both 18.6284 -> 14.7135
ms split-prefix (1.27x), split 14.4793. Two-Add 30.6007 -> 19.1360
(1.60x); repeated outer edit 17.6713 -> 13.2254 (1.34x); changing
target 18.3423 -> 13.5999 (1.35x); early difference 15.8516 ->
11.1059; diverse 15.2089 -> 11.4459. Width 256 five medians
one tail 24.5178 -> 17.8245 (1.38x), two-tail 34.7704 ->
18.3098 (1.90x). Cold one-tail width128 22.9506 -> 21.3343,
two-tail 30.7743 -> 21.8891; acquisition dominates some controls.
No narrow-case improvement: #22240 recheck 20.2956 -> 21.4174
(both -> split-prefix), no split keys; dense small edits show
little gain. Reported public comparison 844.3667 ms ordinary,
43.3206 xreplace, 17.0016 split-prefix (49.7x vs ordinary,
2.55x vs xreplace), first acquisition excluded. This separate run
is noisy; no claim of a new speedup on the original example.

Width128 one-tail profiled calls:

| Counter | F33j hash | F33j both | split-fresh | split | split-prefix |
|---|---:|---:|---:|---:|---:|
| All calls | 235278 | 178619 | 244326 | 167720 | 111349 |
| Primitive calls | 198157 | 177102 | 205765 | 129159 | 107816 |
| Basic.__hash__ | 113856 | 113856 | 113856 | 39552 | 39552 |
| Basic.compare | 36084 | 9312 | 36084 | 36084 | 9312 |

Same 864 native keys across all split modes. Split-fresh establishes
864 prefix hashes (111,456 factor visits); split and split-prefix
establish 288 (37,152 visits) and borrow 576 (74,304 avoided visits).
F33j hash -> split: 65.3% fewer Basic.__hash__ calls; F33j both ->
split-prefix: 37.7% fewer total calls. This is actual sharing rather
than a change in hash algorithm; the split-fresh control has the same
Basic hash count as F33j. The final comparator was unchanged, with
26,496 exact flat factors skipped. Profile instrumentation is not
wall-clock proof. The remaining first hash per contribution is still
linear in width; retained/ordinary-key lookup still translates when
needed, and ordinary expression boundaries still flatten the prefix
and tail. #22240 hash/compare counts unchanged (18,470/6,992);
additional experimental dispatch increased profiled calls.

## Memory

Three medians: incremental retained/peak KiB, prebuilt source; includes
counters and session data, after GC/cache clearing for retained values.

| Workload | hash | both | split-fresh | split | split-prefix |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 134.26/447.10 | 134.23/446.50 | 134.26/447.03 | 134.23/446.43 | 134.20/446.39 |
| factor-width/128/24/12 | 323.98/584.13 | 324.09/584.14 | 323.97/559.68 | 324.01/559.48 | 324.12/561.93 |
| factor-tail/128/24/12 | 379.94/761.97 | 380.06/763.48 | 379.97/723.20 | 380.03/723.85 | 380.16/724.25 |
| factor-edit/128/24/12 | 323.93/584.57 | 324.05/584.60 | 323.93/561.37 | 323.99/561.19 | 324.12/563.02 |
| factor-changing/128/24/12 | 323.99/585.03 | 324.12/585.06 | 323.99/561.84 | 324.05/561.67 | 324.18/563.50 |
| factor-diverse/128/24/12 | 328.93/573.38 | 328.96/573.39 | 328.93/552.46 | 328.99/552.31 | 329.02/554.14 |

Peak one-tail width128 584.14 -> 561.93 KiB (3.8% reduction)
and two-tail 763.48 -> 724.25 KiB (5.1% reduction), both ->
split-prefix. Retained changes only +0.03 and +0.10 KiB respectively.
Split-fresh shares the actual prefix factors but re-hashes them, so
peak reduction mainly follows split representation rather than
avoiding hash visits; sharing the immutable prefix also saves work.

## Next decision

F33k shows that a consumer can operate on a distinct exact native
representation without immediately repeating a producer's established
mathematical fact. It does not establish a universal improvement.
For F33l consider the cost of establishing the first prefix hash
again on each map vs borrowing a view-local prefix on repeated use;
the F33i positional memo had weak benefits, so justify a new memo
with acquisition/retention measurements and changing-target controls.
Also revisit the original #22240 and real non-test use inventory:
wide synthetic improvements alone do not warrant adding overhead
on narrow or unsupported cases. A useful path may be selective
dispatch based on consumer demand rather than retaining all prefixes.
No broadening of admission or expansion of public APIs.

## Reproduction

Run alongside F32/F33 scripts and issue22240 expression, using the
same exact reconciled package as F33j.
```sh
export PYTHONPATH=/path/to/r_rebased
PYTHONHASHSEED=1 python3.13 f33j.py audit
PYTHONHASHSEED=1 python3.13 f33k.py audit
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33k.py audit
PYTHONHASHSEED=1 python3.13 f33k.py verify --n 600 --seed 3411
PYTHONHASHSEED=2 python3.13 f33k.py verify --n 600 --seed 6411
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33k.py verify --n 150 --seed 9411
PYTHONHASHSEED=2 python3.13 f33k.py wide --n 100 --seed 3410
PYTHONHASHSEED=1 python3.13 f33k.py profile --select reported/partial/12 --modes hash both split-fresh split split-prefix
PYTHONHASHSEED=1 python3.13 f33k.py profile --select factor-width/128/24/12 --modes hash both split-fresh split split-prefix
PYTHONHASHSEED=1 python3.13 f33k.py bench --reps 5 --select reported/partial/12 tiny/60/2/12 nested/500/12 cancel/500/12 pair/500/12 survive-sparse/500/12 factor-width/8/24/12 factor-width/128/24/12 factor-tail/128/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-early/128/24/12 factor-diverse/128/24/12 factor-dense/24/8/6
PYTHONHASHSEED=2 python3.13 f33k.py bench --warm --reps 5 --select reported/partial/12 tiny/60/2/12 nested/500/12 cancel/500/12 pair/500/12 survive-sparse/500/12 factor-width/8/24/12 factor-width/64/24/12 factor-width/128/24/12 factor-width/256/24/12 factor-tail/128/24/12 factor-tail/256/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-early/128/24/12 factor-diverse/128/24/12 factor-dense/24/8/6
PYTHONHASHSEED=2 python3.13 f33k.py bench --warm --reps 9 --modes hash both split split-prefix --select reported/partial/12 factor-width/128/24/12 factor-tail/128/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-early/128/24/12 factor-diverse/128/24/12 factor-dense/24/8/6
PYTHONHASHSEED=2 python3.13 f33k.py bench --warm --reps 5 --modes ordinary xreplace hash both split split-prefix --select reported/partial/12
PYTHONHASHSEED=1 python3.13 f33k.py memory --reps 3 --modes hash both split-fresh split split-prefix --select reported/partial/12 factor-width/128/24/12 factor-tail/128/24/12 factor-edit/128/24/12 factor-changing/128/24/12 factor-diverse/128/24/12
```
