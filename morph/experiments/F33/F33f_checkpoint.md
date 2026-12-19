# F33f — Exact receiver equality using retained source differences

2026-12-19. AI-assisted (GPT-6.2). Research only, no production SymPy
changes or new public API.

## Reconciled baseline after user rebase

User rebased morph onto their new master/asubs/psubs base. Head at start
842f2ae23423c8b8421e012108689fb4e7f5a4e1; Git tree
bc3fdc92f497dd12d42d0ee6a9bc704f279c28c4. All eleven F33e artifacts
verified with the same Git blob IDs as the pre-rebase checkpoint
ec406bb7620edec17bec2b57ad65d2c47c299940.

Prior test archive ZIP comment 87e42ac83da64042ce86f08d241628fa738552d4.
Compared package subtree hashes from it to GitHub after normalizing
Windows CRLF for text. Only two package files differ:
  sympy/utilities/iterables.py
      932ddb6419b35bf4b74a159b471836c662f4db66
  sympy/utilities/tests/test_iterables.py
      b77615be33b964243395908822dab66e1babf1cd
Created separate r_rebased copy with these exact blobs. Verified the
normalized whole sympy/ Git tree hash d0c9c62c19c456cfaf284a66cf0ec4b942c9ad65
against the remote tree (archive-tracked entries, excluding generated
files). Synthetic untracked _version.py set to 1.15.0.dev0+g842f2ae.
F33e audit passes on this baseline; old r_base remains intact.
F33f compares actual F33e relay on the same reconciled source and
Python 3.13.5, not previous timings from a different run.

## Equality question

F33e could coalesce by shared carrier identity only. Distinct changed
children, or an incoming changed child and retained ordinary Add, may
be structurally equal. Their final canonical nonconstant terms form
sets of exact entries (rational coefficient, canonical factor tuple).
Retained nested factors are existing ordinary Exprs; new contributions
have F33e's certified flat keys. Separate the constant.

For sources A,B and sparse symmetric-difference edits dA,dB:
    A' = A XOR dA
    B' = B XOR dB
    A' == B' iff A XOR B == dA XOR dB
provided final constant is equal. XOR is set symmetric difference of
complete *term entries*, not an algebraic symmetric difference of
SymPy expressions. Each source/result has unique canonical terms.
Remove old entries, insert new entries, toggle twice for identical
entries. No expansion or attempt to find equivalent factorizations.
Equal final nonconstant count is a cheap additional necessary condition.

Direct proof walks two canonical original args sequences, borrowing
identical terms and asking for signatures only for unmatched terms.
A discrepancy missing from the requested XOR rejects early; require
all requested edits accounted for. Unexpected ordering ambiguity
declines proof. When incoming term sets are identical, aligned retained
slices suffice: compare common runs as ordinary tuple slices, no Expr
construction. Python copies references into temporary slices (not
zero-copy); count upper bounds on compared/copied references. A positive
proof establishes the *source* difference exactly, regardless of map.

Policies:
- e: actual F33e relay baseline.
- direct: per-map exact source discrepancy proof, no pair storage.
- slice: direct plus retained-slice shortcut when incoming sets identical.
- memo: slice plus exact source-pair certificate *after a successful
  proof*. Certificates are frozensets of full term entries, not
  probabilistic digests. Original source identities are stable; cache
  at most one partner per first source and cap size by smaller source.
  No result equality presumed across different maps: calculate new
  corrections and compare to exact saved source discrepancy each time.
- retain: memo plus try an incoming native key against a retained
  parent term, borrowing rarest existing plain outer-factor postings.
  Filter a posting tuple only once locally; attempt one exact match per
  incoming key. On success remove retained position and combine exact
  coefficients. No eager full retained-term index.

Parent groups cheap outer key skeletons by ordinary residual factors,
exact Add term count and constant, opaque identity for unknown pending
merges. Use one representative, stop speculative requests for a bucket
after first unsuccessful exact attempt. This is incomplete recognition
by design; unresolved keys still go through F33e resolution and ordinary
normalization. Distinct PendingMerge shapes are not speculatively
resolved just to compare. Keys must match positionally; do not search
equivalent Mul reorderings or power forms. Equality proof is sufficient
for merging native keys, not claimed complete for all candidates.
Prefer an available ordinary key on positive merge with nonzero result.
Proof requests/per-map edits/candidate filters ephemeral; source
certificates only persistent extra math record. Strict and fallback
guards unchanged.

## Verification

Final 600+600+150 randomized expression sets; 6,200 + 6,200 + 1,550
maps per policy, 13,950 each; 55,800 comparisons structurally identical
to actual F33e relay. Compared with ordinary subs: 55,792 structural
matches and eight exact QQ-polynomial-equivalent relaxed differences
(two distinct results shared by four policies). 6,796 strict,
49,004 partial; no random fallback. Hash seeds 1 and 2, third run
cache-disabled with hash seed 3. Source srepr unchanged.
240 focused map checks per policy (960 comparisons); eight explicit
unsafe/hint/evaluation/callback fallbacks per policy. Extra checks
for certificate reuse across unequal maps, changed-vs-retained,
different incoming sets matching retained terms, multiple child factors,
nested nonflat retained terms and unresolved merge collapse.
Separate 1,000 exact Add proof oracle checks against materialized
ordinary equality (508 equal, 492 unequal). No full SymPy suite.

Aggregate random test counts per policy (designed to include equal and
unequal candidate cases, not general workload prevalence):

| Counter | direct | slice | memo | retain |
|---|---:|---:|---:|---:|
| Exact Add equality proofs | 1552 | 1552 | 1552 | 1725 |
| Native incoming key merges | 1552 | 1552 | 1552 | 1552 |
| Incoming key cancellations | 1063 | 1063 | 1063 | 1063 |
| Retained key cancellations | 0 | 0 | 0 | 173 |
| Unmaterialized child deltas | 3099 | 3099 | 3099 | 3272 |
| Source walks | 2134 | 377 | 19 | 27 |
| Source walk visits | 8893 | 1312 | 46 | 69 |
| Slice trials | 0 | 1757 | 411 | 472 |
| Source certificate builds | 0 | 0 | 377 | 438 |
| Certificate entries built | 0 | 0 | 642 | 703 |
| Borrowed source certificates | 0 | 0 | 1704 | 1869 |

## Workloads and timings

pair/500: two independently changed 1002-term children share 1000
nonconstant base terms plus constant, differ in one additional term
(a*x0 or b*x0); map sets a and b equal and changes a shared target.
Opposite parent coefficients cancel. pair-mixed half unequal value maps.
pair-different same shape and incoming but distinct retained term;
all results survive. pair-cross different incoming sets, each
incoming matches a retained term on opposite side. pair-survive
two equal children with same-sign parent coefficients, so one result
survives. retain-sparse changed child equals retained Add at parent.
pair-ordinary both changed parent terms, one child unchanged and
available as an ordinary Add. shape-collision: 60 distinct small
same-shape child sums with no equality; tests bounded candidate probing.
Other familiar F33d/F33e workloads control for non-beneficial cases.

Cold and retained measurements median ms for complete sequence, rotated
execution order. Cold fresh session, SymPy caches cleared. Retained
first map untimed, clear session counters and SymPy caches, time all
maps; later acquisition charged. Verify outputs both structurally
against F33e and against ordinary subs (exact QQ equivalence allowed
only in experimental relaxed partial path). Timings instrumented,
not production implementation. Separate tracemalloc runs measure
incremental surviving/peak allocation, not total memory.

### Cold, seven medians

| Workload | e | direct | slice | memo | retain | e materializations | retain materializations |
|---|---:|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 29.855 | 31.743 | 33.429 | 33.013 | 31.721 | 268 | 268 |
| tiny/60/2/12 | 27.009 | 28.506 | 29.326 | 29.888 | 29.278 | 720 | 720 |
| tiny/60/6/12 | 39.682 | 39.121 | 39.344 | 39.043 | 38.996 | 720 | 720 |
| nested/500/12 | 10.195 | 12.477 | 10.360 | 9.357 | 10.435 | 12 | 12 |
| cancel/500/12 | 7.665 | 8.024 | 6.633 | 6.941 | 8.095 | 0 | 0 |
| relay-deep/500/12 | 11.560 | 11.207 | 11.657 | 10.842 | 11.252 | 0 | 0 |
| pair/500/12 | 16.948 | 15.852 | 13.138 | 13.605 | 13.963 | 24 | 0 |
| pair-mixed/500/12 | 17.125 | 20.138 | 16.956 | 15.662 | 16.722 | 24 | 12 |
| pair-different/500/12 | 18.282 | 20.095 | 17.434 | 17.879 | 17.946 | 24 | 24 |
| pair-cross/500/12 | 17.133 | 14.723 | 15.223 | 12.309 | 13.408 | 24 | 0 |
| pair-survive/500/12 | 18.880 | 17.466 | 16.854 | 15.418 | 15.918 | 24 | 12 |
| retain-sparse/500/12 | 15.216 | 18.382 | 20.055 | 16.876 | 14.268 | 12 | 0 |
| pair-ordinary/500/12 | 17.858 | 17.353 | 15.780 | 16.384 | 15.070 | 12 | 0 |
| shape-collision/60/12 | 19.082 | 20.154 | 19.194 | 18.730 | 22.036 | 720 | 720 |
| independent/40/6 | 2.217 | 2.766 | 2.112 | 2.008 | 2.819 | 12 | 0 |
| retained-equal/40/6 | 1.158 | 2.115 | 1.151 | 1.153 | 1.213 | 6 | 0 |

### Retained, seven medians

| Workload | e | direct | slice | memo | retain | e materializations | retain materializations |
|---|---:|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 28.338 | 32.391 | 33.274 | 30.482 | 31.767 | 268 | 268 |
| tiny/60/2/12 | 23.857 | 25.606 | 26.099 | 24.889 | 25.511 | 720 | 720 |
| tiny/60/6/12 | 32.035 | 33.096 | 34.152 | 31.885 | 37.251 | 720 | 720 |
| nested/500/12 | 2.123 | 1.949 | 2.010 | 2.169 | 2.022 | 12 | 12 |
| cancel/500/12 | 0.384 | 0.387 | 0.432 | 0.425 | 0.492 | 0 | 0 |
| relay-deep/500/12 | 0.911 | 0.742 | 0.763 | 0.727 | 0.827 | 0 | 0 |
| pair/500/12 | 4.907 | 3.394 | 1.123 | 0.823 | 0.821 | 24 | 0 |
| pair-mixed/500/12 | 6.545 | 6.152 | 4.894 | 3.128 | 3.075 | 24 | 12 |
| pair-different/500/12 | 4.679 | 7.966 | 5.644 | 4.438 | 4.916 | 24 | 24 |
| pair-cross/500/12 | 4.636 | 3.130 | 3.033 | 0.875 | 0.794 | 24 | 0 |
| pair-survive/500/12 | 5.933 | 6.159 | 3.672 | 3.132 | 3.826 | 24 | 12 |
| retain-sparse/500/12 | 2.044 | 2.029 | 1.976 | 1.886 | 0.405 | 12 | 0 |
| pair-ordinary/500/12 | 2.887 | 2.582 | 0.620 | 0.447 | 0.522 | 12 | 0 |
| shape-collision/60/12 | 15.569 | 16.750 | 16.279 | 17.756 | 21.214 | 720 | 720 |
| independent/40/6 | 1.468 | 1.778 | 1.101 | 1.050 | 1.183 | 12 | 0 |
| retained-equal/40/6 | 0.452 | 0.447 | 0.545 | 0.471 | 0.576 | 6 | 0 |

### Retained recheck, eleven medians, hash seed 2

| Workload | e | direct | slice | memo | retain | e materializations | retain materializations |
|---|---:|---:|---:|---:|---:|---:|---:|
| reported/partial/12 | 29.924 | 33.919 | 30.819 | 29.944 | 30.896 | 268 | 268 |
| tiny/60/2/12 | 25.886 | 25.680 | 26.142 | 25.844 | 25.459 | 720 | 720 |
| pair/500/12 | 4.881 | 2.824 | 0.988 | 0.865 | 0.839 | 24 | 0 |
| pair-mixed/500/12 | 5.039 | 5.205 | 4.591 | 3.144 | 3.240 | 24 | 12 |
| pair-different/500/12 | 4.649 | 6.688 | 4.561 | 5.479 | 4.862 | 24 | 24 |
| pair-cross/500/12 | 4.816 | 2.850 | 2.748 | 0.774 | 0.822 | 24 | 0 |
| pair-survive/500/12 | 5.175 | 5.445 | 3.031 | 2.819 | 2.966 | 24 | 12 |
| retain-sparse/500/12 | 2.078 | 2.041 | 1.911 | 1.884 | 0.401 | 12 | 0 |
| shape-collision/60/12 | 15.354 | 16.049 | 17.544 | 16.794 | 17.533 | 720 | 720 |

Materialization counts refer to certified F33e child deltas, not all
Expr constructions or ordinary sum publications. Counts are final
repetition per policy. The first untimed retained map may already
establish a source comparison certificate, so timed builds may be zero.

Sparse pair (12 maps, cold counts): direct 12,024 source walk visits;
slice 11,970 term comparison upper bound and 23,940 copied reference
upper bound; memo one slice, 999 examined entries bound, 1,998 reference
copies bound, two exact difference entries retained and reused 11 times.
All 24 distinct changed child delta publications avoided. Retained memo
borrows the certificate for all 12 timed comparisons, zero source walks
or slice trials. Mixed equal/unequal maps use the same exact difference
certificate, six cancellations, six misses. Pair-cross requires a
full discrepancy walk initially, but reuses five exact difference
entries; incoming equality shortcut isn't valid here. Pair-different
(no proof) uses retained slices to avoid the repeated Python term walk,
but still publishes both children. Shape-collision after one failed
candidate attempt per map, 696 subsequent skipped comparisons across
12 maps; no equality conjectured. #22240, tiny controls: no equality
queries, still skeleton/bookkeeping overhead. Retain additionally
filters 1,344 postings in reported workload (no match). In the retained
sparse match, 12 exact retained-term cancellations, all 12 changed
children never materialize; one-record proof, 12 warm hits.

## Memory

Three medians incremental retained/peak KiB (prebuilt source, GC and
cleared caches). Includes other surviving allocations, not total source.

| Workload | e | direct | slice | memo | retain |
|---|---:|---:|---:|---:|---:|
| reported/partial/12 | 130.12/693.71 | 133.15/699.03 | 133.12/698.77 | 133.16/698.80 | 133.16/699.09 |
| tiny/60/2/12 | 219.48/778.91 | 223.53/771.41 | 223.51/771.38 | 223.57/771.23 | 223.57/771.23 |
| pair/500/12 | 773.76/1067.54 | 774.73/940.41 | 774.77/940.41 | 775.42/940.48 | 775.42/940.48 |
| pair-different/500/12 | 774.49/1084.05 | 775.52/1106.31 | 775.55/1106.50 | 775.62/1106.56 | 775.62/1106.68 |
| retain-sparse/500/12 | 664.59/848.87 | 664.85/851.76 | 664.85/851.76 | 664.91/851.82 | 666.25/845.29 |
| shape-collision/60/12 | 176.91/614.23 | 181.80/636.09 | 181.80/636.09 | 181.87/636.15 | 181.90/636.30 |

Pair: 773.76/1067.54 KiB baseline vs 775.42/940.48 memo (similar retained
session, lower peak because both output child publications avoided).
Pair-different: higher peak 1084.05 -> 1106.56 KiB and slight extra
retained allocation. No blanket reduction. Some of the small retained
increase is per-session source identity set and optional certificate
storage, not specifically just the two discrepancy entries.

## Interpretation

A positive equality proof is also a reusable fact about the two
original bodies, not merely today's transformed values. Their exact
symmetric difference can be tiny relative to either body. For sparse
repeated transformations, the reusable comparison fact removes the
whole-source visit, as F33e removed publication. The slice shortcut
is a useful first refinement without any persistent source comparison
state, at the cost of temporary reference copies. Retained key proof
allows Add.merge to consume the changed contribution before constructing
the expression even when its matching counterpart was not affected.

The policies deliberately do not prove general polynomial equality,
do not compare independently unresolved PendingMerge bodies, and do
not globally match all pairs in ambiguous buckets. Ordinary boundary
remains complete; equality proof only saves work when it is useful.
All-survive and shape-collision workloads may pay overhead, cold
acquisition remains substantial, and #22240 gains no new cancellation
benefit. Keep memo and retained alternatives experimental rather than
make indiscriminate equality speculation a default. For next work,
look at what an actual consumer of surviving changed bodies requests
before final publication (especially reported case); also consider
exact identity of independently relayed unresolved receivers, only
where justified. Do not continue tuning cutoffs without a demonstrated
consumer.

## Reproduction

Use adjacent F32/F33 scripts and the exact reported expression.
Checkout the user-rebased MORPH base package (sympy/ tree SHA above),
or overlay the two verified files on the original combined archive;
synthetic _version.py as noted. Run from scripts directory.
```sh
export PYTHONPATH=/path/to/r_rebased
PYTHONHASHSEED=1 python3.13 f33e.py audit
PYTHONHASHSEED=1 python3.13 f33f.py audit
PYTHONHASHSEED=1 python3.13 f33f.py verify --n 600 --seed 3361
PYTHONHASHSEED=2 python3.13 f33f.py verify --n 600 --seed 6361
PYTHONHASHSEED=3 SYMPY_USE_CACHE=no python3.13 f33f.py verify --n 150 --seed 9361
PYTHONHASHSEED=1 python3.13 f33f.py bench --reps 7
PYTHONHASHSEED=1 python3.13 f33f.py bench --reps 7 --warm
PYTHONHASHSEED=1 python3.13 f33f.py memory --reps 3 --select reported/partial/12 tiny/60/2/12 pair/500/12 pair-different/500/12 retain-sparse/500/12 shape-collision/60/12
PYTHONHASHSEED=2 python3.13 f33f.py bench --reps 11 --warm --select reported/partial/12 tiny/60/2/12 pair/500/12 pair-mixed/500/12 pair-different/500/12 pair-cross/500/12 pair-survive/500/12 retain-sparse/500/12 shape-collision/60/12
PYTHONHASHSEED=2 python3.13 f33f.py bench --reps 7 --warm --select pair/100/6 pair/500/6 pair/2000/6 pair-cross/2000/6 retain-sparse/2000/6
```

## Width scaling

Six maps, retained, seven medians, hash seed 2. Pair width 2*n+2 original terms per child including constant.

| Workload | e | direct | slice | memo | retain | timed memo source/slice visits |
|---|---:|---:|---:|---:|---:|---:|
| pair/100/6 | 1.1469 | 0.6169 | 0.4364 | 0.3836 | 0.4290 | 0 |
| pair/500/6 | 2.4323 | 1.4532 | 0.5362 | 0.4629 | 0.5344 | 0 |
| pair/2000/6 | 6.5381 | 4.0601 | 0.6689 | 0.4718 | 0.4982 | 0 |
| pair-cross/2000/6 | 7.1035 | 4.5061 | 4.2817 | 0.4745 | 0.4474 | 0 |
| retain-sparse/2000/6 | 3.1469 | 3.3810 | 3.4258 | 3.3765 | 0.2620 | 0 |

This is a warm, sparse, deliberately equal/canceling case. Original acquisition and first exact proof excluded. The small repeated proof cost depends on changes, not whole-source width. No general claim about all-survive workloads.
