import sqlite3
import collections

db = sqlite3.connect("/tmp/prof/dflash2_counting.sqlite")
cur = db.cursor()
# kernel timeline: name, start, end (ns)
q = """
SELECT s.value, k.start, k.end
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
ORDER BY k.start
"""
rows = cur.execute(q).fetchall()
print("kernels:", len(rows))
t0, t1 = rows[0][1], rows[-1][2]
print(f"window: {(t1-t0)/1e9:.2f}s")

gaps = []
for i in range(1, len(rows)):
    gap = rows[i][1] - rows[i-1][2]
    if gap > 100_000:  # >100us
        gaps.append((gap, rows[i-1][0], rows[i][0]))
tot_gap = sum(g[0] for g in gaps)
print(f"gaps >100us: {len(gaps)}, total {tot_gap/1e9:.2f}s "
      f"({tot_gap/(t1-t0)*100:.1f}% of window)")

# what surrounds the big gaps
before = collections.Counter()
after = collections.Counter()
pairs = collections.Counter()
for gap, b, a in gaps:
    if gap > 500_000:
        before[b[:48]] += 1
        after[a[:48]] += 1
        pairs[(b[:40], a[:40])] += 1
print("\n=== kernels BEFORE gaps >0.5ms ===")
for k, c in before.most_common(10):
    print(f"  {c:5d}  {k}")
print("\n=== kernels AFTER gaps >0.5ms ===")
for k, c in after.most_common(10):
    print(f"  {c:5d}  {k}")
print("\n=== top gap pairs (before -> after), with avg gap ===")
pairgap = collections.defaultdict(list)
for gap, b, a in gaps:
    if gap > 500_000:
        pairgap[(b[:40], a[:40])].append(gap)
for (b, a), gs in sorted(pairgap.items(), key=lambda x: -sum(x[1]))[:10]:
    print(f"  n={len(gs):4d} tot={sum(gs)/1e6:7.1f}ms avg={sum(gs)/len(gs)/1e3:6.0f}us  {b} -> {a}")

# gap size histogram
buckets = collections.Counter()
for gap, _, _ in gaps:
    if gap < 200_000: buckets["100-200us"] += 1
    elif gap < 500_000: buckets["200-500us"] += 1
    elif gap < 1_000_000: buckets["0.5-1ms"] += 1
    elif gap < 3_000_000: buckets["1-3ms"] += 1
    elif gap < 10_000_000: buckets["3-10ms"] += 1
    else: buckets[">10ms"] += 1
print("\n=== gap histogram ===")
for k in ("100-200us", "200-500us", "0.5-1ms", "1-3ms", "3-10ms", ">10ms"):
    print(f"  {k}: {buckets[k]}")
