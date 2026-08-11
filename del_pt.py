import os, sys

base = "outputs/table1_full_metrics"
start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
count = int(sys.argv[2]) if len(sys.argv) > 2 else 49

items = []
for dp, _, fs in os.walk(base):
    for f in fs:
        if f.endswith(".pt"):
            p = os.path.join(dp, f)
            try:
                items.append((os.path.getsize(p), p))
            except OSError:
                pass
items.sort(reverse=True)  # biggest first
shard = items[start:start + count]
deleted = 0
freed = 0
for s, p in shard:
    try:
        os.remove(p)
        deleted += 1
        freed += s
    except FileNotFoundError:
        pass
    except Exception as e:
        print("FAIL", p, repr(e)[:100])
print("shard start=%d count=%d -> deleted %d, freed %.2f GB (remaining .pt=%d)" %
      (start, count, deleted, freed / 1e9, max(0, len(items) - (start + deleted))))
