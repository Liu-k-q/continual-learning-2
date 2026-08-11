import os

base = "outputs/table1_full_metrics"
n = 0
freed = 0
for dp, _, fs in os.walk(base):
    for f in fs:
        if f.endswith(".pt"):
            p = os.path.join(dp, f)
            try:
                sz = os.path.getsize(p)
                if sz > 0:
                    # truncate to free disk blocks without deleting the file
                    with open(p, "wb"):
                        pass
                    freed += sz
                n += 1
            except OSError as e:
                print("ERR", p, repr(e)[:100])
import shutil
print("touched %d .pt files, freed %.2f GB" % (n, freed / 1e9))
print("F: free now = %.2f GB" % (shutil.disk_usage("F:/").free / 1e9))
