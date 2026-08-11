"""汇总 Embodied-Ego-B 实验结果，输出 Table 1 格式."""
import json, statistics
from pathlib import Path
from collections import defaultdict

root = Path('outputs/embodied_ego_b_e3')
results = defaultdict(lambda: defaultdict(dict))

for d in sorted(root.iterdir()):
    if not d.is_dir():
        continue
    rf = d / 'result.json'
    if not rf.exists():
        continue
    data = json.loads(rf.read_text())
    parts = d.name.split('_', 1)
    seed = parts[0]
    method = parts[1]
    for mname, mdata in data.get('results', {}).items():
        acc = mdata.get('average_accuracy', 0) * 100
        prec = mdata.get('average_precision', 0) * 100
        rec = mdata.get('average_recall', 0) * 100
        f1 = mdata.get('average_f1', 0) * 100
        forg = mdata.get('forgetting', 0) * 100
        inf = mdata.get('private_components', 0) + mdata.get('shared_components', 0)
        results[mname][seed] = dict(acc=acc, prec=prec, rec=rec, f1=f1, forg=forg, inf=inf)

method_names = ['linear_probe', 'baseline_a', 'dual_lora', 'inflora', 'facade']
display_names = ['Linear Probe', 'Independent LoRA', 'DualLoRA', 'InfLoRA', 'FACADE']
independent_comps = 960

print("Embodied-Ego-B 10T Results (Table 1 format):")
print("=" * 110)
header = f"{'Method':20s} | {'Avg Acc':>16s} | {'Prec':>16s} | {'Recall':>16s} | {'F1':>16s} | {'Inf comps':>12s} | {'Ratio':>10s}"
print(header)
print("-" * 110)

for mname, dname in zip(method_names, display_names):
    m = results[mname]
    seeds = sorted(m.keys())
    accs = [m[s]['acc'] for s in seeds]
    precs = [m[s]['prec'] for s in seeds]
    recs = [m[s]['rec'] for s in seeds]
    f1s = [m[s]['f1'] for s in seeds]
    infs = [m[s]['inf'] for s in seeds]

    def stats(vals):
        m = statistics.mean(vals)
        s = statistics.stdev(vals) if len(vals) > 1 else 0
        return m, s

    a_m, a_s = stats(accs)
    p_m, p_s = stats(precs)
    r_m, r_s = stats(recs)
    f_m, f_s = stats(f1s)
    i_m, i_s = stats(infs)
    ratio_m = i_m / independent_comps
    ratio_s = i_s / independent_comps

    row = (f"{dname:20s} | {a_m:6.2f}±{a_s:5.2f}   | "
           f"{p_m:6.2f}±{p_s:5.2f}   | {r_m:6.2f}±{r_s:5.2f}   | "
           f"{f_m:6.2f}±{f_s:5.2f}   | {i_m:6.0f}±{i_s:5.0f}   | {ratio_m:.3f}±{ratio_s:.3f}")
    print(row)

    # LaTeX format for paper
    latex = (f"& \\textbf{{FACADE}}" if dname == "FACADE" else f"& {dname}")
    latex = f"{latex} & {a_m:.2f}\\pm{a_s:.2f} & {p_m:.2f}\\pm{p_s:.2f} & {r_m:.2f}\\pm{r_s:.2f} & {f_m:.2f}\\pm{f_s:.2f} & {i_m:.0f}\\pm{i_s:.0f} & {ratio_m:.3f}\\pm{ratio_s:.3f}"
    print(f"  LaTeX: {latex}")

print()
print("Per-seed details:")
for mname, dname in zip(method_names, display_names):
    m = results[mname]
    seeds = sorted(m.keys())
    acc_str = ", ".join(f"{s}={m[s]['acc']:.2f}" for s in seeds)
    inf_str = ", ".join(f"{s}={m[s]['inf']}" for s in seeds)
    print(f"  {dname}: acc=[{acc_str}], inf=[{inf_str}]")
