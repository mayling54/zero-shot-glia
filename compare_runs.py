import sys, pandas as pd
R = sys.argv[1]
runs = {"main (seed 0, cap 3000)": f"{R}/loso_results.csv", "seed 1": f"{R}/seed1/loso_results.csv",
        "seed 2": f"{R}/seed2/loso_results.csv", "cap 6000 (seed 0)": f"{R}/cap6000/loso_results.csv"}
dfs = []
for name, p in runs.items():
    try:
        d = pd.read_csv(p); d["run"] = name; dfs.append(d)
    except FileNotFoundError:
        print(f"missing: {p}")
d = pd.concat(dfs)
print("Median balanced accuracy per run:")
print(d.groupby(["method", "run"]).balanced_accuracy.median().unstack().round(3).to_string())
w = d.pivot_table(index="study", columns="run", values="balanced_accuracy", aggfunc="min")
print("\nLowest of the 3 methods, per study and run:")
print(w.loc[w.min(axis=1).sort_values().index].round(3).to_string())
d.to_csv(f"{R}/robustness_all_runs.csv", index=False)
