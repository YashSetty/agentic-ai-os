"""Experiment C (decision-time sensitivity): live LLM ranking with the decision time charged as 0 s.
Compares, on the same 8 windows (load 0.9, failure seed 1):
  agentic @ 0 s      results/latency0/per_run.csv          (this run)
  agentic @ measured results/medium/per_run.csv  (paper Table 1, about 5.4 s per decision)
  agentic-nollm      results/medium/per_run.csv
"""
import pandas as pd
cols = ['avg_latency_s', 'util_pct', 'avg_recovery_s', 'violation_rate_pct', 'fairness_jain']
new = pd.read_csv('results/latency0/per_run.csv')
new = new[new.strategy == 'agentic'].assign(strategy='agentic @ 0 s')
ref = pd.read_csv('results/medium/per_run.csv')
ref = ref[(ref.load == 0.9) & (ref.seed == 1) & ref.strategy.isin(['agentic', 'agentic-nollm'])]
ref = ref.replace({'strategy': {'agentic': 'agentic @ measured'}})
df = pd.concat([new, ref])
print('\n=== Mean over 8 windows (load 0.9, seed 1) ===')
print(df.groupby('strategy')[cols + ['avg_decision_latency_s']].mean().round(2).to_string())
p = df.pivot_table(index='window_id', columns='strategy', values='avg_latency_s')
p['0s_minus_nollm'] = p['agentic @ 0 s'] - p['agentic-nollm']
print('\n=== Mean task latency per window (s) ===')
print(p.round(0).to_string())
print(f"\nWindows where LLM @ 0 s has lower latency than no-LLM: {(p['0s_minus_nollm'] < 0).sum()} of {len(p)}")
print('\nDONE. Tell Claude the latency-0 run has finished.')
