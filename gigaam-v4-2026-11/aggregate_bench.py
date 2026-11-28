"""Re-aggregate runs.jsonl with stall detection (a run is a stall if its mean cores < 60% of the median of its group)."""
import json, sys, statistics as st
from collections import defaultdict
path = sys.argv[1]
rows = [json.loads(l) for l in open(path)]
g = defaultdict(list)
for r in rows: g[(r['runtime'], r['threads'], round(r['audio_s']), r['model'])].append(r)
def med(v): return st.median(v)
out = {}
for k, v in sorted(g.items()):
    cores_med = med([x['mean_cores'] for x in v])
    good = [x for x in v if x['mean_cores'] >= 0.6 * cores_med]
    out[k] = dict(n=len(v), n_good=len(good), stalls=[round(x['wall_s'], 1) for x in v if x not in good],
                  wall=[round(x['wall_s'], 1) for x in good], wall_med=med([x['wall_s'] for x in good]),
                  rtf_med=med([x['rtf'] for x in good]), mph_med=med([x['min_per_hour'] for x in good]),
                  cores_med=med([x['mean_cores'] for x in good]), peak_cores_med=med([x['peak_cores'] for x in good if x['peak_cores']]),
                  rss_med=med([x['peak_rss_mb'] for x in good]), load_med=med([x['load_s'] for x in good]),
                  wall_all_med=med([x['wall_s'] for x in v]))
print(json.dumps({'|'.join(map(str, k)): v for k, v in out.items()}, ensure_ascii=False, indent=1))
