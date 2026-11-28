# N live streams in one process sharing one v4_rnnt model; real-time pacing.
import sys, time, threading, json, os, torch, gigaam, numpy as np
from gigaam.streaming import GigaAMStreaming
ctx = int(sys.argv[1]); N = int(sys.argv[2]); secs = float(sys.argv[3]); intra = int(os.environ.get('INTRA', '1'))
torch.set_num_threads(intra)
model = gigaam.load_model('v4_rnnt', device='cpu')
audio = gigaam.load_audio(os.environ['AUDIO'])   # path to your own 16 kHz wav, set AUDIO=...
pkt = int(16 * ctx); dur = ctx / 1000
streams = [GigaAMStreaming(model, future_context_ms=ctx) for _ in range(N)]
lags = [[] for _ in range(N)]; proc = [[] for _ in range(N)]
start = time.perf_counter() + 2.0
def worker(k):
    off = int(k * 16000 * 97) % (audio.numel() - int(16000*secs) - 1)   # different place per stream
    s = streams[k]; n = int(secs / dur)
    for i in range(n):
        due = start + (i + 1) * dur            # packet fully "spoken" at this moment
        now = time.perf_counter()
        if due > now: time.sleep(due - now)
        t = time.perf_counter(); s.transcribe_partial(audio[off + i*pkt: off + (i+1)*pkt]); e = time.perf_counter()
        proc[k].append(e - t); lags[k].append(e - due)   # lag: result ready minus end of packet audio
th = [threading.Thread(target=worker, args=(k,)) for k in range(N)]
[t.start() for t in th]; [t.join() for t in th]
L = np.concatenate([np.array(x) for x in lags]) * 1000; P = np.concatenate([np.array(x) for x in proc]) * 1000
q = len(lags[0]) // 5
tailL = np.concatenate([np.array(x[-q:]) for x in lags]) * 1000
r = dict(ctx=ctx, N=N, secs=secs, intra=intra, lag_p50=float(np.percentile(L,50)), lag_p95=float(np.percentile(L,95)),
         lag_p95_last20pct=float(np.percentile(tailL,95)), lag_max=float(L.max()), proc_p50=float(np.percentile(P,50)), proc_p95=float(np.percentile(P,95)),
         latency_p95_est_ms=float(ctx + np.percentile(L,95)))
print(json.dumps(r), flush=True)
with open('out/conc.jsonl','a') as f: f.write(json.dumps(r)+'\n')
