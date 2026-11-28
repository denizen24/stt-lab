import sys, json, time, os, threading, psutil, torch, gigaam, numpy as np
ctx = int(sys.argv[1]); files = sys.argv[2:]
torch.set_num_threads(int(os.environ.get('THREADS', '8')))
proc = psutil.Process(); peak = [0]; stop = [False]
def mon():
    while not stop[0]:
        peak[0] = max(peak[0], proc.memory_info().rss); time.sleep(0.2)
threading.Thread(target=mon, daemon=True).start()
stream = gigaam.load_model('v4_rnnt', streaming=True, future_context_ms=ctx, device='cpu') if 'device' in gigaam.load_model.__code__.co_varnames else gigaam.load_model('v4_rnnt', streaming=True, future_context_ms=ctx)
res = dict(ctx_ms=ctx, threads=torch.get_num_threads(), files={})
pkt = int(16000 * ctx / 1000)
for f in files:
    stream.reset_state()
    audio = gigaam.load_audio(f); dur = audio.numel()/16000
    texts = {'e2e': [], 'raw': []}; times = []
    c0 = proc.cpu_times(); w0 = time.time()
    for i in range(0, audio.numel(), pkt):
        t = time.perf_counter(); part = stream.transcribe_partial(audio[i:i+pkt]); times.append(time.perf_counter() - t)
        for h, r in part.items(): texts[h].append(r.text)
    tail = stream.flush()
    for h, r in tail.items(): texts[h].append(r.text)
    wall = time.time() - w0; c1 = proc.cpu_times()
    a = np.array(times)*1000; n = len(a); q = max(1, n//10)
    res['files'][os.path.basename(f)] = dict(duration_s=dur, wall_s=wall, rtf=wall/dur,
        cpu_s=(c1.user+c1.system)-(c0.user+c0.system), packets=n,
        p50_ms=float(np.percentile(a,50)), p95_ms=float(np.percentile(a,95)), p99_ms=float(np.percentile(a,99)), max_ms=float(a.max()),
        p95_first10_ms=float(np.percentile(a[:q],95)), p95_last10_ms=float(np.percentile(a[-q:],95)),
        texts={h: ''.join(v) for h, v in texts.items()})
    r = res['files'][os.path.basename(f)]
    print(f"{os.path.basename(f)} ctx={ctx} rtf={r['rtf']:.3f} p50={r['p50_ms']:.1f} p95={r['p95_ms']:.1f} first10p95={r['p95_first10_ms']:.1f} last10p95={r['p95_last10_ms']:.1f} rss={peak[0]/2**30:.2f}GB", flush=True)
stop[0] = True; res['rss_peak_gb'] = peak[0]/2**30
json.dump(res, open(f'out/stream_{ctx}.json', 'w'), ensure_ascii=False, indent=1)
print('DONE', flush=True)
