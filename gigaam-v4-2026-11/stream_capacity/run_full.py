import sys, json, time, os, threading, psutil, torch, gigaam, subprocess
model_name = sys.argv[1]; files = sys.argv[2:]
torch.set_num_threads(int(os.environ.get('THREADS', '8')))
proc = psutil.Process(); peak = [0]; stop = [False]
def mon():
    while not stop[0]:
        peak[0] = max(peak[0], proc.memory_info().rss); time.sleep(0.2)
threading.Thread(target=mon, daemon=True).start()
t0 = time.time(); m = gigaam.load_model(model_name, device='cpu'); load_s = time.time() - t0
res = dict(model=model_name, threads=torch.get_num_threads(), torch=torch.__version__, load_s=load_s, files={})
for f in files:
    dur = float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',f]))
    c0 = proc.cpu_times(); w0 = time.time()
    r = m.transcribe_longform(f)
    wall = time.time() - w0; c1 = proc.cpu_times()
    cpu = (c1.user + c1.system) - (c0.user + c0.system)
    heads = r if isinstance(r, dict) else {'': r}
    texts = {h: ' '.join(s.text for s in v.segments) for h, v in heads.items()}
    res['files'][os.path.basename(f)] = dict(duration_s=dur, wall_s=wall, cpu_s=cpu, rtf=wall/dur,
        min_per_hour=wall/dur*60, avg_cores=cpu/wall, texts=texts, nseg=len(next(iter(heads.values())).segments))
    print(f'{os.path.basename(f)} dur={dur:.0f}s wall={wall:.1f}s rtf={wall/dur:.3f} cores={cpu/wall:.2f} rss_peak={peak[0]/2**30:.2f}GB', flush=True)
stop[0] = True; res['rss_peak_gb'] = peak[0]/2**30
json.dump(res, open(f'out/full_{model_name}.json', 'w'), ensure_ascii=False, indent=1)
print('DONE', res['rss_peak_gb'], flush=True)
