#!/usr/bin/env python3
"""
Speed and resource benchmark: GigaAM-v3 e2e RNN-T vs GigaAM-v4 RNN-T, offline (full) mode, CPU only.

One fresh process per run (clean RSS peak). Order of timed runs alternates: v3, v4, v4, v3, v3, v4, ...
Each run: model load (timed separately) -> short warm-up on an excerpt -> full file with the same VAD segmentation.
No transcript text is saved or printed (safe for private audio): only word counts, timings, CPU and RAM.

Usage (see README_bench.md):
  python bench_gigaam.py --audio call.wav --runtime torch --threads 8 --repeats 3
  python bench_gigaam.py --audio call.wav --runtime onnx  --threads 6 --repeats 3
  python bench_gigaam.py --audio call.wav --runtime torch,onnx --scaling 1,2,4,8 --scaling-seconds 300
"""
import argparse, json, os, platform, statistics, subprocess, sys, time, threading, resource

V3, V4 = 'v3_e2e_rnnt', 'v4_rnnt'


def crop(src, dst, offset, seconds):
    import soundfile as sf
    info = sf.info(src); sr = info.samplerate
    a, _ = sf.read(src, start=int(offset * sr), frames=int(seconds * sr), dtype='float32')
    if a.ndim > 1: a = a.mean(1)
    sf.write(dst, a, sr, subtype='PCM_16')


def audio_seconds(path):
    import soundfile as sf
    i = sf.info(path); return i.frames / i.samplerate


# ------------------------------------------------------------------ worker
def worker(a):
    nthr = a.threads
    os.environ['OMP_NUM_THREADS'] = str(nthr); os.environ['MKL_NUM_THREADS'] = str(nthr)
    import psutil, torch, gigaam
    torch.set_num_threads(nthr)
    proc = psutil.Process()
    samples = []; stop = [False]; run_flag = [False]

    def sampler():
        last = proc.cpu_times(); lt = time.time()
        while not stop[0]:
            time.sleep(1.0)
            now = proc.cpu_times(); nt = time.time()
            if run_flag[0]:
                samples.append(((now.user + now.system) - (last.user + last.system)) / (nt - lt))
            last, lt = now, nt
    threading.Thread(target=sampler, daemon=True).start()

    t0 = time.time()
    if a.runtime == 'torch':
        model = gigaam.load_model(a.model, device='cpu', fp16_encoder=False)

        def run(path):
            r = model.transcribe_longform(path)
            heads = r if isinstance(r, dict) else {'': r}
            h = heads.get('e2e', next(iter(heads.values())))
            return sum(len(s.text.split()) for s in h.segments)
    else:
        from gigaam.onnx_utils import load_onnx, infer_onnx
        vad = load_onnx(os.path.join(a.onnx_dir, 'vad'), 'vad', num_threads=nthr)
        sess, cfg = load_onnx(os.path.join(a.onnx_dir, a.model), a.model, num_threads=nthr)

        def run(path):
            r = infer_onnx([path], cfg, sess, vad=vad, progress=False)
            txt = r['e2e'][0] if isinstance(r, dict) else r[0]
            return len(txt.split())
    load_s = time.time() - t0
    if a.warm_audio: run(a.warm_audio)               # warm-up on a short excerpt, not timed
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    c0 = proc.cpu_times(); w0 = time.time(); run_flag[0] = True
    words = run(a.audio)
    wall = time.time() - w0; run_flag[0] = False; c1 = proc.cpu_times(); stop[0] = True
    cpu = (c1.user + c1.system) - (c0.user + c0.system)
    dur = audio_seconds(a.audio)
    print('RESULT ' + json.dumps(dict(model=a.model, runtime=a.runtime, threads=nthr, audio_s=dur, load_s=load_s, wall_s=wall,
        rtf=wall / dur, min_per_hour=wall / dur * 60, cpu_s=cpu, mean_cores=cpu / wall, peak_cores=max(samples) if samples else None,
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, rss_after_load_warm_mb=base, words=words)), flush=True)


# ------------------------------------------------------------------ orchestrator
def run_worker(a, model, runtime, threads, audio, warm):
    cmd = [sys.executable, os.path.abspath(__file__), '--worker', '--model', model, '--runtime', runtime, '--threads', str(threads),
           '--audio', audio, '--warm-audio', warm, '--onnx-dir', a.onnx_dir, '--repo', a.repo]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), TOKENIZERS_PARALLELISM='false')
    out = subprocess.run(cmd, capture_output=True, text=True, env=env)
    for line in out.stdout.splitlines():
        if line.startswith('RESULT '): return json.loads(line[7:])
    raise RuntimeError('worker failed:\n' + out.stderr[-1500:])


def ensure_onnx(a):
    need = [m for m in (V3, V4, 'vad') if not os.path.isfile(os.path.join(a.onnx_dir, m, (m if m == 'vad' else m + '_encoder') + '.onnx'))]
    if not need: return
    code = ("import gigaam,sys\nfor n in sys.argv[2:]:\n m=gigaam.load_model(n,device='cpu',fp16_encoder=False);"
            "m.to_onnx(sys.argv[1]+'/'+n)\n")
    subprocess.run([sys.executable, '-c', code, a.onnx_dir] + need, check=True)


def median_stats(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    return dict(median=statistics.median(v), min=min(v), max=max(v)) if v else None


def schedule(repeats):
    order = []
    for i in range(repeats): order += [V3, V4] if i % 2 == 0 else [V4, V3]
    return order


def benchmark(a, runtime, threads, audio, warm, repeats, warmups, label, log):
    rows = {V3: [], V4: []}
    for m in (V3, V4)[:2]:
        for _ in range(warmups):
            print(f'[{label}] warm-up {m}', flush=True); run_worker(a, m, runtime, threads, audio, warm)
    for i, m in enumerate(schedule(repeats), 1):
        r = run_worker(a, m, runtime, threads, audio, warm); rows[m].append(r); log.write(json.dumps(r) + '\n'); log.flush()
        print(f'[{label}] run {i}/{2*repeats} {m}: wall {r["wall_s"]:.1f}s rtf {r["rtf"]:.4f} cores {r["mean_cores"]:.2f} rss {r["peak_rss_mb"]:.0f}MB', flush=True)
    return rows


def summarize(rows):
    keys = ['load_s', 'wall_s', 'rtf', 'min_per_hour', 'mean_cores', 'peak_cores', 'peak_rss_mb']
    out = {m: {k: median_stats(rows[m], k) for k in keys} for m in rows}
    out['words'] = {m: [r['words'] for r in rows[m]] for m in rows}
    out['ratio_v4_over_v3_median'] = {k: (out[V4][k]['median'] / out[V3][k]['median'] if out[V3][k] and out[V4][k] else None) for k in keys}
    return out


def md_table(title, s):
    L = [f'### {title}', '', '| Метрика | v3 медиана (мин-макс) | v4 медиана (мин-макс) | v4/v3 |', '|---|---|---|---|']
    names = dict(load_s='Загрузка модели, с', wall_s='Время прогона, с', rtf='RTF', min_per_hour='Минут на час аудио',
                 mean_cores='Среднее число ядер', peak_cores='Пик ядер (окно 1 с)', peak_rss_mb='Пик RAM, МБ')
    for k, n in names.items():
        a, b = s[V3][k], s[V4][k]
        if not a or not b: continue
        f = (lambda x: f'{x:.4f}') if k == 'rtf' else (lambda x: f'{x:.1f}' if x < 1000 else f'{x:.0f}')
        L.append(f'| {n} | {f(a["median"])} ({f(a["min"])}-{f(a["max"])}) | {f(b["median"])} ({f(b["min"])}-{f(b["max"])}) | {s["ratio_v4_over_v3_median"][k]:.2f} |')
    L.append(f'\nСлов (проверка одинаковости результата): v3 {s["words"][V3]}, v4 {s["words"][V4]}\n')
    return '\n'.join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--audio'); p.add_argument('--runtime', default='torch'); p.add_argument('--threads', type=int, default=os.cpu_count())
    p.add_argument('--repeats', type=int, default=3); p.add_argument('--warmups', type=int, default=1)
    p.add_argument('--scaling', default=''); p.add_argument('--scaling-seconds', type=float, default=300); p.add_argument('--scaling-offset', type=float, default=600)
    p.add_argument('--scaling-repeats', type=int, default=2); p.add_argument('--warm-offset', type=float, default=600); p.add_argument('--warm-seconds', type=float, default=60)
    p.add_argument('--outdir', default='bench_out'); p.add_argument('--onnx-dir', default='bench_onnx'); p.add_argument('--repo', default='')
    p.add_argument('--worker', action='store_true'); p.add_argument('--model'); p.add_argument('--warm-audio', default='')
    a = p.parse_args()
    if a.worker: return worker(a)
    os.makedirs(a.outdir, exist_ok=True)
    warm = os.path.join(a.outdir, 'warm.wav'); crop(a.audio, warm, a.warm_offset, a.warm_seconds)
    runtimes = a.runtime.split(',')
    if 'onnx' in runtimes: ensure_onnx(a)
    import torch
    env = dict(host=platform.node() and 'hidden', python=sys.version.split()[0], torch=torch.__version__, cpus=os.cpu_count(),
               cpu_model=next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), 'n/a') if os.path.exists('/proc/cpuinfo') else platform.processor(),
               avx2=('avx2' in open('/proc/cpuinfo').read()) if os.path.exists('/proc/cpuinfo') else None,
               avx512=('avx512f' in open('/proc/cpuinfo').read()) if os.path.exists('/proc/cpuinfo') else None,
               audio_s=audio_seconds(a.audio))
    try:
        import onnxruntime; env['onnxruntime'] = onnxruntime.__version__
    except Exception: pass
    if a.repo:
        try: env['gigaam_commit'] = subprocess.check_output(['git', '-C', a.repo, 'rev-parse', 'HEAD'], text=True).strip()
        except Exception: pass
    res = dict(env=env, main={}, scaling={}); md = ['# GigaAM v3 vs v4: бенчмарк скорости и ресурсов', '', '```', json.dumps(env, ensure_ascii=False, indent=1), '```', '']
    log = open(os.path.join(a.outdir, 'runs.jsonl'), 'a')
    for rt in runtimes:
        rows = benchmark(a, rt, a.threads, a.audio, warm, a.repeats, a.warmups, f'{rt} {a.threads}t full', log)
        res['main'][rt] = summarize(rows); md.append(md_table(f'{rt}, {a.threads} потоков, весь файл ({env["audio_s"]:.0f} с)', res['main'][rt]))
    if a.scaling:
        sc = os.path.join(a.outdir, 'scaling.wav'); crop(a.audio, sc, a.scaling_offset, a.scaling_seconds)
        for rt in runtimes:
            res['scaling'][rt] = {}
            for t in [int(x) for x in a.scaling.split(',')]:
                rows = benchmark(a, rt, t, sc, warm, a.scaling_repeats, 0, f'{rt} {t}t scaling', log)
                res['scaling'][rt][t] = summarize(rows)
            md.append(f'### Масштабирование по потокам, {rt}, фрагмент {a.scaling_seconds:.0f} с\n')
            md.append('| Потоков | v3 RTF | v4 RTF | v4/v3 RTF | v3 ядер | v4 ядер | v3 RAM МБ | v4 RAM МБ |\n|---|---|---|---|---|---|---|---|')
            for t, s in res['scaling'][rt].items():
                md.append(f'| {t} | {s[V3]["rtf"]["median"]:.4f} | {s[V4]["rtf"]["median"]:.4f} | {s["ratio_v4_over_v3_median"]["rtf"]:.2f} | {s[V3]["mean_cores"]["median"]:.2f} | {s[V4]["mean_cores"]["median"]:.2f} | {s[V3]["peak_rss_mb"]["median"]:.0f} | {s[V4]["peak_rss_mb"]["median"]:.0f} |')
            md.append('')
    json.dump(res, open(os.path.join(a.outdir, 'summary.json'), 'w'), ensure_ascii=False, indent=1)
    open(os.path.join(a.outdir, 'summary.md'), 'w').write('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
