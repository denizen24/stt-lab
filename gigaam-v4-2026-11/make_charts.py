import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
C3, C4, CR, CG = '#4C78A8', '#E4572E', '#59A14F', '#9AA0A6'

# 1. WER by model (numbers from report section 3)
models = ['GigaAM-v3 (чистовик)', 'GigaAM-v4 (чистовик)', 'v4 поток 640 мс', 'v4 поток 320 мс', 'v4 поток 160 мс', 'Deepgram nova-3', 'T-one + KenLM', 'Parakeet TDT v3']
box = [11.4, 13.8, 14.4, 15.3, None, None, None, None]
mb = [11.04, 13.90, 14.38, 15.01, 15.99, 16.01, 21.81, 22.82]
y = np.arange(len(models))[::-1]
fig, ax = plt.subplots(figsize=(9, 5.2))
h = 0.38
for i, m in enumerate(models):
    if box[i] is not None:
        ax.barh(y[i] + h/2, box[i], h, color=C3, label='сервер A (8 vCPU, AVX-512)' if i == 0 else None)
        ax.text(box[i] + 0.2, y[i] + h/2, f'{box[i]:.1f}'.replace('.', ','), va='center', fontsize=9)
    colorB = C4 if i < 5 else CG
    ax.barh(y[i] - h/2 if box[i] is not None else y[i], mb[i], h if box[i] is not None else h*1.6, color=colorB,
            label=('машина B (6 vCPU, без AVX2)' if i == 0 else ('архив машины B (одно значение)' if i == 5 else None)))
    ax.text(mb[i] + 0.2, (y[i] - h/2) if box[i] is not None else y[i], f'{mb[i]:.2f}'.replace('.', ','), va='center', fontsize=9)
ax.set_yticks(y); ax.set_yticklabels(models)
ax.set_xlabel('WER, % (меньше лучше)'); ax.set_xlim(0, 26)
ax.set_title('WER на четырёх записях (2 ч 21 мин), эталон смещён в пользу v3', fontsize=11)
hnd, lab = ax.get_legend_handles_labels(); ax.legend(hnd, lab, loc='upper right', fontsize=9, frameon=False)
fig.tight_layout(); fig.savefig('01_wer_by_model.png', dpi=160); plt.close(fig)

# 2. Speed vs threads (report section 17.3, 300 s fragment, minutes per hour of audio)
th = [1, 2, 4, 8]
data = {
 'PyTorch': {'v3': [11.05, 5.85, 3.25, 1.94], 'v4': [7.75, 4.2, 2.19, 1.31], 'n1': {'v4': [0], 'v3': []}},
 'ONNX Runtime': {'v3': [12.25, 6.9, 5.46, 6.0], 'v4': [10.64, 5.57, 3.29, 2.56], 'n1': {'v4': [0], 'v3': [0, 3]}},
}
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, (name, d) in zip(axs, data.items()):
    for k, c in (('v3', C3), ('v4', C4)):
        ax.plot(th, d[k], '-', color=c, lw=2, label=f'GigaAM-{k}')
        for j, (x, v) in enumerate(zip(th, d[k])):
            ax.plot(x, v, 'o', color=c if j not in d['n1'][k] else 'white', mec=c, ms=8, zorder=3)
    ax.set_xscale('log', base=2); ax.set_xticks(th); ax.set_xticklabels(th)
    ax.set_xlabel('потоков'); ax.set_title(name)
    ax.grid(alpha=.25)
axs[0].set_ylabel('минут обработки на час аудио (меньше лучше)')
axs[0].legend(frameon=False)
fig.suptitle('Скорость чистовика по потокам, сервер A. Пустые точки: остался один зачётный прогон', fontsize=10)
fig.tight_layout(); fig.savefig('02_speed_vs_threads.png', dpi=160); plt.close(fig)

# 3. Blind listening (report section 16.8)
types = ['замена', 'пропуск/\nвставка', 'короткое\nслово', 'длинное', 'термин/\nлатиница', 'разговорная\nформа']
v3 = [7, 3, 4, 5, 2, 4]; v4 = [7, 3, 4, 2, 5, 0]; rc = [0, 2, 0, 0, 2, 0]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={'width_ratios': [1, 2.4]})
a1.bar(['v3', 'v4', 'Recorder'], [25, 21, 4], color=[C3, C4, CR])
for i, v in enumerate([25, 21, 4]): a1.text(i, v + .4, str(v), ha='center')
a1.set_title('Всего 50 мест'); a1.set_ylabel('побед на слух')
x = np.arange(len(types)); w = .26
a2.bar(x - w, v3, w, color=C3, label='v3'); a2.bar(x, v4, w, color=C4, label='v4'); a2.bar(x + w, rc, w, color=CR, label='Recorder')
a2.set_xticks(x); a2.set_xticklabels(types, fontsize=9); a2.legend(frameon=False); a2.set_title('По типам расхождений (4-14 мест на тип)')
fig.suptitle('Слепое прослушивание: 25 против 21, p = 0,66, ничья', fontsize=11)
fig.tight_layout(); fig.savefig('03_blind_test.png', dpi=160); plt.close(fig)

# 4. Gap v4 minus v3 by different references (sections 7 and 16)
labels = ['запись 1-на-1\nэталон из 3 моделей', 'запись 1-на-1\nэталон из 2 моделей', 'два созвона\nэталон из 2 моделей',
          'двухчасовой созвон\nпротив Recorder', 'двухчасовой созвон\nна слух (оценка)']
vals = [0.4, 2.7, 3.1, 2.4, -0.6]
lo = [None, None, None, 1.87, -2.3]; hi = [None, None, None, 2.94, 1.1]
cols = [C3, C3, C3, CG, CR]
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.bar(range(5), vals, color=cols)
for i, v in enumerate(vals):
    top = hi[i] if hi[i] is not None else v
    bot = lo[i] if lo[i] is not None else v
    ax.text(i, (top + 0.12) if v >= 0 else (bot - 0.4), f'{v:+.1f}'.replace('.', ','), ha='center', fontsize=10)
    if lo[i] is not None: ax.errorbar(i, v, yerr=[[v - lo[i]], [hi[i] - v]], color='black', capsize=5)
ax.axhline(0, color='black', lw=.8); ax.set_ylim(-3, 3.8)
ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel('v4 минус v3, п.п. WER (плюс: v3 лучше)')
ax.set_title('Разрыв v3 и v4 зависит от того, как собран эталон. Усы: 95% интервал', fontsize=11)
fig.tight_layout(); fig.savefig('04_gap_by_reference.png', dpi=160); plt.close(fig)
print('ok')
