"""Combined report: speed / memory of single layers (results/layers/<bench>) + quality on the synthetic tasks
(results/synth/<synth>, protocol v2) + quality per unit of state memory. Writes results/REPORT.md and results/figures/.

    python final_report.py [--layers rtx4090_bf16] [--synth synth_v2]

State sizes of the synthetic models at every eval length are measured once (SynthLM.state_bytes on a batch of that
length, needs a GPU) and cached in results/synth/<synth>/state_by_len.json.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from common import ROOT
from synth_report import best_sweep, load

DASH = "—"
# arch key of the synthetic runs -> (layer name in the layer benchmark, display name, family)
ARCHS = {
    "full_attn": ("full_attn-mha", "MHA", 0),
    "full_attn_gqa": ("full_attn-gqa4", "GQA", 0),
    "full_attn_mqa": ("full_attn-mqa", "MQA", 0),
    "mla": ("mla", "MLA", 0),
    "swa": ("swa", "SWA", 1),
    "nsa": ("nsa", "NSA", 1),
    "linear_attn": ("linear_attn", "Linear Attn", 2),
    "gla": ("gla", "GLA", 2),
    "mamba2": ("mamba2", "Mamba-2", 2),
    "gated_deltanet": ("gated_deltanet", "GDN", 2),
    "kda": ("kda", "KDA", 2),
    "flashrnn": ("flashrnn", "FlashRNN", 3),
    "flashrnn_1h": ("flashrnn", "FlashRNN (1 голова)", 3),
    "pararnn": ("pararnn", "ParaRNN", 3),
    "pararnn_1h": ("pararnn", "ParaRNN (1 голова)", 3),
}
VARIANTS = ("flashrnn", "pararnn")  # archs with a "_1h" (single-head) configuration in the synthetic sweep
FAMILIES = ["Полное внимание", "Окно / разреженное", "Линейное / SSM", "Нелинейные RNN"]
FAM_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4 (adjacent-validated)
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#ecebe6"
TASK_NAMES = {"mqar": "MQAR", "selective_copy": "Selective copying"}
SOLVED = 0.5  # quality per state memory is reported only for runs that solve the task at least this well


def fmt(v, p=3):
    return DASH if v is None or v != v else f"{v:.{p}f}"


def kib(b):
    return DASH if b is None else (f"{b / 1024:.0f}" if b >= 10 * 1024 else f"{b / 1024:.1f}")


# --------------------------------------------------------------------------- data

def synth_runs(sdir):
    """Per task: arch -> chosen run (MQAR params regime: best lr of the sweep; selective copying: final run)."""
    rows = load(sdir)
    best = best_sweep([r for r in rows if r.get("stage") == "sweep"])
    out = {"mqar": dict(best), "selective_copy": {}}
    for r in rows:
        if r.get("stage") == "final" and r["regime"] == "params":
            out[r["task"]][r["arch"]] = r
    # RNNs were swept in two configurations (heads of 32 / one head): keep the one with the better MQAR sweep run
    from train_synth import sweep_key
    for base in VARIANTS:
        cands = [a for a in (base, base + "_1h") if a in out["mqar"]]
        if len(cands) == 2:
            drop = max(cands, key=lambda a: sweep_key(out["mqar"][a]))
            for t in out.values():
                t.pop(drop, None)
    return out


def state_by_len(sdir, runs):
    """{run: {L: bytes per sample}} measured with SynthLM.state_bytes (cached)."""
    cache_f = sdir / "state_by_len.json"
    cache = json.loads(cache_f.read_text()) if cache_f.is_file() else {}
    todo = [r for t in runs.values() for r in t.values() if r["run"] not in cache]
    if todo:
        import torch

        from synth.model import SynthLM
        from synth.tasks import make_batch, vocab_size
        dev = torch.device("cuda")
        for r in todo:
            tc = r["task_cfg"]
            model = SynthLM(r["params"].get("layer", r["arch"]), r["impl"], r["params"], vocab_size(r["task"], tc), dev)
            g = torch.Generator(device=dev).manual_seed(0)
            res = {}
            for L in tc["eval_lens"]:
                x, _ = make_batch(r["task"], tc, 2, L, dev, g)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    res[str(L)] = model.state_bytes(x)
            cache[r["run"]] = res
            del model
            torch.cuda.empty_cache()
        cache_f.write_text(json.dumps(cache, indent=1))
    return cache


def layer_table(ldir):
    """Per layer: best implementation (lowest median latency) per mode at the seq_len sweep points, plus decode at
    B=64 (batch sweep, context 4096)."""
    d = pd.read_csv(ldir / "points.csv")
    d = d[d.status == "ok"]
    seq = d[d.sweep == "seq_len"]
    best = (seq.sort_values("latency_ms_median").groupby(["layer", "mode", "value"]).first().reset_index())
    dec = d[(d.sweep == "batch_size") & (d["mode"] == "decode")]
    dec64 = dec[dec.value == 64].sort_values("latency_ms_median").groupby("layer").first()
    return best, dec64


# --------------------------------------------------------------------------- plots

def style(ax):
    ax.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def family_legend(ax, loc="lower right"):
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, mec="white", ms=7, label=f)
                       for f, c in zip(FAMILIES, FAM_COLORS)], frameon=False, fontsize=7.5, loc=loc)


def label_points(ax, pts, logbase):
    """Direct labels. Points closer than ~0.6 octave (0.2 decade) in x and 0.08 in y share one label (names joined);
    a label whose neighbour on the left in the same y band is close goes below its point instead of above."""
    import math
    lx = lambda x: math.log(x, logbase) * (1 if logbase == 2 else 3)  # noqa: E731 - common scale for both bases
    groups = []
    for x, y, a in sorted(pts, key=lambda p: (p[0], -p[1])):
        for g in groups:
            if abs(lx(x) - lx(g[0])) < 0.6 and abs(y - g[1]) < 0.08:
                g[2].append(a)
                break
        else:
            groups.append([x, y, [a]])
    placed = []
    for x, y, archs in sorted(groups, key=lambda g: g[0]):
        text = ", ".join(ARCHS[a][1] for a in archs)
        below = any(abs(y - py) < 0.08 and 0 < lx(x) - lx(px) < 0.25 * plen and not pb for px, py, plen, pb in placed)
        ax.annotate(text, (x, y), xytext=(5, -11 if below else 4), textcoords="offset points", fontsize=7.5, color=INK)
        placed.append((x, y, len(text), below))


def scatter(ax, pts, xlabel, ylabel, logx=True, frontier=True, base=2):
    """pts: list of (x, y, arch). Family colour + direct label; Pareto frontier (higher y, lower x) dashed."""
    for x, y, a in pts:
        fam = ARCHS[a][2]
        ax.scatter(x, y, s=46, color=FAM_COLORS[fam], edgecolor="white", linewidth=1.5, zorder=3)
    label_points(ax, pts, base)
    front, top = [], -1 if frontier else 2
    for x, y, a in sorted(pts):
        if y > top:
            front.append((x, y))
            top = y
    if len(front) > 1:
        ax.plot(*zip(*front), color=INK2, lw=1, ls="--", zorder=2)
    if logx:
        ax.set_xscale("log", base=base)
    ax.set_xlabel(xlabel, color=INK2, fontsize=8.5)
    ax.set_ylabel(ylabel, color=INK2, fontsize=8.5)
    ax.set_ylim(-0.03, 1.05)
    style(ax)


def plots(runs, states, best, dec64, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {}

    # 1. quality vs state memory: task x length
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for i, task in enumerate(("mqar", "selective_copy")):
        for j, L in enumerate(("256", "2048")):
            pts = [(states[r["run"]][L] / 1024, r["final_acc"][L], a) for a, r in runs[task].items()
                   if r["final_acc"].get(L) is not None]
            scatter(axes[i, j], pts, f"состояние для decode после {L} токенов, КиБ на образец (log)", "accuracy")
            axes[i, j].set_title(f"{TASK_NAMES[task]}: длина {L}" + (" (длина обучения)" if L == "256" else
                                                                         " (8× длиннее обучения)"),
                                 loc="left", fontsize=10, color=INK)
    family_legend(axes[0, 0], "center right")
    fig.suptitle("Качество против памяти состояния (пунктир — Парето-фронт: выше и левее лучше)", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    names["quality_vs_state"] = "fig_quality_vs_state.png"
    fig.savefig(fig_dir / names["quality_vs_state"], dpi=130, facecolor="white")
    plt.close(fig)

    # 2. quality vs speed (layer benchmark at 64K, B=1, 16x64 heads)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    tr = best[(best["mode"] == "train") & (best.value == 65536)].set_index("layer")
    for ax, task, L in ((axes[0], "mqar", "256"), (axes[1], "selective_copy", "256")):
        pts = [(tr.loc[ARCHS[a][0], "latency_ms_median"], r["final_acc"][L], a) for a, r in runs[task].items()
               if ARCHS[a][0] in tr.index]
        scatter(ax, pts, "forward + backward слоя на 64K токенов, мс (log)", f"accuracy, длина {L}")
        ax.set_title(f"{TASK_NAMES[task]}: качество против скорости обучения", loc="left", fontsize=10, color=INK)
    pts = [(dec64.loc[ARCHS[a][0], "tokens_per_s"], runs["mqar"][a]["final_acc"]["2048"], a)
           for a in runs["mqar"] if ARCHS[a][0] in dec64.index]
    ax = axes[2]
    scatter(ax, pts, "decode, токенов/с (B=64, контекст 4K, log; правее лучше)", "accuracy, длина 2048",
            frontier=False, base=10)
    ax.set_title("MQAR на 2048 против скорости decode", loc="left", fontsize=10, color=INK)
    family_legend(axes[0], "center right")
    fig.suptitle("Качество против производительности (скорость — бенч одного слоя на RTX 4090, лучшая реализация)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    names["quality_vs_speed"] = "fig_quality_vs_speed.png"
    fig.savefig(fig_dir / names["quality_vs_speed"], dpi=130, facecolor="white")
    plt.close(fig)

    # 3. latency / state vs sequence length, best implementation, two family panels per mode
    groups = [("Softmax-внимание", ["full_attn", "full_attn_gqa", "full_attn_mqa", "mla", "swa", "nsa"]),
              ("Линейное / SSM", ["linear_attn", "gla", "mamba2", "gated_deltanet", "kda"]),
              ("Нелинейные RNN", ["flashrnn", "pararnn"])]
    modes = [("forward", "forward, мс"), ("train", "forward + backward, мс"), ("decode", "decode, мс на токен")]
    fig, axes = plt.subplots(len(groups), 3, figsize=(15, 4 * len(groups)), sharey="col")
    for gi, (gname, archs) in enumerate(groups):
        for mi, (mode, ylab) in enumerate(modes):
            ax = axes[gi, mi]
            for k, a in enumerate(archs):
                s = best[(best.layer == ARCHS[a][0]) & (best["mode"] == mode)].sort_values("value")
                if s.empty:
                    continue
                ax.plot(s.value, s.latency_ms_median, color=SLOTS[k], lw=2, marker="o", ms=3.5, mec="white",
                        label=f"{ARCHS[a][1]} ({s.impl.iloc[-1]})")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("длина последовательности (контекст для decode)", color=INK2, fontsize=8.5)
            ax.set_ylabel(ylab, color=INK2, fontsize=8.5)
            ax.set_title(f"{gname}: {mode}", loc="left", fontsize=10, color=INK)
            style(ax)
            ax.legend(frameon=False, fontsize=7, loc="center left" if mode == "decode" else "upper left")
    fig.suptitle("Латентность одного слоя (B=1, 16 голов × 64, bf16, RTX 4090; лучшая реализация на каждой длине)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    names["latency"] = "fig_latency_vs_length.png"
    fig.savefig(fig_dir / names["latency"], dpi=130, facecolor="white")
    plt.close(fig)
    return names


# --------------------------------------------------------------------------- report

def write(lname, sname):
    ldir, sdir = ROOT / "results" / "layers" / lname, ROOT / "results" / "synth" / sname
    out = ROOT / "results"
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    runs = synth_runs(sdir)
    states = state_by_len(sdir, runs)
    best, dec64 = layer_table(ldir)
    names = plots(runs, states, best, dec64, fig_dir)
    def shown(a):  # one row per RNN: the configuration kept by synth_runs (the base one if none was trained)
        base = a.removesuffix("_1h")
        if base not in VARIANTS:
            return True
        kept = [v for v in (base, base + "_1h") if any(v in t for t in runs.values())]
        return a == (kept[0] if kept else base)
    order = [a for a in ARCHS if shown(a)]
    layer_order = [a for a in ARCHS if not a.endswith("_1h")]

    def b(layer, mode, T, col="latency_ms_median"):
        s = best[(best.layer == layer) & (best["mode"] == mode) & (best.value == T)]
        return None if s.empty else s.iloc[0][col]

    L = ["# Сравнение механизмов смешивания токенов: производительность и качество", "",
         "Сгенерировано `final_report.py`; вручную не редактировать. Подробности и все точки: "
         f"[бенч слоёв](layers/{lname}/LAYERS.md), [синтетические задачи](synth/{sname}/SYNTH.md).", "",
         "## Как читать", "",
         "- **Производительность** — бенч одного случайно инициализированного слоя на RTX 4090 (bf16, B=1, "
         "16 голов × 64, d=1024), лучшая из реализаций (PyTorch / SDPA / FlashAttention-2 / FlexAttention / "
         "Triton-ядра fla и mamba_ssm). Медиана по итерациям, тайминг CUDA-событиями.",
         "- **Качество** — маленькие LM (2 блока, ~260K параметров без эмбеддингов, сопоставимое число параметров) "
         "на MQAR и selective copying, обучение на длине 256, тест на 256…2048. Протокол v2: WSD-расписание, lr "
         "подобран под каждую архитектуру из {1e-4, 1e-3, 1e-2} на MQAR, один seed.",
         "- **Память состояния** — байты на образец, которые нужно держать для decode после prefill длины L "
         "(KV-кэш у внимания, рекуррентное состояние и состояние свёрток у остальных; сумма по слоям, bf16 / fp32 "
         "как хранит реализация). У полного внимания, MLA и NSA она растёт с L, у SWA ограничена окном, у "
         "рекуррентных постоянна.",
         "- **FlashRNN и ParaRNN** (нелинейные RNN, скрытое состояние = d) обучались в двух конфигурациях: головы по 32, "
         "как у остальных слоёв, и одна голова на всё d (полная рекуррентная матрица LSTM / полная входная проекция "
         "GRU); в таблицах — лучшая по val loss на MQAR, обе есть в SYNTH.md.",
         f"- **Качество на единицу памяти** — accuracy / МиБ состояния; считается только там, где модель решает "
         f"задачу (accuracy ≥ {SOLVED}), иначе отношение поощряло бы маленькое состояние без качества.", ""]

    # --- scorecard
    L += ["## Сводная таблица", "",
          "Скорость — слой на 64K токенов; decode — B=64, контекст 4K; качество — тест, длина обучения 256 / 2048.", "",
          "| архитектура | реализация | forward 64K, мс | fwd+bwd 64K, мс | decode B=64, ток/с | состояние слоя на 64K | "
          "MQAR 256 / 2048 | Sel. copy 256 / 2048 | lr |",
          "|---|---|---|---|---|---|---|---|---|"]
    for a in order:
        layer, disp, _ = ARCHS[a]
        st = b(layer, "prefill", 65536, "state_kib")
        mq, sc = runs["mqar"].get(a), runs["selective_copy"].get(a)
        lr = (mq or sc or {}).get("lr")
        dec = dec64.loc[layer, "tokens_per_s"] if layer in dec64.index else None
        L.append(f"| {disp} | {b(layer, 'train', 65536, 'impl') or DASH} | {fmt(b(layer, 'forward', 65536), 1)} | "
                 f"{fmt(b(layer, 'train', 65536), 1)} | {DASH if dec is None else f'{dec:,.0f}'} | "
                 f"{DASH if st is None else (f'{st / 1024:.1f} МиБ' if st >= 1024 else f'{st:.0f} КиБ')} | "
                 f"{fmt(mq['final_acc']['256']) if mq else DASH} / {fmt(mq['final_acc']['2048']) if mq else DASH} | "
                 f"{fmt(sc['final_acc']['256']) if sc else DASH} / {fmt(sc['final_acc']['2048']) if sc else DASH} | "
                 f"{DASH if lr is None else f'{lr:g}'} |")
    L += ["", "GQA и MQA на MQAR не обучались (только selective copying, lr от MHA). NSA в decode медленная из-за "
          "реализации fla (на каждый токен пересчитываются выбор блоков и сжатые ключи), а не из-за метода.", ""]

    # --- quality per state memory
    L += ["## Качество на единицу памяти состояния", "",
          f"accuracy / МиБ состояния модели (2 слоя); «—» — модель не решает задачу на этой длине (accuracy < {SOLVED}).",
          ""]
    for task in ("mqar", "selective_copy"):
        L += [f"### {TASK_NAMES[task]}", "",
              "| архитектура | d_model | состояние @256, КиБ | acc @256 | acc / МиБ @256 | состояние @2048, КиБ | "
              "acc @2048 | acc / МиБ @2048 |", "|---|---|---|---|---|---|---|---|"]
        rows = []
        for a in order:
            r = runs[task].get(a)
            if r is None:
                continue
            s256, s2k = states[r["run"]]["256"], states[r["run"]]["2048"]
            a256, a2k = r["final_acc"]["256"], r["final_acc"]["2048"]
            e256 = a256 / (s256 / 2 ** 20) if a256 >= SOLVED else None
            e2k = a2k / (s2k / 2 ** 20) if a2k >= SOLVED else None
            rows.append((e2k or -1, e256 or -1, a, r, s256, s2k, a256, a2k, e256, e2k))
        for *_, a, r, s256, s2k, a256, a2k, e256, e2k in sorted(rows, key=lambda x: (x[0], x[1]), reverse=True):
            L.append(f"| {ARCHS[a][1]} | {r['params']['d_model']} | {kib(s256)} | {fmt(a256)} | {fmt(e256, 1)} | "
                     f"{kib(s2k)} | {fmt(a2k)} | {fmt(e2k, 1)} |")
        L.append("")
    L += [f"![Качество против памяти состояния](figures/{names['quality_vs_state']})", ""]

    # --- speed
    L += ["## Производительность слоя", "",
          f"![Латентность от длины](figures/{names['latency']})", "",
          "| архитектура | forward 8K, мс | forward 64K, мс | fwd+bwd 8K, мс | fwd+bwd 64K, мс | пик VRAM fwd+bwd 64K, ГиБ | "
          "decode B=1 @64K, мс | decode B=64 @4K, мс |", "|---|---|---|---|---|---|---|---|"]
    for a in layer_order:
        layer = ARCHS[a][0]
        pv = b(layer, "train", 65536, "peak_vram_bytes")
        d64 = dec64.loc[layer, "latency_ms_median"] if layer in dec64.index else None
        L.append(f"| {ARCHS[a][1]} | {fmt(b(layer, 'forward', 8192), 2)} | {fmt(b(layer, 'forward', 65536), 1)} | "
                 f"{fmt(b(layer, 'train', 8192), 2)} | {fmt(b(layer, 'train', 65536), 1)} | "
                 f"{DASH if pv is None else f'{pv / 2 ** 30:.2f}'} | {fmt(b(layer, 'decode', 65536), 2)} | {fmt(d64, 2)} |")
    L += ["", f"![Качество против скорости](figures/{names['quality_vs_speed']})", ""]
    (out / "REPORT.md").write_text("\n".join(L) + "\n")
    return out / "REPORT.md"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="rtx4090_bf16")
    ap.add_argument("--synth", default="synth_v2")
    a = ap.parse_args()
    print(write(a.layers, a.synth))
