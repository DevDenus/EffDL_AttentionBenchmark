"""Aggregate results/layers/<name>/raw/*.jsonl (bench_layers.py) into points.csv, LAYERS.md (in Russian) and plots.

    python layer_report.py results/layers/<name>
"""
import json
import sys
from pathlib import Path

import pandas as pd

DASH = "—"
MODES = ["forward", "train", "prefill", "decode"]
MODE_RU = {"forward": "forward (инференс, без состояния)", "train": "forward + backward (обучение)",
           "prefill": "prefill (forward + построение состояния)", "decode": "decode (один токен после prefill)"}
FAMILIES = {
    "Полное внимание": ["full_attn-mha", "full_attn-gqa4", "full_attn-mqa"],
    "Окно / сжатие / разреженность": ["swa", "mla", "nsa"],
    "Линейное внимание / GLA": ["linear_attn", "gla"],
    "Delta rule / SSM": ["gated_deltanet", "kda", "mamba2"],
}
REF = "full_attn-mha"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4 (adjacent-validated, lines)
CONTEXT, INK, INK2, GRID = "#d3d2cc", "#1f1f1e", "#5f5e58", "#ecebe6"
G = 2 ** 30


def load(out_dir):
    meta, rows = [], []
    for p in sorted((Path(out_dir) / "raw").glob("*.jsonl")):
        done = False
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["kind"] == "meta":
                meta.append(r)
            elif r["kind"] == "point":
                r.update({f"p_{k}": v for k, v in r.pop("params").items()})
                rows.append(r)
            done |= r["kind"] == "done"
        if meta:
            meta[-1]["completed"] = done
    return pd.DataFrame(meta), pd.DataFrame(rows)


def fmt_val(axis, v):
    if axis in ("seq_len",) and v >= 1024:
        return f"{int(v) // 1024}K"
    return str(int(v)) if float(v).is_integer() else str(v)


def num(v, nd=None):
    if v is None or pd.isna(v):
        return DASH
    if nd is not None:
        return f"{v:.{nd}f}"
    a = abs(v)
    return f"{v:.3f}" if a < 1 else f"{v:.2f}" if a < 100 else f"{v:,.0f}"


def cell(r, value):
    if r is None:
        return DASH
    if r.status != "ok":
        return {"oom": "OOM", "skipped": "skip", "unsupported": "n/a", "error": "ERR"}.get(r.status, r.status)
    return value(r)


def table(df, rows, axis_vals, axis, value, row_key="label"):
    head = "| | " + " | ".join(fmt_val(axis, v) for v in axis_vals) + " |"
    out = [head, "|" + "---|" * (len(axis_vals) + 1)]
    for lab in rows:
        d = df[df[row_key] == lab]
        cells = []
        for v in axis_vals:
            r = d[d.value == v]
            cells.append(cell(r.iloc[0] if len(r) else None, value))
        out.append(f"| {lab} | " + " | ".join(cells) + " |")
    return out


def layer_order(layers):
    known = [x for f in FAMILIES.values() for x in f]
    return [x for x in known if x in layers] + sorted(x for x in layers if x not in known)


def best_impl(df):
    """Per (layer, sweep, value, mode): the fastest ok implementation."""
    ok = df[df.status == "ok"]
    idx = ok.groupby(["layer", "sweep", "value", "mode"]).latency_ms_median.idxmin()
    return ok.loc[idx]


def crossover(best, mode, ref=REF):
    """First seq_len from which a layer's best impl stays faster than the reference's best impl."""
    d = best[(best.sweep == "seq_len") & (best["mode"] == mode)]
    r = d[d.layer == ref].set_index("value").latency_ms_median
    out = {}
    for lay, g in d.groupby("layer"):
        if lay == ref:
            continue
        g = g.set_index("value").latency_ms_median
        common = sorted(set(g.index) & set(r.index))
        if not common:
            out[lay] = DASH
            continue
        faster = [g[v] < r[v] for v in common]
        i = next((i for i in range(len(faster)) if all(faster[i:])), None)
        out[lay] = fmt_val("seq_len", common[i]) if i is not None else "не обгоняет"
        if i is not None and r.index.max() > max(common):
            out[lay] += f" (у {ref} дальше OOM/skip)"
    return out


def plot_panels(df, mode, y, ylabel, title, path, by="impl", context=None):
    """Small multiples over layers; lines = implementations (by='impl') or best impl per layer by family."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df[(df.sweep == "seq_len") & (df["mode"] == mode) & (df.status == "ok")].dropna(subset=[y])
    if d.empty:
        return False
    panels = ({k: [x for x in v if x in set(d.layer)] for k, v in FAMILIES.items()} if by == "family"
              else {lay: [lay] for lay in layer_order(set(d.layer))})
    panels = {k: v for k, v in panels.items() if v}
    n = len(panels)
    cols = 4 if n > 4 else n
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.2 * rows), sharex=True, sharey=True, squeeze=False)
    xs = sorted(d.value.unique())
    for ax, (name, members) in zip(axes.flat, panels.items()):
        if by == "family":
            for lay in sorted(set(d.layer) - set(members)):
                g = context[context.layer == lay].sort_values("value")
                ax.plot(g.value, g[y], color=CONTEXT, lw=1.1, zorder=1)
            series = [(lay, context[context.layer == lay].sort_values("value")) for lay in members]
        else:
            g = d[d.layer == members[0]]
            series = [(impl, g[g.impl == impl].sort_values("value")) for impl in sorted(g.impl.unique())]
        for i, (lab, g) in enumerate(series):
            if g.empty:
                continue
            ax.plot(g.value, g[y], color=SERIES[i % len(SERIES)], lw=2, marker="o", ms=4, mec="white", mew=0.8,
                    zorder=3, label=lab)
        ax.set_title(name, fontsize=9.5, color=INK, loc="left")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.grid(True, color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=7.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([fmt_val("seq_len", v) for v in xs], rotation=0)
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("длина последовательности", color=INK2, fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, color=INK2, fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    note = ("серые линии — лучшие реализации остальных слоёв; " if by == "family" else "") + \
        "логарифмические шкалы; обрыв линии — OOM / skip / n/a"
    fig.text(0.01, 0.003, note, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(path, dpi=125, facecolor="white")
    plt.close(fig)
    return True


def write_report(out_dir):
    out_dir = Path(out_dir)
    meta, df = load(out_dir)
    if df.empty:
        sys.exit(f"error: no points in {out_dir}/raw")
    df["label"] = df.layer + " / " + df.impl
    df["peak_delta_gb"] = df.get("peak_delta_bytes") / G
    df["state_kib"] = df.get("state_bytes_per_sample") / 1024
    df.to_csv(out_dir / "points.csv", index=False)
    import yaml
    cfgp = out_dir / "bench_config.yaml"
    cfg = yaml.safe_load(cfgp.read_text()) if cfgp.is_file() else {}
    layers = layer_order(set(df.layer))
    labels = [f"{lay} / {i}" for lay in layers for i in sorted(df[df.layer == lay].impl.unique())]
    best = best_impl(df)
    t = cfg.get("timing", {})
    L = ["# Бенчмарк слоёв последовательности", "",
         "Сгенерировано `layer_report.py` из `raw/*.jsonl` (`bench_layers.py`); вручную не редактировать.", "",
         "## Условия", "",
         f"- GPU: {meta.gpu.iloc[0]}, torch {meta.torch.iloc[0]}, dtype {cfg.get('dtype', DASH)} (без autocast)",
         "- Один случайно инициализированный слой [B, T, d] → [B, T, d]; вход — гауссов шум; d = heads × head_dim",
         f"- База: {cfg.get('base', DASH)}; каждая развёртка меняет одну ось базы",
         "- Латентность в таблицах и графиках — медиана по замерам (среднее, std, p90 — в `points.csv`)",
         f"- Прогрев / замеров: {t.get('warmup', DASH)} / до {t.get('iters', DASH)} (не меньше {t.get('min_iters', DASH)}, "
         f"~{t.get('max_seconds_per_point', DASH)} с на точку); время — `perf_counter` с синхронизацией CUDA",
         "- forward / prefill / decode — в `torch.inference_mode()`; train — forward с autograd + backward по входу и весам "
         "(время forward и backward меряется отдельно, в таблицах — сумма)",
         "- decode: prefill длины seq_len (не замеряется), затем пошаговая генерация; латентность — на один шаг (токен)",
         "- Пиковая VRAM — прирост `max_memory_allocated` сверх занятого до замера (веса, вход, для decode — кэш после "
         "prefill); абсолютный пик есть в `points.csv`",
         "- Аллокатор PyTorch ограничен свободной физической VRAM (минус запас): под WSL2 драйвер иначе молча "
         "выгружает память в системную RAM (sysmem fallback) и замеры теряют смысл; всё, что не влезает, — OOM",
         "- Пропускная способность: forward / prefill / train — B·T / латентность; decode — B / латентность шага",
         f"- После OOM или итерации медленнее {t.get('too_slow_seconds', DASH)} с бо́льшие seq_len / batch_size "
         "этого режима пропускаются (skip); n/a — реализация не поддерживает конфигурацию", ""]
    L += ["## Реализации", "", "| слой | реализации | параметров (база) | статус |", "|---|---|---|---|"]
    for lay in layers:
        d = df[(df.layer == lay) & (df.status == "ok")]
        np_ = d[(d.sweep == "seq_len")].num_params.dropna()
        m = meta[meta.layer == lay]
        L.append(f"| {lay} | {', '.join(sorted(df[df.layer == lay].impl.unique()))} | "
                 f"{f'{np_.iloc[0] / 1e6:.2f}M' if len(np_) else DASH} | "
                 f"{'полный' if m.completed.all() else 'НЕ ЗАВЕРШЁН: ' + ', '.join(m[~m.completed].impl)} |")
    L.append("")

    # ---- headline: best implementation per layer over seq_len
    sl = sorted(df[df.sweep == "seq_len"].value.unique())
    L += ["## Лучшая реализация каждого слоя по длине (латентность, мс)", ""]
    for mode in MODES:
        b = best[(best.sweep == "seq_len") & (best["mode"] == mode)].copy()
        if b.empty:
            continue
        b["cellv"] = [f"{num(v)} ({i})" for v, i in zip(b.latency_ms_median, b.impl)]
        L += [f"**{MODE_RU[mode]}**", ""]
        L += table(b.assign(status="ok"), layers, sl, "seq_len", lambda r: r.cellv, row_key="layer") + [""]
        co = crossover(best, mode)
        if co:
            L += [f"С какой длины лучший вариант слоя быстрее лучшего {REF} ({mode}): "
                  + "; ".join(f"{k} — {v}" for k, v in co.items()), ""]
    # ---- state
    st = df[(df.sweep == "seq_len") & (df["mode"] == "prefill") & (df.status == "ok")]
    if not st.empty:
        st1 = st.sort_values("impl").groupby(["layer", "value"]).first().reset_index().assign(status="ok")
        L += ["## Размер состояния после prefill, КиБ на образец", "",
              "Что нужно хранить между шагами decode (KV-кэш или рекуррентное состояние + conv), в dtype реализации.", ""]
        L += table(st1, layers, sl, "seq_len", lambda r: num(r.state_kib), row_key="layer") + [""]
    # ---- full tables per sweep
    for sname in df.sweep.unique():
        d = df[df.sweep == sname]
        axis = d.axis.iloc[0]
        vals = sorted(d.value.unique())
        labs = [x for x in labels if x in set(d.label)]
        L += [f"## Развёртка `{sname}` (ось {axis})", ""]
        fixed = (cfg.get("sweeps", {}).get(sname) or {}).get("fixed")
        if fixed:
            L += [f"Фиксировано: {fixed}", ""]
        for mode in MODES:
            dm = d[d["mode"] == mode]
            if dm.empty:
                continue
            L += [f"### {MODE_RU[mode]}", "", "Латентность, мс" + (" (forward + backward)" if mode == "train" else "")
                  + (" на токен" if mode == "decode" else "") + ":", ""]
            L += table(dm, labs, vals, axis, lambda r: num(r.latency_ms_median)) + [""]
            if mode == "train":
                L += ["forward / backward, мс:", ""]
                L += table(dm, labs, vals, axis, lambda r: f"{num(r.fwd_ms_mean)} / {num(r.bwd_ms_mean)}") + [""]
            L += ["Пропускная способность, тыс. токенов/с:", ""]
            L += table(dm, labs, vals, axis, lambda r: num(r.tokens_per_s / 1e3)) + [""]
            L += ["Пиковая VRAM (прирост), ГБ:", ""]
            L += table(dm, labs, vals, axis, lambda r: num(r.peak_delta_gb)) + [""]
            if mode == "prefill" and sname != "seq_len":
                L += ["Состояние, КиБ/образец:", ""]
                L += table(dm, labs, vals, axis, lambda r: num(r.state_kib)) + [""]
    # ---- plots
    plots = []
    for mode in MODES:
        for y, yl, key in [("latency_ms_median", "мс", "latency"), ("peak_delta_gb", "ГБ", "vram")]:
            name = f"plot_{key}_{mode}_impls.png"
            if plot_panels(df, mode, y, yl, f"{'Латентность' if key == 'latency' else 'Пиковая VRAM'}: "
                           f"{MODE_RU[mode]} — по реализациям", out_dir / name):
                plots.append(name)
        bm = best[best["mode"] == mode].copy()
        bm["peak_delta_gb"] = bm.peak_delta_bytes / G
        for y, yl, key in [("latency_ms_median", "мс", "latency"), ("tokens_per_s", "токенов/с", "throughput")]:
            name = f"plot_{key}_{mode}_best.png"
            if plot_panels(df, mode, y, yl, f"{'Латентность' if key == 'latency' else 'Пропускная способность'}: "
                           f"{MODE_RU[mode]} — лучшая реализация слоя", out_dir / name, by="family",
                           context=bm[bm.sweep == "seq_len"]):
                plots.append(name)
    if not st.empty:
        name = "plot_state.png"
        s = st.copy()
        s["impl"] = "state"
        ctx = st.sort_values("impl").groupby(["layer", "value"]).first().reset_index()
        if plot_panels(df.assign(state_kib=df.state_kib), "prefill", "state_kib", "КиБ / образец",
                       "Размер состояния после prefill", out_dir / name, by="family", context=ctx):
            plots.append(name)
    L += ["## Графики", ""] + [f"![{p}]({p})" for p in plots] + [""]
    out = out_dir / "LAYERS.md"
    out.write_text("\n".join(L) + "\n")
    return out


if __name__ == "__main__":
    print(write_report(sys.argv[1]))
