"""Aggregate results/synth/<name>/runs/*.json (train_synth.py) into runs.csv, SYNTH.md (in Russian) and plots.

    python synth_report.py results/synth/<name>
"""
import json
import sys
from pathlib import Path

import pandas as pd

DASH = "—"
ORDER = ["full_attn", "full_attn_gqa", "full_attn_mqa", "swa", "mla", "nsa", "linear_attn", "gla", "gla_conv", "mamba2",
         "gated_deltanet", "kda", "flashrnn", "flashrnn_1h", "pararnn", "pararnn_1h"]
# v2 plots: two panels of <= 5 series (softmax family / recurrent family); colour slot = position in its panel
FAMILIES = [("Softmax-внимание", ["full_attn", "swa", "mla", "nsa"]),
            ("Линейные / SSM", ["linear_attn", "gla", "mamba2", "gated_deltanet", "kda"]),
            ("Нелинейные RNN", ["flashrnn", "flashrnn_1h", "pararnn", "pararnn_1h"])]
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
# categorical slots 1-6 in fixed order (adjacent-pair validated for lines); colour follows the arch
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#ecebe6"


def load(out_dir):
    rows = [json.loads(p.read_text()) for p in sorted((Path(out_dir) / "runs").glob("*.json"))]
    return rows


def rank(r):
    return ORDER.index(r["arch"]) if r["arch"] in ORDER else 99


def lr_of(r):
    return r.get("lr") or r["train_cfg"]["lr"]


def best_sweep(sweep):
    """Per arch: the sweep run with the lowest final validation loss (non-diverged)."""
    from train_synth import sweep_key
    best = {}
    for r in sweep:
        if r["status"] != "ok" or r.get("val_loss") is None:
            continue
        if r["arch"] not in best or sweep_key(r) < sweep_key(best[r["arch"]]):
            best[r["arch"]] = r
    return best


def plots_v2(rows, tasks, out_dir):
    """Per task (params regime): accuracy curve and length generalisation, softmax / recurrent family panels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = []
    for task in tasks:
        pr = [r for r in rows if r["task"] == task and r["regime"] == "params"]
        if not pr:
            continue
        fig, axes = plt.subplots(len(FAMILIES), 2, figsize=(11, 3.5 * len(FAMILIES)))
        for row, (fam, archs) in enumerate(FAMILIES):
            for slot, arch in enumerate(archs):
                r = next((r for r in pr if r["arch"] == arch), None)
                if r is None:
                    continue
                c = SLOTS[slot]
                lab = f"{arch} (lr {lr_of(r):g})"
                axes[row, 0].plot([p["step"] for p in r["curve"]], [p["eval_acc"] for p in r["curve"]], color=c, lw=2,
                                  label=lab)
                lens = sorted(int(k) for k in r["final_acc"])
                axes[row, 1].plot(lens, [r["final_acc"][str(L)] if r["final_acc"][str(L)] is not None else float("nan")
                                         for L in lens], color=c, lw=2, marker="o", ms=4.5, mec="white", label=lab)
                axes[row, 1].set_xscale("log", base=2)
                axes[row, 1].set_xticks(lens)
                axes[row, 1].set_xticklabels([str(L) for L in lens])
            axes[row, 0].set_title(f"{fam}: точность на валидации (длина обучения)", loc="left", fontsize=10, color=INK)
            axes[row, 1].set_title(f"{fam}: обобщение по длине (тест)", loc="left", fontsize=10, color=INK)
            axes[row, 0].set_xlabel("шаг", color=INK2)
            axes[row, 1].set_xlabel("длина последовательности", color=INK2)
            if axes[row, 1].get_legend_handles_labels()[0]:
                axes[row, 1].legend(frameon=False, fontsize=7.5, loc="lower left")
        for ax in axes.flat:
            style(ax)
            ax.set_ylim(-0.02, 1.02)
            ax.set_ylabel("accuracy", color=INK2)
        fig.suptitle(f"{task}: сопоставимое число параметров, лучший lr каждой архитектуры", x=0.01, ha="left",
                     fontsize=11, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        n = f"plot_{task}_params.png"
        fig.savefig(out_dir / n, dpi=125, facecolor="white")
        plt.close(fig)
        names.append(n)
    return names


def acc(v):
    return DASH if v is None else f"{v:.3f}"


def archs_in(rows):
    a = {r["arch"] for r in rows}
    return [x for x in ORDER if x in a] + sorted(a - set(ORDER))


def style(ax):
    ax.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def write_report(out_dir):
    out_dir = Path(out_dir)
    rows = load(out_dir)
    if not rows:
        sys.exit(f"error: no runs in {out_dir}/runs")
    import yaml
    return write_report_v2(out_dir, rows, yaml.safe_load((out_dir / "synth_config.yaml").read_text()))


def write_report_v2(out_dir, rows, cfg):
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("curve", "task_cfg", "train_cfg")} for r in rows]).to_csv(
        out_dir / "runs.csv", index=False)
    sweep = [r for r in rows if r.get("stage") == "sweep"]
    final = [r for r in rows if r.get("stage") == "final"]
    best = best_sweep(sweep)
    main = final + list(best.values())
    tasks = [t for t in cfg["tasks"] if any(r["task"] == t for r in main)]
    tr, r0 = cfg["train"], rows[0]
    L = ["# Синтетические задачи: качество архитектур (протокол v2)", "",
         "Сгенерировано `synth_report.py` из `runs/*.json` (`train_synth.py`); вручную не редактировать.", "",
         "## Условия", "",
         f"- GPU: {r0['gpu']}, torch {r0['torch']}",
         f"- Модель: Embedding → {cfg['model']['n_layers']}× [x + Mixer(LN x); x + MLP(LN x), MLP ×{cfg['model']['mlp_ratio']}] "
         f"→ LN → Linear(vocab), init {cfg['model']['init']}; позиции только внутри миксера (RoPE у softmax-внимания)",
         f"- Обучение: до {tr['steps']} шагов, batch {tr['batch_size']}, AdamW (0.9, 0.98), wd {tr['weight_decay']}, "
         f"clip {tr['grad_clip']}, bf16 autocast; расписание WSD: warmup {tr['warmup_steps']} → постоянный lr → "
         f"линейное затухание до 0 за {tr['decay_frac']:.0%} шагов",
         f"- **lr подбирается под архитектуру**: этап sweep — {cfg['sweep']['task']}, сопоставимые параметры, "
         f"lr ∈ {tr['lr_grid']}; выбирается lr с наименьшим val loss в конце обучения (при разнице < 0.01 нат — с большей val accuracy с точностью 0.01, затем ближайший к 1e-3); все остальные запуски "
         "архитектуры (этап final) идут с ним. GQA / MQA берут lr от MHA, GLA со свёрткой — от GLA. "
         "Гиперпараметры, таким образом, специфичны для архитектуры",
         f"- Ранняя остановка: val accuracy ≥ {tr['early_stop']['acc']} на {tr['early_stop']['patience']} оценках "
         f"подряд → сразу затухание и конец; расхождение (loss не конечен или val loss > ln V + "
         f"{tr['diverge_margin']}) → остановка, запуск не участвует в выборе lr",
         f"- Данные генерируются на лету (seed {cfg['seed']}, один seed на точку); валидация — фиксированный набор "
         f"(seed + 1, длина обучения), по ней выбор lr и кривые; **точности в таблицах — на отдельном тестовом наборе** "
         "(seed + 2) на всех длинах",
         "- Память состояния: байты на образец для decode после prefill длины обучения (сумма по слоям)", ""]
    # sweep table
    if sweep:
        lrs = tr["lr_grid"]
        L += ["## Подбор lr (этап sweep)", "",
              f"{cfg['sweep']['task']}, сопоставимое число параметров. В ячейке: val loss / тестовая accuracy на длине "
              "обучения / шагов (причина остановки). **Жирным** — выбранный lr.", "",
              "| arch | " + " | ".join(f"lr {x:g}" for x in lrs) + " |", "|" + "---|" * (len(lrs) + 1)]
        tl = str(cfg["tasks"][cfg["sweep"]["task"]]["seq_len"])
        for arch in [a for a in ORDER if any(r["arch"] == a for r in sweep)]:
            cells = []
            for x in lrs:
                r = next((r for r in sweep if r["arch"] == arch and abs(r["lr"] - x) < 1e-12), None)
                if r is None:
                    cells.append(DASH)
                    continue
                stop = "расх." if r["status"] == "diverged" else ("успех" if r["stop_reason"].startswith("success") else "макс.")
                vl = DASH if r.get("val_loss") is None else f"{r['val_loss']:.3f}"
                c = f"{vl} / {acc(r['final_acc'].get(tl))} / {r['steps_done']} ({stop})"
                cells.append(f"**{c}**" if best.get(arch) is r else c)
            L.append(f"| {arch} | " + " | ".join(cells) + " |")
        L.append("")
    for task in tasks:
        tc = cfg["tasks"][task]
        L += [f"## {task}", "", f"Параметры задачи: {tc}", ""]
        pr = sorted([r for r in main if r["task"] == task and r["regime"] == "params"], key=rank)
        if pr:
            lens = sorted(int(k) for k in pr[0]["final_acc"])
            ths = [str(t) for t in tr["thresholds"]]
            tgt = next((r.get("target_params") for r in pr if r.get("target_params")), None)
            L += ["### Сопоставимое число параметров", "",
                  f"Целевое число параметров без эмбеддингов: {tgt:,}" if tgt else "", "",
                  "| arch | lr | d_model | heads×head_dim | параметров (без эмб.) | состояние, КиБ/обр. | "
                  + " | ".join(f"acc@{x}" for x in lens) + " | " + " | ".join(f"шагов до {t}" for t in ths)
                  + " | шагов всего | время, с | статус |",
                  "|" + "---|" * (9 + len(lens) + len(ths))]
            for r in pr:
                p = r["params"]
                L.append(f"| {r['arch']} | {lr_of(r):g} | {p['d_model']} | {p['heads']}×{p['head_dim']} | "
                         f"{r['non_embedding_params']:,} | {r['state_bytes_per_sample'] / 1024:.1f} | "
                         + " | ".join(acc(r["final_acc"].get(str(x))) for x in lens) + " | "
                         + " | ".join(str(r["converged_step"].get(t) or DASH) for t in ths)
                         + f" | {r.get('steps_done', r['train_cfg']['steps'])} | {r['train_time_s']:.0f} | "
                         f"{r['status']} |")
            L.append("")
        sr = [r for r in main if r["task"] == task and r["regime"] == "state"]
        if sr:
            budgets = sorted({r["budget"] for r in sr if r["budget"]})
            tl = str(tc["seq_len"])
            longest = str(max(tc["eval_lens"]))
            L += ["### Сопоставимый бюджет памяти состояния", "",
                  "Столбцы — бюджет состояния (элементов на слой на образец); в ячейке: accuracy на длине обучения "
                  f"{tl} / на длине {longest} (байт состояния на образец); lr — выбранный для архитектуры.", "",
                  "| arch | lr | " + " | ".join(str(b) for b in budgets) + " |",
                  "|" + "---|" * (len(budgets) + 2)]
            for arch in [a for a in ORDER if any(r["arch"] == a and r["budget"] for r in sr)]:
                rs = [r for r in sr if r["arch"] == arch and r["budget"]]
                cells = []
                for b in budgets:
                    r = next((r for r in rs if r["budget"] == b), None)
                    cells.append(DASH if r is None else f"{acc(r['final_acc'].get(tl))} / {acc(r['final_acc'].get(longest))} "
                                                        f"({r['state_bytes_per_sample'] / 1024:.0f} КиБ)")
                L.append(f"| {arch} | {lr_of(rs[0]):g} | " + " | ".join(cells) + " |")
            L.append("")
    names = plots_v2(main, tasks, out_dir)
    L += ["## Графики", ""] + [f"![{n}]({n})" for n in names] + [""]
    out = out_dir / "SYNTH.md"
    out.write_text("\n".join(x for x in L if x is not None) + "\n")
    return out


if __name__ == "__main__":
    print(write_report(sys.argv[1]))
