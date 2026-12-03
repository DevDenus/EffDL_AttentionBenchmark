# Gated DeltaNet · fused Q/K/β preparation — прогон на RTX 4090

RTX 4090 (WSL2, драйвер 610.88), torch 2.14.1+cu130, Triton 3.8.0, fla-core 0.6.0, BF16. Дата прогона: 2026-12-03.

Сравниваются штатный путь FLA (`impl=fla`: `l2norm_fwd(q)`, `l2norm_fwd(k)`, `fused_beta_sigmoid` — три запуска внутри
`chunk_gated_delta_rule`) и `impl=fused_prep` (один запуск `fused_qk_beta_kernel`, далее штатный
`chunk_gated_delta_rule`). Backward у обоих одинаковый (FLA `l2norm_bwd` ×2 и `fused_beta_sigmoid_bwd`).

> **Уточнение по итогам [раунда 2](v2/REPORT.md).** Ускорение forward и prefill на 7–9% из этого отчёта — это
> сэкономленные накладные расходы CPU на два запуска ядер. В CUDA Graph, где запуски ничего не стоят, `fused_prep`
> даёт 0–3% на малых формах и 0% на больших. Экономия памяти объясняется временем жизни непрерывных копий q/k в
> штатном пути. Реальный выигрыш на GPU (forward +3.8–5.7%) даёт новое ядро `fused_strided`, которое читает q/k
> без копий.

## Итог

1. **Корректность.** FP64-эталон, интерпретатор Triton и `verify_cuda` (тензоры подготовки, градиенты всех
   параметров и входа, состояние после prefill, следующий шаг decode) пройдены.
2. **Скорость.** Ускорение есть только там, где слой упирается в запуск ядер (B = 1, T ≤ 8K при 16×64, все длины
   при 4×32). Forward и prefill быстрее на 7–9% (80–150 мкс), forward + backward на 1–2.5%, причём выигрыш в train
   статистически значим не во всех точках. При T = 16K и B = 4 эффекта нет: подготовка упирается в память, а
   объём чтения и записи у обоих вариантов одинаковый.
3. **Источник выигрыша — хост.** GPU-время самой подготовки на 4K падает с 13.5 до 11.5 мкс, а задержка forward
   падает на ~90 мкс. Экономятся два Python/Triton-запуска, а не трафик памяти.
4. **Качество не меняется.** На обученных GDN (MQAR, selective copy) ответы двух реализаций не расходятся ни на
   одной позиции, точности совпадают. Отличия логитов в BF16 в 10–100 раз меньше, чем отличие штатной BF16-модели
   от её же FP32-прогона. В FP32 выходы совпадают побитно (кроме T = 2048, где расхождение ≤ 0.014).
5. **Пиковая память.** В inference-forward прирост пиковых аллокаций меньше на ~2 тензора размера Q
   (113 → 97 МиБ на 4K, 906 → 774 МиБ при B = 4). В prefill и train пиковая память одинаковая. Причину не
   разбирали, это наблюдение.

## Парные замеры (основной результат)

`paired_speed` на расширенной сетке [paired.yaml](paired.yaml): точки `bench.yaml`, короткие длины 1K/2K и вариант
D = 32 в форме синтетической модели (4 головы × 32). 200 пар на точку, 30 пар прогрева, порядок внутри пары
чередуется. Два независимых процесса. Ускорение — медиана отношений по парам. Δ — медиана попарных разностей с 95%
bootstrap-интервалом. ✓ — интервал не включает ноль в обоих прогонах. Полная таблица с режимом `prep` и
интервалами по каждому прогону: [paired_summary.md](paired_summary.md).

| H×D | B | T | forward | prefill | forward + backward |
|---|---:|---:|---:|---:|---:|
| 16×64 | 1 | 1K | 1.087× ✓ | 1.076× ✓ | 1.025× ✓ |
| 16×64 | 1 | 2K | 1.079× ✓ | 1.071× ✓ | 1.024× ✓ |
| 16×64 | 1 | 4K | 1.090× ✓ | 1.081× ✓ | 1.011× |
| 16×64 | 1 | 8K | 1.030× ✓ | 1.075× ✓ | 1.008× ✓ |
| 16×64 | 1 | 16K | 1.001× | 0.998× | 0.999× |
| 16×64 | 4 | 8K | 0.999× | 1.000× | 1.004× |
| 4×32 | 1 | 1K | 1.098× ✓ | 1.077× ✓ | 1.008× |
| 4×32 | 1 | 4K | 1.090× ✓ | 1.090× ✓ | 1.024× |
| 4×32 | 1 | 16K | 1.087× ✓ | 1.083× ✓ | 1.013× |

Режим `prep` (только ядра подготовки): 2.1–2.4× при малых тензорах, где время определяется запуском;
1.03× (не значимо) при 16×64, T = 16K; 0.993× при B = 4, T = 8K (−2 мкс из 303 мкс, значимо в обоих прогонах —
пропускная способность fused-ядра чуть ниже штатного L2Norm).

## Профиль (torch.profiler, forward, 50 итераций)

| Точка | impl | ядер за итерацию | GPU-время всех ядер | GPU-время подготовки |
|---|---|---:|---:|---:|
| B=1, T=4K, 16×64 | fla | 25 | 629 мкс | 13.5 мкс (3 ядра) |
| | fused_prep | 23 | 639 мкс | 11.5 мкс (1 ядро) |
| B=4, T=8K, 16×64 | fla | 23 | 6483 мкс | 352.8 мкс (3 ядра) |
| | fused_prep | 21 | 6492 мкс | 351.9 мкс (1 ядро) |

На 4K сумма GPU-времени ядер (~0.63 мс) заметно меньше задержки forward (~1.05 мс): GPU простаивает в ожидании
запусков, поэтому два сэкономленных запуска дают выигрыш почти целиком. При B = 4 подготовка занимает ~5% forward и
упирается в память, объединение её не ускоряет.

## Штатный `bench_layers.py` — для этого A/B непригоден

`bench_layers.py --config experiments/gdn_prep/bench.yaml` прогнан дважды ([layers](layers/LAYERS.md),
[layers_run2](layers_run2/LAYERS.md)). Реализации меряются в разных процессах последовательно, и при T ≤ 8K
отношение fused/fla между прогонами скачет от 0.45× до 1.6×. Во втором прогоне все точки fused, включая GPU-bound
16K и B = 4, оказались на ~10% медленнее, хотя GPU-время подготовки по профилю не меняется. Это дрейф состояния
машины (WSL2, частоты не фиксируются), а не эффект ядра. В первом прогоне штатные цифры `fla` на 16K совпадают с
историческими [results/layers/rtx4090_bf16](../../layers/rtx4090_bf16/LAYERS.md) до 1%. Выводы о скорости делаются
только по парным замерам.

## Качество

GDN заново обучен по протоколу v2 (`configs/synth/synth_v2.yaml`, lr 1e-4, seed 0) с сохранением весов
(`train_synth.py --save-weights`): [synth/](synth/SYNTH.md). MQAR воспроизвёл исторический запуск до последнего
знака (остановка на шаге 13 500, точность 0.997–0.998 на 256–2048). Selective copy — остановка на том же шаге 9 500,
точность 0.9995–1.0 (исторически 0.996–1.0).

`compare_quality.py` завершается ошибкой на собственной проверке `assert_close(rtol=2e-2, atol=2e-2)`: в BF16 у
0.01–0.08% логитов разница до 0.14, а это ~1 ulp BF16 при модуле логита 8–16. Поэтому метрики сняты
[quality_noise.py](../../../experiments/gdn_prep/quality_noise.py) без прерывания, вместе с уровнем шума BF16.
8 батчей × 64 примера на длину, тестовый генератор протокола (seed + 2).

| Задача | Длина | Точность fla / fused | Расхождений ответов | max \|Δ логит\| fused − fla (BF16) | max \|Δ логит\| BF16 − FP32 (fla) |
|---|---:|---:|---:|---:|---:|
| MQAR | 256 | 0.9977 / 0.9977 | 0 из 8192 | 0.125 | 0.229 |
| MQAR | 512 | 0.9968 / 0.9968 | 0 | 0.125 | 0.305 |
| MQAR | 1024 | 0.9972 / 0.9972 | 0 | 0.125 | 0.258 |
| MQAR | 2048 | 0.9973 / 0.9973 | 0 | 0.125 | 0.357 |
| Selective copy | 256 | 0.9998 / 0.9998 | 0 из 8192 | 0.141 | 1.172 |
| Selective copy | 512 | 0.9999 / 0.9999 | 0 | 0.109 | 1.321 |
| Selective copy | 1024 | 1.0000 / 1.0000 | 0 | 0.133 | 1.398 |
| Selective copy | 2048 | 0.9995 / 0.9995 | 0 | 0.062 | 1.960 |

Доля логитов вне допуска `compare_quality`: fused против fla 1e-4…8e-4; штатный BF16 против FP32 3–40%. Допуск
скрипта жёстче, чем разброс самого BF16, — его стоит привязать к ulp BF16 или проверять только расхождения ответов.
Полные данные: [quality_mqar.json](quality_mqar.json), [quality_selective_copy.json](quality_selective_copy.json).

## Воспроизведение

Из корня репозитория. Скрипты с тех пор обновлены для раунда 2. Отличие одно: в режиме `prep` у `paired_speed` q/k
теперь нарезаются из общего буфера, как в слое, и штатный путь включает их копирование. В раунде 1 подготовке
подавались готовые непрерывные тензоры. Остальные режимы меряются так же.

```bash
python -m experiments.gdn_prep.reference
TRITON_INTERPRET=1 python -m experiments.gdn_prep.reference
python -m experiments.gdn_prep.verify_cuda
for run in 1 2; do
  python -m experiments.gdn_prep.paired_speed --config results/gdn_prep/rtx4090/paired.yaml --impls fla fused_prep \
    --out results/gdn_prep/rtx4090/paired_run$run.jsonl --samples 200 --warmup 30
done
python -m experiments.gdn_prep.analyze_paired results/gdn_prep/rtx4090/paired_run{1,2}.jsonl --impl fused_prep \
  --markdown results/gdn_prep/rtx4090/paired_summary.md
python -m experiments.gdn_prep.profile_point --batch 1 --seq-len 4096 --heads 16 --head-dim 64
python bench_layers.py --config experiments/gdn_prep/bench.yaml --out-dir results/gdn_prep/rtx4090/layers
python train_synth.py --out-dir results/gdn_prep/rtx4090/synth --archs gated_deltanet --only mqar,selective_copy \
  --regimes params --set 'train.lr_grid=[1.0e-4]' --save-weights
python -m experiments.gdn_prep.quality_noise --task mqar --impl fused_prep \
  --checkpoint results/gdn_prep/rtx4090/synth/weights/mqar__params__gated_deltanet__lr1e-4.pt \
  --out results/gdn_prep/rtx4090/quality_mqar.json
python -m experiments.gdn_prep.quality_noise --task selective_copy --impl fused_prep \
  --checkpoint results/gdn_prep/rtx4090/synth/weights/selective_copy__params__gated_deltanet.pt \
  --out results/gdn_prep/rtx4090/quality_selective_copy.json
```
