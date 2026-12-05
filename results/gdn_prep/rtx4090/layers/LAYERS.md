# Бенчмарк слоёв последовательности

Сгенерировано `layer_report.py` из `raw/*.jsonl` (`bench_layers.py`); вручную не редактировать.

## Условия

- GPU: NVIDIA GeForce RTX 4090, torch 2.14.1+cu130, dtype bfloat16 (без autocast)
- Один случайно инициализированный слой [B, T, d] → [B, T, d]; вход — гауссов шум; d = heads × head_dim
- База: {'batch_size': 1, 'seq_len': 8192, 'heads': 16, 'head_dim': 64}; каждая развёртка меняет одну ось базы
- Латентность в таблицах и графиках — медиана по замерам (среднее, std, p90 — в `points.csv`)
- Прогрев / замеров: 15 / до 100 (не меньше 100, ~12 с на точку); время — `perf_counter` с синхронизацией CUDA
- forward / prefill / decode — в `torch.inference_mode()`; train — forward с autograd + backward по входу и весам (время forward и backward меряется отдельно, в таблицах — сумма)
- decode: prefill длины seq_len (не замеряется), затем пошаговая генерация; латентность — на один шаг (токен)
- Пиковая VRAM — прирост `max_memory_allocated` сверх занятого до замера (веса, вход, для decode — кэш после prefill); абсолютный пик есть в `points.csv`
- Аллокатор PyTorch ограничен свободной физической VRAM (минус запас): под WSL2 драйвер иначе молча выгружает память в системную RAM (sysmem fallback) и замеры теряют смысл; всё, что не влезает, — OOM
- Пропускная способность: forward / prefill / train — B·T / латентность; decode — B / латентность шага
- После OOM или итерации медленнее 20 с бо́льшие seq_len / batch_size этого режима пропускаются (skip); n/a — реализация не поддерживает конфигурацию

## Реализации

| слой | реализации | параметров (база) | статус |
|---|---|---|---|
| gated_deltanet | fla, fused_prep | 5.29M | полный |

## Лучшая реализация каждого слоя по длине (латентность, мс)

**forward (инференс, без состояния)**

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet | 1.08 (fla) | 1.33 (fused_prep) | 2.97 (fused_prep) |

С какой длины лучший вариант слоя быстрее лучшего full_attn-mha (forward): gated_deltanet — —

**forward + backward (обучение)**

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet | 3.73 (fla) | 4.59 (fused_prep) | 9.82 (fused_prep) |

С какой длины лучший вариант слоя быстрее лучшего full_attn-mha (train): gated_deltanet — —

**prefill (forward + построение состояния)**

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet | 1.36 (fused_prep) | 1.31 (fused_prep) | 2.39 (fla) |

С какой длины лучший вариант слоя быстрее лучшего full_attn-mha (prefill): gated_deltanet — —

## Размер состояния после prefill, КиБ на образец

Что нужно хранить между шагами decode (KV-кэш или рекуррентное состояние + conv), в dtype реализации.

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet | 280 | 280 | 280 |

## Развёртка `seq_len` (ось seq_len)

### forward (инференс, без состояния)

Латентность, мс:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 1.08 | 1.39 | 2.98 |
| gated_deltanet / fused_prep | 1.74 | 1.33 | 2.97 |

Пропускная способность, тыс. токенов/с:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 3,791 | 5,900 | 5,498 |
| gated_deltanet / fused_prep | 2,354 | 6,178 | 5,508 |

Пиковая VRAM (прирост), ГБ:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 0.119 | 0.221 | 0.442 |
| gated_deltanet / fused_prep | 0.102 | 0.189 | 0.378 |

### forward + backward (обучение)

Латентность, мс (forward + backward):

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 3.73 | 5.00 | 9.87 |
| gated_deltanet / fused_prep | 4.03 | 4.59 | 9.82 |

forward / backward, мс:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 1.50 / 2.28 | 1.48 / 3.47 | 3.03 / 6.93 |
| gated_deltanet / fused_prep | 1.43 / 2.84 | 1.34 / 3.41 | 3.00 / 6.91 |

Пропускная способность, тыс. токенов/с:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 1,097 | 1,640 | 1,661 |
| gated_deltanet / fused_prep | 1,016 | 1,785 | 1,669 |

Пиковая VRAM (прирост), ГБ:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 0.178 | 0.336 | 0.668 |
| gated_deltanet / fused_prep | 0.178 | 0.336 | 0.668 |

### prefill (forward + построение состояния)

Латентность, мс:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 3.05 | 2.35 | 2.39 |
| gated_deltanet / fused_prep | 1.36 | 1.31 | 2.40 |

Пропускная способность, тыс. токенов/с:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 1,341 | 3,480 | 6,867 |
| gated_deltanet / fused_prep | 3,001 | 6,255 | 6,841 |

Пиковая VRAM (прирост), ГБ:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 0.088 | 0.175 | 0.349 |
| gated_deltanet / fused_prep | 0.087 | 0.174 | 0.347 |

## Развёртка `batch_size` (ось batch_size)

Фиксировано: {'seq_len': 8192}

### forward (инференс, без состояния)

Латентность, мс:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 1.39 | 5.63 |
| gated_deltanet / fused_prep | 1.33 | 5.60 |

Пропускная способность, тыс. токенов/с:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 5,900 | 5,823 |
| gated_deltanet / fused_prep | 6,178 | 5,849 |

Пиковая VRAM (прирост), ГБ:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 0.221 | 0.885 |
| gated_deltanet / fused_prep | 0.189 | 0.756 |

### forward + backward (обучение)

Латентность, мс (forward + backward):

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 5.00 | 17.86 |
| gated_deltanet / fused_prep | 4.59 | 17.83 |

forward / backward, мс:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 1.48 / 3.47 | 5.68 / 12.18 |
| gated_deltanet / fused_prep | 1.34 / 3.41 | 5.65 / 12.15 |

Пропускная способность, тыс. токенов/с:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 1,640 | 1,835 |
| gated_deltanet / fused_prep | 1,785 | 1,838 |

Пиковая VRAM (прирост), ГБ:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 0.336 | 1.33 |
| gated_deltanet / fused_prep | 0.336 | 1.33 |

### prefill (forward + построение состояния)

Латентность, мс:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 2.35 | 4.71 |
| gated_deltanet / fused_prep | 1.31 | 4.69 |

Пропускная способность, тыс. токенов/с:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 3,480 | 6,964 |
| gated_deltanet / fused_prep | 6,255 | 6,990 |

Пиковая VRAM (прирост), ГБ:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 0.175 | 0.699 |
| gated_deltanet / fused_prep | 0.174 | 0.695 |

Состояние, КиБ/образец:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 280 | 280 |
| gated_deltanet / fused_prep | 280 | 280 |

## Графики

![plot_latency_forward_impls.png](plot_latency_forward_impls.png)
![plot_vram_forward_impls.png](plot_vram_forward_impls.png)
![plot_latency_forward_best.png](plot_latency_forward_best.png)
![plot_throughput_forward_best.png](plot_throughput_forward_best.png)
![plot_latency_train_impls.png](plot_latency_train_impls.png)
![plot_vram_train_impls.png](plot_vram_train_impls.png)
![plot_latency_train_best.png](plot_latency_train_best.png)
![plot_throughput_train_best.png](plot_throughput_train_best.png)
![plot_latency_prefill_impls.png](plot_latency_prefill_impls.png)
![plot_vram_prefill_impls.png](plot_vram_prefill_impls.png)
![plot_latency_prefill_best.png](plot_latency_prefill_best.png)
![plot_throughput_prefill_best.png](plot_throughput_prefill_best.png)
![plot_state.png](plot_state.png)

