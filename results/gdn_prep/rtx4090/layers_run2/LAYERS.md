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
| gated_deltanet | 0.999 (fused_prep) | 1.33 (fused_prep) | 2.98 (fla) |

С какой длины лучший вариант слоя быстрее лучшего full_attn-mha (forward): gated_deltanet — —

**forward + backward (обучение)**

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet | 3.94 (fla) | 4.59 (fla) | 9.83 (fla) |

С какой длины лучший вариант слоя быстрее лучшего full_attn-mha (train): gated_deltanet — —

**prefill (forward + построение состояния)**

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet | 1.49 (fla) | 1.90 (fused_prep) | 2.39 (fla) |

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
| gated_deltanet / fla | 1.35 | 1.61 | 2.98 |
| gated_deltanet / fused_prep | 0.999 | 1.33 | 3.28 |

Пропускная способность, тыс. токенов/с:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 3,040 | 5,076 | 5,504 |
| gated_deltanet / fused_prep | 4,098 | 6,154 | 4,998 |

Пиковая VRAM (прирост), ГБ:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 0.119 | 0.221 | 0.442 |
| gated_deltanet / fused_prep | 0.102 | 0.189 | 0.378 |

### forward + backward (обучение)

Латентность, мс (forward + backward):

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 3.94 | 4.59 | 9.83 |
| gated_deltanet / fused_prep | 4.66 | 5.02 | 10.79 |

forward / backward, мс:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 1.61 / 2.35 | 1.38 / 3.26 | 3.02 / 6.87 |
| gated_deltanet / fused_prep | 1.85 / 2.57 | 1.47 / 3.55 | 3.28 / 7.48 |

Пропускная способность, тыс. токенов/с:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 1,039 | 1,783 | 1,666 |
| gated_deltanet / fused_prep | 880 | 1,633 | 1,519 |

Пиковая VRAM (прирост), ГБ:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 0.178 | 0.336 | 0.668 |
| gated_deltanet / fused_prep | 0.178 | 0.336 | 0.668 |

### prefill (forward + построение состояния)

Латентность, мс:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 1.49 | 3.10 | 2.39 |
| gated_deltanet / fused_prep | 2.24 | 1.90 | 2.69 |

Пропускная способность, тыс. токенов/с:

| | 4K | 8K | 16K |
|---|---|---|---|
| gated_deltanet / fla | 2,747 | 2,645 | 6,846 |
| gated_deltanet / fused_prep | 1,826 | 4,320 | 6,095 |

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
| gated_deltanet / fla | 1.61 | 5.62 |
| gated_deltanet / fused_prep | 1.33 | 6.22 |

Пропускная способность, тыс. токенов/с:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 5,076 | 5,827 |
| gated_deltanet / fused_prep | 6,154 | 5,265 |

Пиковая VRAM (прирост), ГБ:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 0.221 | 0.885 |
| gated_deltanet / fused_prep | 0.189 | 0.756 |

### forward + backward (обучение)

Латентность, мс (forward + backward):

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 4.59 | 17.84 |
| gated_deltanet / fused_prep | 5.02 | 19.40 |

forward / backward, мс:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 1.38 / 3.26 | 5.65 / 12.13 |
| gated_deltanet / fused_prep | 1.47 / 3.55 | 6.14 / 13.23 |

Пропускная способность, тыс. токенов/с:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 1,783 | 1,837 |
| gated_deltanet / fused_prep | 1,633 | 1,689 |

Пиковая VRAM (прирост), ГБ:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 0.336 | 1.33 |
| gated_deltanet / fused_prep | 0.336 | 1.33 |

### prefill (forward + построение состояния)

Латентность, мс:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 3.10 | 5.02 |
| gated_deltanet / fused_prep | 1.90 | 5.18 |

Пропускная способность, тыс. токенов/с:

| | 1 | 4 |
|---|---|---|
| gated_deltanet / fla | 2,645 | 6,528 |
| gated_deltanet / fused_prep | 4,320 | 6,320 |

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

