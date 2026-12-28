# Reproducción del minigolfo en una sola GPU (Colab L4)

Reproducción independiente del baseline del minigolfo, ejecutada el 29 de diciembre de 2026 en Google Colab (1 × NVIDIA L4, 23 GB) con el código, los datos y el examen publicados en este repositorio.

**Resultado: 1,1681 de BPB ponderado en el checkpoint final, frente a 1,1688 de la tabla oficial (−0,0007). Los cinco checkpoints caen dentro de ±0,003.**

## Configuración

| | |
|---|---|
| Código | `baseline/train.py` de este repositorio, commit `a11dab8` |
| Dataset | `rubenfb23/parametro-golfo-train`, revisión `afaac338583a34e7437504a26f2bfb12f7424285` |
| Modelo | GPT denso, 12 capas, 768, 12 cabezas, MLP 3.072, contexto 1.000, embeddings compartidos |
| Parámetros | 97.638.912 |
| Tokens | 499.968.000 (3.906 pasos × 128 × 1.000) |
| Cómputo | 2,92898 × 10¹⁷ FLOPs (6·N·D) |
| Optimizador | AdamW β=(0,9; 0,95), wd 0,1, lr 6e-4, warmup 2 %, coseno, recorte 1,0 |
| Semilla | 101 |
| Precisión | bf16 (la L4 soporta bf16; no se cambió la precisión del original) |
| Hardware | 1 × NVIDIA L4, 23.034 MiB, torch 2.14.1+cu130 |
| Duración | 12.626 s = **3,51 h**, 39.598 tokens/s, VRAM máx. 10,65 GB |

Único cambio en el código de entrenamiento: `torch.amp.GradScaler` añadido y activado solo si la GPU no soporta bf16 (en la L4 queda desactivado), más `cuts = {}` en las pruebas cortas con `--pasos`. El resto del bucle, los datos y el orden son los del repositorio.

```bash
torchrun --nproc_per_node=1 baseline/train.py            # minigolfo, 1 GPU
lm_eval --model hf --model_args pretrained=resultados/baseline/ck_100,prefix_token_id=1 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size auto --output_path resultados/eval_ck_100
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/eval_ck_100
```

## Resultados (examen BPB v1.2, `prefix_token_id=1`)

| Tokens | ES | CA | GL | EU | Ponderado | Oficial | Diferencia |
|---:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 50 M | 1,6514 | 1,8559 | 1,9579 | 2,1455 | 1,8524 | 1,8543 | −0,0019 |
| 125 M | 1,2571 | 1,4176 | 1,4817 | 1,6354 | 1,4098 | 1,4128 | −0,0030 |
| 250 M | 1,1339 | 1,2701 | 1,3304 | 1,4572 | 1,2651 | 1,2650 | +0,0001 |
| 375 M | 1,0713 | 1,1999 | 1,2574 | 1,3793 | 1,1958 | 1,1976 | −0,0018 |
| **500 M** | **1,0476** | **1,1728** | **1,2292** | **1,3434** | **1,1681** | **1,1688** | **−0,0007** |

Ponderado = 0,40·ES + 0,20·CA + 0,20·GL + 0,20·EU.

## Comprobaciones

- El examen es el congelado: los cuatro ficheros dan el sha256 del `manifest.json` publicado (`bpb_es` 6e8e2a54…, `bpb_ca` 93d47618…, `bpb_gl` 3df312d4…, `bpb_eu` d6a20264…).
- Parámetros, tokens y FLOPs coinciden al dígito con `baseline/resumen_minigolfo.json`.
- Pérdida final 3,19-3,20; ninguna pérdida no finita en los 3.906 pasos.
- `resumen.json` de esta ejecución:

```json
{"etapa": "minigolfo", "parcial": false, "semilla": 101, "parametros": 97638912,
 "tokens": 499968000, "flops_6nd": 292897989328896000, "gpus": 1, "gpu": "NVIDIA L4",
 "segundos": 12626, "horas_gpu": 3.51, "tokens_por_s": 39598, "vram_max_gb": 10.65,
 "dataset": "rubenfb23/parametro-golfo-train",
 "revision": "afaac338583a34e7437504a26f2bfb12f7424285", "torch": "2.14.1+cu130"}
```

## Qué implica

- La marca no depende del hardware ni del número de GPU: sale igual con otra GPU, otro backend de atención y otro código de ejecución.
- Las diferencias de hasta 0,003 son ruido de una sola semilla y de la aritmética de otra GPU, no una deriva del método.
- El presupuesto del minigolfo cabe en una GPU de 24 GB en 3,5 h, así que competir en esta categoría no necesita un clúster.

## Artefactos

- `minigolfo_colab.ipynb`: el notebook completo (entorno, parche, medida de tokens/s, entrenamiento y evaluación).
- Notebook ejecutado: https://colab.research.google.com/drive/17V7rvRiEPZ-hbuz8G1uZGFQwsRr9yPIj
- Pesos de los cinco checkpoints (formato HF, listos para lm-eval), `resumen.json` y `log.jsonl`: en una carpeta privada de Google Drive de la misma cuenta, no en este repositorio (GitHub no admite ficheros de ~390 MB).

Ejecución hecha por encargo de Nico Iglesias, con su cuenta de Colab.
