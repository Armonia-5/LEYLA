# MACE 0.3.18 `float64` Performance Optimization Patch (`mace_float64_opt.patch`)

Pacchetto di ottimizzazione chirurgico e trasparente per il training MACE in **doppia precisione rigorosa (`float64`)** su GPU NVIDIA A100 (CINECA Leonardo, PyTorch `2.14.1+cu126`, `cuequivariance` `0.14.0`, MACE `0.3.18` commit base `4fdfccd1`).

- **Precisione:** 100% `float64` (nessun downcast a `float32`/`TF32`).
- **Compatibilità checkpoint & export:** 100% identità dello `state_dict` (chiavi, shape, dtype, semantica) con modelli MPA-0 / MH-0 multi-head (89 specie), `convert_cueq_e3nn`, TorchScript (`e3nn.util.jit.compile`), `LAMMPS_MACE` e Symmetrix.
- **Parità numerica verificata:** `<= 1.9e-17` su forze/gradienti in single-step guardrails e **`0.000e+00`** su `loss`, `RMSE_E` e `RMSE_F` su tutte le 15 epoche di fine-tuning reale multi-head di MPA-0 (`default` + `pt_head`).

---

## 1. Riepilogo tecnico file-per-file (`6 file`, `+372 / -82` righe)

| File MACE | Modifica | Effetto | Sicurezza `float64` / `state_dict` / Export |
|---|---|---|---|
| `mace/modules/loss.py` | Sostituito `torch.repeat_interleave(values, ref.ptr[1:] - ref.ptr[:-1])` con indicizzazione pura GPU `values[ref.batch]` (`_expand_graph_weights_to_atoms`) in tutte le loss forze/stress/viriali. | Elimina 4 `aten::item` + 4 `cudaStreamSynchronize` sincroni CPU↔GPU a ogni step. | Identità matematica bit-a-bit; nessun parametro aggiunto. |
| `mace/tools/torch_geometric/data.py` | In `Data.to()`, abilita automaticamente `non_blocking=True` per tensori CPU `is_pinned()` trasferiti verso CUDA. | Elimina 37 `cudaStreamSynchronize`/step sul trasferimento H2D (attivo automaticamente via CLI perché `--pin_memory=True` è default). | Zero impatto numerico; nessuna modifica allo schema dati. |
| `mace/modules/utils.py` | In `get_symmetric_displacement()`, sostituita l'indicizzazione `displacement[batch]` (che in backward causava pesante contesa `atomicAdd` su `[B, 3, 3]`) con `torch.matmul` DGEMM / scatter per-grafo privo di contesa. | Elimina ~170 ms / 15 step di `IndexBackward0` (`aten::_index_put_impl_`) su GPU con grandi celle/batch. | Identico algebricamente in `float64` (diff `<= 1e-16`); compatibile TorchScript. |
| `mace/modules/wrapper_ops.py` | In `CueqConvFusionWrapper` e `CuEquivarianceConfig`: (1) imposta default `CUEQUIVARIANCE_OPS_U1D_ALGOS="1,2,4"` (`os.environ.setdefault`, riduce il cold-start NVRTC/autotuning da ~95 s a ~2.5 s); (2) implementa **shape-bucketing con ghost-padding esatto** (`node_bucket=256`, `edge_bucket=8192`, ghost nodes disconnessi) **strettamente solo in training** (`self.training and is_cuda`). | Risolve il re-autotuning di `libcue_ops.so` su batch a shape variabile (da ~2087 ms/step a ~90 ms/step) e abbatte la VRAM del **59–75%** grazie a `conv_fusion=True`. | **Mai attivo** in `eval()`, MD (`MACECalculator`), `LAMMPS_MLIAP_MACE` o export; ghost nodes/edges hanno contributo rigorosamente nullo sui nodi reali e sui gradienti; nessun nuovo parametro/buffer nello `state_dict`. |
| `mace/modules/blocks.py` | Estratto helper `@torch.jit.unused def _run_cueq_conv_fusion_with_weights(...)` nei 4 blocchi di interazione (`RealAgnosticInteractionBlock`, `RealAgnosticResidualInteractionBlock`, `RealAgnosticDensityInteractionBlock`, `RealAgnosticDensityResidualInteractionBlock`) con guardia `lammps_class is None and isinstance(conv_tp, CueqConvFusionWrapper)`. | Esegue il bucketing sui tensori leggeri (`edge_feats` `[E, 8]`) **prima** del MLP `conv_tp_weights` invece di copiare `tp_weights` (`[E, ~1536]`), tagliando `aten::copy_` del 75%. | Completamente ignorato da `torch.jit.script` / `e3nn.util.jit.compile` e da `LAMMPS_MACE` (`lammps_class is not None`). |
| `mace/cli/run_train.py` | Aggiornato il messaggio di log alla conversione cuEquivariance per stampare esplicitamente `(conv_fusion={args.cueq_conv_fusion})`. | Tracciabilità chiara nei log di produzione. | Solo logging; flag `--cueq_conv_fusion` resta opt-in (`default=False`), 100% compatibile con i test upstream MACE. |

---

## 2. Risultati verificati (NVIDIA A100-SXM-64GB, `float64`)

### 2.1 Validazione A/B/C su dataset reale & fine-tuning multi-head MPA-0 (Fase 4)
Dataset reale: `all_data_active_learning.extxyz` (529 config, 118 atomi, Al/C/H/O/Si) + `selected_configs.xyz` (`pt_head` replay, 903 config, **1–432 atomi**, avg 49.8) su `mace-mpa-0-medium.model` (89 specie, `L_max=2`, `batch_size=10`, `seed=455`, `ema`, `amsgrad`, `float64`).

| Run | Branch / Commit | Configurazione | Epoche | Tempo a regime (s/ep) | Speedup vs A | Speedup vs B | Peak Alloc (MB) | Peak Reserved (MB) | Peak `nvidia-smi` (MiB) | Risparmio VRAM fisica |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Run A** | `develop @ 4fdfccd1` | `e3nn` puro (script `leyla` attuale) | 5 | 40.68 | 1.00× | — | 22,744 | 56,980 | **57,568** (~56.2 GiB) | baseline |
| **Run B** | `develop @ 4fdfccd1` | `--enable_cueq True --cueq_conv_fusion False` | 15 | 14.37 | 2.83× | 1.00× | 13,488 | 60,160 | **58,584** (~57.2 GiB) | +1.8% (rischio OOM!) |
| **Run C** | `opt/phase2b @ 1e235d33` | `--enable_cueq True --cueq_conv_fusion True` | 15 | **14.03** | **2.90×** (-65.5%) | **1.02×** (-2.3%) | **6,139** | **12,886** | **14,668** (~14.3 GiB) | **-74.5% vs A / -75.0% vs B** |

- **Proiezione 200 epoche (active learning reale):** Run A `2.26 h` → Run B `0.80 h` → **Run C `0.78 h`** con **~43 GiB di VRAM liberati** su A100 64 GB.
- **Parità numerica reale (tutte le 15 epoche):** `max |C - A|` (epoche 0–4) e `max |C - B|` (epoche 0–14) pari a **`0.000e+00`** su `loss`, **`0.000 meV/atom`** su `RMSE_E`, **`0.000 meV/A`** su `RMSE_F` su entrambe le teste (`default` e `pt_head`).

### 2.2 Benchmark sintetici (3 regimi, `128x0e+128x1o`, E+F+S loss, `float64`)

| Regime | Baseline `develop` `e3nn` (ms / VRAM) | Baseline `develop` `cueq` (ms / VRAM) | Baseline `develop` `cueq_fused` (ms / VRAM) | `opt/phase2b` `cueq` (ms / VRAM) | `opt/phase2b` `cueq_fused` warm (ms / VRAM) |
|---|---:|---:|---:|---:|---:|
| **A — Small dense** (40 at, BS=16) | 407.25 ms / 14.7 GB | 91.70 ms / 8.1 GB | 908.53 ms / 3.3 GB | 90.74 ms / 8.2 GB | 91.1–100.9 ms / **3.3 GB (-59%)** |
| **B — Medium var** (80–180 at, BS=8) | 447.70 ms / 20.7 GB | 107.06 ms / 11.0 GB | 2086.70 ms / 4.5 GB | 100.50 ms / 11.1 GB | **90.3–99.5 ms / 4.6 GB (-59%)** |
| **C — Large cell** (350 at, BS=4) | 562.94 ms / 24.8 GB | 125.52 ms / 13.2 GB | 1757.04 ms / 5.3 GB | 101.69 ms / 13.0 GB | **90.2–99.2 ms / 5.5 GB (-58%)** |

*(Nota: i tempi `cueq_fused` dipendono dal numero di warmup step rispetto al riempimento della cache bucket in epoca 0: `90.2–90.3 ms` con `edge_bucket=4096` caldo, `99.2–99.5 ms` con `edge_bucket=8192` e 10 warmup; su epoche reali da 136+ batch come MPA-0 la cache è satura dall'epoca 1.)*

### 2.3 Esito Guardrails & Export Compatibility
- **Guardrails `float64` (`e3nn`, `cueq`, `cueq_fused`, 5 specie + multi-head 89 specie + `regime_B` bucketing):** **PASS** (`state_dict` identico, forze `<= 1.91e-17`, gradienti `<= 5.64e-18`, invarianza/equivarianza SO(3) `<= 1.42e-14`, forze a differenze finite `<= 1.17e-8`).
- **Roundtrip `cueq_fused` → `e3nn` (`strict=True`) + TorchScript + `LAMMPS_MACE` (`check_export_compat.py`):** **PASS** (errore TorchScript `0.000e+00`, export `LAMMPS_MACE` single-head e multi-head 89 specie `PASS`).
- **Verifica export sul modello reale salvato da Run C (`verify_real_export.py`):** **PASS** — reload FP64 (`ScaleShiftMACE`, `heads=['pt_head', 'Default']`, `947,668` parametri `torch.float64`, già riconvertito `e3nn` pulito da `run_train.py`), inferenza reale su `Default` (118 atomi, `E=-36225.002813 eV`, `max|F|=4.3791 eV/A`) e `pt_head` (12 atomi, `E=-93.610637 eV`, `max|F|=0.0681 eV/A`), export + save + reload `TorchScript` (`14.66 MB`) e `LAMMPS_MACE` su entrambe le teste (`Default` e `pt_head`, `14.69 MB`).

---

## 3. Guida passo-passo per applicare la patch in produzione

Supponendo che il repository MACE di produzione si trovi in `$PROD_MACE_REPO` (es. `/leonardo/home/userexternal/amorittu/LEYLA_V2/LEYLA/MACE/mace`):

```bash
# 1. Verifica che il repo sia pulito e sul commit base atteso (4fdfccd1, MACE 0.3.18)
cd "$PROD_MACE_REPO"
git status --short
git rev-parse --short HEAD   # atteso: 4fdfccd1

# 2. (Consigliato) Crea un branch dedicato prima di applicare la patch
git checkout -b opt/mace-fp64-cueq-fused

# 3. Dry-run di controllo (non modifica alcun file)
git apply --check /path/to/mace_float64_opt.patch

# 4. Applica la patch e committa localmente
git apply /path/to/mace_float64_opt.patch
git status --short
git commit -am "perf: apply MACE float64 + cueq conv_fusion shape-bucketing patch"
```

### Verifica installazione Python (editable vs non-editable)
```bash
# Controlla che il venv di produzione importi esattamente $PROD_MACE_REPO
/path/to/prod_venv/bin/python -c "import mace; print(mace.__file__)"
```
- Se il percorso stampato punta già a `$PROD_MACE_REPO/mace/__init__.py` (installazione editable `-e`), **non serve reinstallare nulla**.
- Se invece punta dentro `site-packages/`, reinstalla in modalità editable senza toccare le dipendenze:
  ```bash
  /path/to/prod_venv/bin/pip install --no-deps --no-build-isolation -e "$PROD_MACE_REPO"
  ```

### Verifica post-applicazione su nodo GPU (`boost_qos_dbg`)
Se si dispone della cartella `audit_bench/`:
```bash
python audit_bench/guardrails.py --check-baseline --backend cueq_fused \
    --baseline-path audit_bench/baseline_s2a_cueq_fp64.pt \
    --mh89-baseline-path audit_bench/baseline_s2a_mh89_cueq_fp64.pt

python audit_bench/check_export_compat.py
```

---

## 4. Modifiche esatte per gli script SLURM / `leyla`

### 4.1 Variabili d'ambiente consigliate prima di lanciare `run_train.py`
```bash
# Cache NVRTC persistente (compila i kernel CUDA di cuequivariance una sola volta su disco!)
export CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR="/leonardo_scratch/large/userexternal/$USER/.cache/cueq_nvrtc"
export CUEQUIVARIANCE_OPS_PARALLEL_COMPILE=1
mkdir -p "$CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR"
```

Variabili opzionali di tuning (la patch imposta già i default ottimali, modificarle solo per esperimenti mirati):
- `MACE_CUEQ_NODE_BUCKET` (default `256`; `0` disabilita il bucketing)
- `MACE_CUEQ_EDGE_BUCKET` (default `8192`; `0` disabilita il bucketing)
- `CUEQUIVARIANCE_OPS_U1D_ALGOS` (default `"1,2,4"`; `"4"` per cold-start minimo assoluto se si ha poca cache)

### 4.2 I 2 flag da aggiungere a `MACE_ARGS`
Nel proprio script SLURM (es. `training_4_myjob.sh` generato da `leyla`), aggiungere esattamente questi 2 flag dentro `MACE_ARGS=( ... )`:

```bash
MACE_ARGS=(
    ... # tutti i flag esistenti invariati (--default_dtype="float64", --multiheads_finetuning="True", ecc.)
    --enable_cueq="True"
    --cueq_conv_fusion="True"
)
```

> **Requisiti ambiente venv:** assicurarsi che nel venv di produzione siano installati `cuequivariance`, `cuequivariance-torch` e `cuequivariance-ops-torch-cu12` (testati in versione `0.14.0` con PyTorch `2.14.1+cu126`). Se `cuequivariance` non è presente nell'ambiente, rimuovere i due flag: le ottimizzazioni in `loss.py`, `data.py` e `utils.py` restano comunque attive anche su `e3nn` puro.

### 4.3 Nota sul `--batch_size` in produzione (VRAM liberata)
Con `Run C` su MPA-0 reale (`batch_size=10`), il picco VRAM fisico (`nvidia-smi`) scende da **57.6–58.6 GiB** a **14.7 GiB** su A100 64 GB, liberando **~44 GiB di VRAM**:
- Si elimina completamente il rischio di OOM su configurazioni grandi o celle dense.
- È possibile valutare un aumento di `--batch_size` da `10` a **`16`–`20`** per migliorare ulteriormente la saturazione della GPU (tenendo presente che variare `batch_size` cambia leggermente la dinamica di ottimizzazione / LR effettivo; per riproducibilità stretta rispetto a run precedenti lasciare `--batch_size=10`).

---

## 5. Installazione pulita & riproducibile di un nuovo ambiente (`install_leyla_opt.sh` + `verify_leyla_opt_env.slurm`)

Per creare un nuovo ambiente isolato completo (`torch==2.14.1+cu126` pinnato in `constraints.txt`, `LEYLA` editabile se presente `pyproject.toml`, `MACE @ 4fdfccd1` patchato idempotentemente ed editabile, `cuequivariance` CUDA 12, e `Symmetrix` editabile con Kokkos CUDA Ampere80):

### 5.1 Installazione (`install_leyla_opt.sh`)
```bash
# Dentro una cartella LEYLA (installa anche LEYLA in editabile) oppure standalone:
/path/to/audit_bench/release_patch/install_leyla_opt.sh [ENV_NAME] [PATCH_FILE]

# Esempio con default (ENV_NAME=LEYLA_OPT, PATCH_FILE=<script_dir>/mace_float64_opt.patch):
/path/to/audit_bench/release_patch/install_leyla_opt.sh LEYLA_OPT
```
- Argomenti opzionali: `$1` nome/percorso virtualenv (default `LEYLA_OPT`), `$2` percorso patch (default `mace_float64_opt.patch` nella stessa cartella dello script).
- Carica automaticamente i moduli Leonardo (`python/3.11`, `gcc/12.2.0`, `cuda/12.6`, `cmake/3.27`, `openmpi/4.1.6--gcc--12.2.0-cuda-12.2`, `intel-oneapi-mkl/2024.0.0`, con fallback generici) ed esegue `unset PYTHONPATH`.
- Applica la patch in modo idempotente (`git apply --reverse --check` prima di `git checkout 4fdfccd1 && git apply`) e fissa `torch==2.14.1+cu126` via `$ENV_NAME/constraints.txt` per tutte le installazioni successive.

### 5.2 Verifica completa su GPU A100 (`verify_leyla_opt_env.slurm`)
Dopo l'installazione, lanciare il controllo end-to-end su coda `boost_qos_dbg` (1 A100, 8 CPU, 15 min):

```bash
ENV_PATH="./LEYLA_OPT" \
sbatch /path/to/audit_bench/release_patch/verify_leyla_opt_env.slurm
```
*(In alternativa passare `ENV_PATH` e `TEST_MODEL` come argomenti posizionali `$1` e `$2`; di default `TEST_MODEL` punta al modello MPA-0 reale addestrato in `audit_bench/real_ab_test/run_C_opt_cueq_fused/FT_CH3OCH3_LEYLA_AL_0_SEED_4.model`.)*

Lo script esegue 3 verifiche automatiche:
1. **Import, versioni e patch:** `torch` (CUDA OK), `mace` (path editabile + presenza `CueqConvFusionWrapper._compute_bucket_dims` / `pad_for_conv_fusion`), `cuequivariance_ops_torch`, `symmetrix` e `leyla`.
2. **Estrazione Symmetrix end-to-end:** `symmetrix_extract_mace --model "$TEST_MODEL" --atomic-numbers 1 6 8 13 14` in directory temporanea con controllo che il `.json` generato sia non vuoto e valido.
3. **Smoke test CUDA `float64` (`conv_fusion=True`):** 1 step completo forward + `WeightedEnergyForcesStressLoss` + double-backward + Adam su A100 verificando finitezza e `dtype=float64` di tutti gli output e gradienti.

