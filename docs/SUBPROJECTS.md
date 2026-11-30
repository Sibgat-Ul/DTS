# Sub-projects

Besides the core code, the repository bundles five other code bases and a
folder of prototypes. Each one is run from inside its own folder, has its own
dependencies and keeps its upstream README. This page says what each is for,
what was changed for DTS, and how to launch it.

| Folder | Upstream | DTS added | State |
|---|---|---|---|
| [`tiny-transformers/`](#tiny-transformers) | lkhl/tiny-transformers via logit-standardization-KD | Yes | Read as working |
| [`minillm/`](#minillm) | Microsoft LMOps MiniLLM | Yes | Read as working |
| [`detection/`](#detection) | mdistiller / ReviewKD detection | Started | Unfinished |
| [`CTKD/`](#ctkd) | CTKD via logit-standardization-KD | No | Unchanged baseline |
| [`NLP_glue_tasks/`](#nlp_glue_tasks) | Annealing-KD GLUE script | Started | Unfinished |
| [`prototypes/`](#prototypes) | Own early work | n/a | Reference only |

## tiny-transformers

Distillation from a CNN (ResNet-56) into small vision transformers (DeiT, T2T,
PiT, PVT, PVTv2, ConViT, CvT) on CIFAR-100. Based on pycls.

- Upstream README: `tiny-transformers/README.md`
- DTS notes: `tiny-transformers/DTS_NOTES.md`
- Dependencies: `tiny-transformers/requirements.txt` (upstream used Python 3.8
  and PyTorch 1.8)
- Data: `tiny-transformers/data/cifar-100-python/`
- Outputs: `tiny-transformers/work_dirs/<config name>/`

```bash
cd tiny-transformers

# 1. train the CNN teacher once
python run_net.py --mode train --cfg configs/resnet/r-56_c100.yaml

# 2. distil into a ViT with a fixed temperature and logit standardization
python run_net.py --mode train --cfg configs/deit/deit-ti_c100_KD_ours.yaml --logit_stand

# 3. the same with DTS
python run_net.py --mode train --cfg configs/deit/deit-ti_c100_KD_ours.yaml \
    --use_scheduler --init_temp 6 --min_temp 2 --max_temp 6
```

As in the core code, flags of `run_net.py` are written over the YAML on every
run. Their defaults are: `--epochs 100`, `--kd_weight 0.5`,
`--extra_kd_weight 2.5`, `--inter_weight 2.5`, `--n_gpu 1`, `--min_temp 2`,
`--max_temp 6`, `--init_temp 6`, `--curve_shape 1.0`. Feature (intermediate)
distillation is on only with `--use_inter`. The logit-distillation loss is
computed only when `--logit_stand` or `--use_scheduler` is given, and it is
added to the total loss only when the YAML sets `DISTILLATION.ENABLE_LOGIT`
(the `*_KD_ours.yaml` configs do).

## minillm

Distillation of large language models (GPT-2, OPT, LLaMA, and others) on
instruction-following data. Vendored from Microsoft LMOps.

- Upstream README: `minillm/README.md` (data, checkpoints, all scripts)
- DTS notes: `minillm/DTS_NOTES.md`
- Dependencies: `minillm/install.sh` (a modified `transformers` fork,
  DeepSpeed, PEFT and others)
- Data and models: `minillm/data/`, `minillm/processed_data/`,
  `minillm/checkpoints/`, `minillm/results/`

DTS is enabled with `--use_scheduler` and tuned with `--init_temperature`
(3.0), `--max_temperature` (3.0) and `--min_temperature` (1.0), defined in
`minillm/arguments.py`. It is implemented for two training modes:

| Mode | Code | Launch |
|---|---|---|
| KD and SeqKD (`finetune.py`) | `DynamicTemperatureScheduler` in `finetune.py` | `scripts/opt/seqkd/ours_seqkd_1.3B_13B.sh` (provided) |
| MiniLLM (`train_minillm.py`) | `minillm/minillm/trainer.py` and `minillm/minillm/losses.py` | Add `--use_scheduler` to a `scripts/*/minillm/*.sh` script |

```bash
cd minillm
# argument 1: absolute path of this folder; argument 2: port (optional)
bash scripts/opt/seqkd/ours_seqkd_1.3B_13B.sh /absolute/path/to/DTS/minillm
```

The provided script is the upstream `seqkd_1.3B_13B.sh` with one extra line
(`--use_scheduler`). It expects two GPUs, the OPT-1.3B student in
`checkpoints/`, the fine-tuned OPT-13B teacher in `results/opt/train/sft/` and
the pseudo-labelled data in `processed_data/dolly/pseudo/opt-13B-sft/`.

## detection

Object detection distillation on COCO with Detectron2, from mdistiller
(ReviewKD code base).

- Upstream README: `detection/README.md`
- DTS notes: `detection/DTS_NOTES.md`
- Dependencies: Detectron2, plus the `mdistiller` package from this repository
  (`model/rcnn.py` imports its KD and DKD losses)
- Data and weights: `detection/datasets/` (COCO), `detection/pretrained/`

```bash
cd detection
python3 train_net.py --config-file configs/DKD/DKD-R18-R101.yaml --num-gpus 4
```

A DTS scheduler class and a KD branch were added to `model/rcnn.py`, but the
branch is incomplete. Treat this folder as not working until it is finished;
the details are in `detection/DTS_NOTES.md`.

## CTKD

Curriculum Temperature for Knowledge Distillation, with the logit
standardization option of the base repository. Used as a baseline. No DTS
changes were made.

- Upstream README: `CTKD/README.md`
- Dependencies: `CTKD/requirements.txt`
- Teachers: `CTKD/save/models/`; dataset path set in `CTKD/dataset/cifar100.py`

```bash
cd CTKD
sh scripts/run_cifar_distill.sh      # see CTKD/scripts/ for the variants
```

## NLP_glue_tasks

Two scripts for distillation on GLUE with HuggingFace transformers:

| File | Content | State |
|---|---|---|
| `annealing_kd_glue.py` | Annealing-KD GLUE script with a DTS class and a `train_with_scheduler` function added | Not runnable as it is |
| `vanilla_kd_nlp.py` | Small `DistillationPipeline` class for sequence-classification KD | A class only, no entry point |

See `NLP_glue_tasks/README.md`.

## prototypes

Early Kaggle versions of the method, kept for reference:

| Path | Content |
|---|---|
| `prototypes/dt-scheduler.ipynb` | Self-contained notebook: trainer, KD with logit standardization, plots |
| `prototypes/ours_dir/` | Script version: `ours_train.py`, `ours_utils/Distiller.py`, a copy of the CTKD model zoo |

See `prototypes/README.md`. The current implementation is the one in
`mdistiller/engine/trainer.py`.
