# Documentation index

Start with the top-level [README](../README.md) for the overview and the quick
start. The pages here go into detail.

| Page | Read it when you want to |
|---|---|
| [DTS_METHOD.md](DTS_METHOD.md) | Understand the temperature rule, its parameters and the differences between its copies |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Find your way around `mdistiller/` and `tools/`, or add a distiller or trainer |
| [CONFIGS.md](CONFIGS.md) | Know which config keys exist, what the command line overrides, and which configs load |
| [DATA_AND_WEIGHTS.md](DATA_AND_WEIGHTS.md) | Prepare datasets and teacher checkpoints, or find training outputs |
| [SUBPROJECTS.md](SUBPROJECTS.md) | Run the ViT, LLM, detection, CTKD, GLUE or prototype code |
| [KNOWN_ISSUES.md](KNOWN_ISSUES.md) | Check bugs and unfinished parts before trusting a code path |

Notes placed next to the code:

| File | Content |
|---|---|
| `tiny-transformers/DTS_NOTES.md` | What was changed for DTS in the ViT sub-project |
| `minillm/DTS_NOTES.md` | What was changed for DTS in MiniLLM |
| `detection/DTS_NOTES.md` | State of the unfinished DTS port to detection |
| `NLP_glue_tasks/README.md` | State of the GLUE scripts |
| `prototypes/README.md` | The Kaggle prototypes |
| `tools/visualizations/README.md` | Upstream instructions for the figure notebooks |

How these docs were produced: by reading the code and running static checks
only (Python syntax check, YAML parsing of the configs). No training,
inference or import of PyTorch code was done, so statements about runtime
behaviour are based on reading the code.
