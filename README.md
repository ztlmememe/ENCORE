<h1 align="center">ENCORE</h1>

<p align="center">
  <strong>Compress at Input, Recover at Depth:<br>Improving the Performance–Efficiency Trade-off for MLLMs</strong>
</p>

<p align="center">
  Tianle Zhang<sup>1</sup>, Wanlong Fang<sup>1,2</sup>, Ying-Peng Tang<sup>1</sup>, Alvin Chan<sup>1,3,4</sup><br>
  Nanyang Technological University, Singapore
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=GOGKVDxKQl"><img alt="ICLR 2027 paper on OpenReview" src="https://img.shields.io/badge/ICLR_2027-Paper-5146A5"></a>
  <a href="https://huggingface.co/tianle233/ENCORE"><img alt="Five ENCORE checkpoints on Hugging Face" src="https://img.shields.io/badge/Models-0F766E?logo=huggingface"></a>
  <a href="https://huggingface.co/datasets/tianle233/ENCORE"><img alt="Training data and splits on Hugging Face" src="https://img.shields.io/badge/Dataset-B45309?logo=huggingface"></a>
</p>

<p align="center">
  <a href="figures/encore.png"><img src="figures/encore.png" width="100%" alt="ENCORE architecture with the vision recovery path. The compressor produces a short sequence of tokens. One decoder layer attends to the full projected image features."></a>
</p>

**ENCORE** compresses encoder features into a short sequence of input tokens. During prefill, one decoder layer attends to the full projected image features for vision (shown above). For proteins and molecules, it attends again to the compressed summary of 64 and 8 tokens, respectively.

To reproduce Tables 1–3, [evaluate one of five checkpoints](#run-an-evaluation) or [train and score](#train-and-score) ENCORE, MLP and Q-Former on the [same data splits](#prepare-inputs).

## Run an evaluation

Use a separate Python environment per modality. Run commands from the repository root on Linux with CUDA. The example below uses Python 3.10. Install PyTorch for your CUDA version first if the default wheels do not match your system.

```bash
python -m venv .venv-vision
source .venv-vision/bin/activate
python -m pip install -U pip wheel packaging ninja
python -m pip install -r vision/requirements.txt
python -m pip install flash-attn==2.5.7 --no-build-isolation
python prepare.py weights qwen
# Prepare the vision evaluation assets described below.
python run.py vision eval encore --backbone qwen
```

| Environment | Python | Install with pip | Additional setup |
|---|---|---|---|
| Vision | 3.10 | `-r vision/requirements.txt` | FlashAttention 2.5.7 for training |
| Protein | 3.10 | `-r protein/requirements.txt` | Install `flash-attn==2.8.3 --no-build-isolation` after PyTorch for training |
| Molecule | 3.9 | `-r molecule/requirements.txt` | Run `python -m nltk.downloader punkt punkt_tab wordnet omw-1.4` |

FlashAttention builds need a matching CUDA toolkit. The loaders use the local Hugging Face cache. For gated models, accept the upstream terms and use the Hub CLI to sign in before starting.

## Prepare inputs

[ENCORE data](https://huggingface.co/datasets/tianle233/ENCORE) and [ENCORE models](https://huggingface.co/tianle233/ENCORE) are separate Hub repositories. Check the data card for source terms. The commands below pin revisions, verify input files and write to `data/<modality>/`. Pass the same `--data PATH` to `prepare.py data` and `run.py` to change that directory.

### Vision

- **Evaluate** with the [TinyLLaVA data layout](https://tinyllava-factory.readthedocs.io/en/latest/Prepare%20Datasets.html). Place GQA, MME, POPE, TextVQA, ScienceQA and MMMU under `data/vision/eval/{gqa,MME,pope,textvqa,scienceqa,MMMU}`. Include the official GQA, MME and MMMU scoring tools. [evaluate.sh](vision/evaluate.sh) lists the exact filenames. Scorers write inside the benchmark directories, so use a writable copy and run one evaluation at a time.
- **Train** with `python prepare.py data vision --images`. This fetches the original [pretraining](https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain) and [instruction](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K) annotations, verifies both hashes and extracts the referenced training images. The seven image archives total about 100 GB before extraction. Existing images are reused. Omit `--images` for annotations only. The public Parquet preview withholds some text, so train with the original JSON files prepared by this command.
- Choose `qwen`, `stablelm` or `phi` for both `prepare.py weights` and `--backbone`. Each download includes the tuned decoder, SigLIP and connector. Initial loading may also fetch base configs.

### Protein

Obtain access to [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct). The loader also fetches [ESM-2 650M](https://huggingface.co/facebook/esm2_t33_650M_UR50D). The data command downloads the training, validation and test CSVs converted from [Prot2Text-Data](https://huggingface.co/datasets/habdine/Prot2Text-Data). Scoring uses RoBERTa-large and BioBERT-large for BERTScore F1.

```bash
python prepare.py data protein
python prepare.py weights protein
python run.py protein eval encore
```

### Molecule

Download `gin_contextpred.pth` from the [DrugChat encoder folder](https://drive.google.com/drive/folders/1DlLzYf7MHHdA09l5Cv3H5KUULmtazwo1?usp=sharing) to `data/molecule/`. The loader fetches [Vicuna 7B v1.5](https://huggingface.co/lmsys/vicuna-7b-v1.5). The data command downloads the prepared splits and evaluation subsets. It joins the DrugBank indices locally with four files from a [pinned DrugChat snapshot](https://huggingface.co/datasets/youweiliang/drugchat/tree/e8650b38cb7e908894b1e2a2c9cdbc636643607d). Review the [DrugBank terms](https://go.drugbank.com/legal/terms_of_use) first. PubChem is training-only. Training still needs sufficient RAM for the full QA pool.

```bash
python prepare.py data molecule
python prepare.py weights molecule
python run.py molecule eval encore
```

## Train and score

Choose `encore`, `mlp` or `qformer`. The launcher uses two GPUs by default. Set `CUDA_VISIBLE_DEVICES` and `--gpus` consistently. Add `--dry-run` to inspect the commands. Use a fresh `--out` directory for each training run.

```bash
python run.py vision train qformer --backbone phi --out runs/phi-qformer
python run.py vision eval qformer --backbone phi --checkpoint runs/phi-qformer/stage2
python run.py protein train encore --gpus 2
python run.py molecule train mlp --gpus 2
```

| Modality | Stages | Global batch | Epochs | Learning rate | Pass to `--checkpoint` |
|---|---|---|---|---|---|
| Vision | Alignment, instruction | 256, 128 | 1, 1 | 1e-3, 2e-5 | `stage2/` |
| Protein | Contrastive, instruction | 256, 8 | 12, 24 | 2e-4, 2e-4 | The instruction run's `epoch_24/` directory |
| Molecule | Instruction | 32 | 10 | 2e-5 | The run's `checkpoint_best.pth` |

Q-Former uses two layers. ENCORE and Q-Former use 128, 64 and 8 queries for vision, protein and molecule. Evaluation defaults to the downloaded ENCORE checkpoint. Supply `--checkpoint` for any locally trained model. Each evaluation prints its output directory and the eight measured metrics. To recompute Norm-Avg, run `python score.py MODALITY OUTPUT_DIRECTORY`. The score is 100 times the mean of the eight metric-to-anchor ratios. POPE uses random-split F1.

## Licenses

Original ENCORE code and documentation use [MIT + NO CLAUDE](LICENSE), a source-available license with use restrictions. Upstream components retain their terms, including [TinyLLaVA](licenses/TinyLLaVA.txt), [Prot2Text](licenses/Prot2Text.txt), [DrugChat](licenses/DrugChat.md), [LAVIS](licenses/LICENSE_Lavis.md) and [MiniGPT-4](licenses/LICENSE_MiniGPT4.md). The [model card](https://huggingface.co/tianle233/ENCORE) lists separate checkpoint terms. StableLM is restricted to non-commercial research. Built with Llama.

## Acknowledgments

ENCORE builds on [TinyLLaVA Factory](https://github.com/TinyLLaVA/TinyLLaVA_Factory), [Prot2Text-V2](https://github.com/ColinFX/Prot2Text-V2), [DrugChat](https://github.com/youweiliang/drugchat), [LAVIS](https://github.com/salesforce/LAVIS), and [MiniGPT-4](https://github.com/Vision-CAIR/MiniGPT-4). We thank the authors for sharing their research and code.

Thanks to Codex and GPT-6.3 Astra for helping me prepare the code and data for this release. I used the original codebase, the paper, and data from past experiments as sources and cross-checked the release against them in multiple conversations. If you spot a problem, please [open an issue](https://github.com/ztlmememe/ENCORE/issues). I’ll do my best to fix it.
