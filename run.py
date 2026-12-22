"""Launch one training or evaluation job from the repository root."""

import argparse
from datetime import datetime
import os
import subprocess
import sys
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VISION = {
    "qwen": ("Qwen/Qwen2.5-0.5B", "qwen2.5-0.5b", "qwen2_base", 12),
    "stablelm": ("stabilityai/stablelm-2-zephyr-1_6b", "stablelm-2-zephyr-1.6b", "phi", 12),
    "phi": ("microsoft/phi-2", "phi-2", "phi", 16),
}


def flags(**items):
    return [arg for k, v in items.items() for arg in ("--" + k, str(v))]


def launch(a, *args):
    cmd = list(map(str, args))
    print(shlex.join(cmd), flush=True)
    if not a.dry_run:
        subprocess.run(
            cmd, check=True, cwd=ROOT / a.modality, env={**os.environ, "WANDB_MODE": "disabled"}
        )


def distributed(a):
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={a.gpus}",
    ]


def accumulation(batch, n):
    if batch % n:
        raise ValueError(
            f"Global batch {batch} must be divisible by microbatch times GPU count ({n})."
        )
    return batch // n


def vision(a):
    base, folder, template, layer = VISION[a.backbone]
    if a.action == "eval":
        launch(
            a,
            "bash",
            "evaluate.sh",
            a.checkpoint or ROOT / "weights/vision" / folder,
            a.data / "eval",
            a.out,
            template,
            a.backbone + "-" + a.method,
        )
        return
    kind = {"mlp": "mlp2x_gelu", "qformer": "light_qformer", "encore": "encore"}[a.method]
    for stage, batch, lr, file in [
        (1, 256, 1e-3, "blip_laion_cc_sbu_558k.json"),
        (2, 128, 2e-5, "llava_v1_5_mix665k.json"),
    ]:
        options = dict(
            model_name_or_path=base,
            vision_tower="google/siglip-so400m-patch14-384",
            connector_type=kind,
            data_path=a.data / "text_files" / file,
            image_folder=a.data / "llava/llava_pretrain/images" if stage == 1 else a.data,
            is_multimodal=True,
            conv_version="pretrain" if stage == 1 else template,
            mm_vision_select_layer=-2,
            image_aspect_ratio="square",
            attn_implementation="flash_attention_2",
            bf16=True,
            training_recipe="common",
            tune_type_llm="frozen" if stage == 1 else "full",
            tune_type_vision_tower="frozen",
            tune_type_connector="full",
            num_queries=128,
            num_resampler_layers=2,
            num_train_epochs=1,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=accumulation(batch, 8 * a.gpus),
            learning_rate=lr,
            weight_decay=0,
            warmup_ratio=0.03,
            lr_scheduler_type="cosine",
            logging_steps=1,
            model_max_length=2048,
            gradient_checkpointing=True,
            lazy_preprocess=True,
            tokenizer_use_fast=False,
            save_strategy="no",
            report_to="none",
            output_dir=a.out / f"stage{stage}",
            deepspeed="scripts/zero3.json",
        )
        if kind == "encore":
            options.update(
                recovery_num_heads=8,
                encore_text_only_mode="none",
                encore_use_self_attn=False,
                encore_embed_fusion=True,
                encore_dropout=0.1,
                compressor_query_inject_type="low_rank",
                compressor_low_rank=64,
                recovery_route_layers=layer,
                recovery_gate_mode="per_channel",
                encore_gamma_max=0.1,
                encore_norm_cap_eps=0.1,
                encore_use_channel_gate=True,
            )
        if stage == 2:
            options.update(
                pretrained_model_path=a.out / "stage1",
                group_by_modality_length=True,
                mm_projector_lr=2e-4,
            )
        launch(a, *distributed(a), "-m", "tinyllava.train.train", *flags(**options))


def protein(a):
    options = dict(
        esm_path="facebook/esm2_t33_650M_UR50D",
        llama_path="meta-llama/Llama-3.1-8B-Instruct",
        root_csv_dir=a.data,
    )
    if a.method == "encore":
        options.update(
            num_protein_tokens=64,
            enable_fusion=False,
            encore_use_self_attn=True,
            compressor_low_rank=64,
            encore_route_layers=16,
            encore_route_gate_mode="per_channel",
        )
    elif a.method == "qformer":
        options.update(num_protein_tokens=64, qformer_layers=2, qformer_mlp_ratio=4.0)
    if a.action == "eval":
        kind = {"encore": "encore_exit", "qformer": "qformer", "mlp": "hf"}[a.method]
        launch(
            a,
            sys.executable,
            "-m",
            "scripts.evaluate",
            *flags(
                **options,
                model_type=kind,
                ckpt_path=a.checkpoint or ROOT / "weights/protein/Llama-3.1-8B-ENCORE",
                save_generation_dir=a.out,
                generate_split="test",
                batch_size=32,
                max_generation_length=512,
                run_benchmark=True,
            ),
        )
        return
    if not a.dry_run:
        import torch

        if torch.cuda.device_count() != a.gpus:
            raise ValueError("Set CUDA_VISIBLE_DEVICES to the requested number of GPUs.")
    options.update(
        torch_dtype="bfloat16",
        learning_rate=2e-4,
        random_seed=42,
        warmup_ratio=0.06,
        train_split="train",
        eval_split="val",
        gradient_clipping=1.0,
    )
    if a.method == "encore":
        options.update(encore_version="encore_exit", train_fusion=True)
    for stage, batch, epochs, micro in [("contrast", 256, 12, 16), ("instruct", 8, 24, 1)]:
        module = "align_mlp" if a.method == "mlp" and stage == "contrast" else "train_" + a.method
        args = dict(
            options,
            save_checkpoint_dir=a.out / stage,
            num_epochs=epochs,
            save_every_epochs=epochs,
            batch_size_per_device=micro,
            gradient_accumulation_steps=accumulation(batch, micro * a.gpus),
        )
        if a.method != "mlp":
            args.update(stage=stage)
        if stage == "contrast":
            args.update(
                esm_tuning="lora", esm_lora_rank=32, esm_lora_alpha=64, contrastive_num_segments=2
            )
            if a.method != "mlp":
                args.update(contrastive_output_llama_layer=16)
        else:
            if a.dry_run:
                ckpt = a.out / "contrast/epoch_12"
            else:
                paths = list((a.out / "contrast").rglob("epoch_12/model_checkpoint_12.pt"))
                if len(paths) != 1:
                    raise RuntimeError(
                        "Expected a single contrastive checkpoint. Use a fresh output directory."
                    )
                ckpt = paths[0].parent
            args.update(
                load_model_checkpoint_path=ckpt / "model_checkpoint_12.pt",
                load_esm_adapter_checkpoint_dir=ckpt / "esm_adapter_checkpoint",
                esm_tuning="frozen",
                esm_load_tuning="lora",
                esm_load_lora_rank=32,
                esm_load_lora_alpha=64,
                lora_rank=32,
                llama_lora_target="self_attn",
                name_dropout=0.8,
                taxonomy_dropout=0.8,
                disable_gradient_checkpointing=True,
            )
            if a.method != "mlp":
                args.update(use_lora=True)
            if a.method == "qformer":
                args.update(train_qformer=True)
        launch(a, sys.executable, "-m", "scripts." + module, *flags(**args))


def molecule(a):
    cfg = "configs/" + a.method + ".yaml"
    base = ["model.gnn_ckpt=" + str(a.data / "gin_contextpred.pth")]
    if a.action == "train":
        for name in ("chembl", "drugbank", "pubchem"):
            for key, split in [
                ("storage", "train"),
                ("storage_valid", "valid"),
                ("storage_test", "test"),
            ]:
                if name != "pubchem" or split == "train":
                    base.append(
                        f"datasets.{name}.build_info.{key}={a.data}/protocol/{name}/__split__{split}"
                    )
        launch(
            a,
            *distributed(a),
            "train.py",
            "--cfg-path",
            cfg,
            "--options",
            *base,
            f"run.output_dir={a.out}",
            f"run.world_size={a.gpus}",
            f"run.iters_per_epoch={5711 * accumulation(32, 8 * a.gpus)}",
            f"run.accum_grad_iters={accumulation(32, 8 * a.gpus)}",
        )
        return
    if not a.dry_run:
        a.out.mkdir(exist_ok=True, parents=True)
    ckpt = a.checkpoint or ROOT / "weights/molecule/vicuna-7b/adapters.safetensors"
    for name, mode, length in [
        ("chembl_route_prodrug", "binary", 64),
        ("cytotoxicity", "binary", 64),
        ("drugbank_free_text", "text", 300),
    ]:
        test = a.data / "protocol/benchmarks" / (name + "_test.json")
        pred = a.out / (name + "_pred.json")
        launch(
            a,
            sys.executable,
            "inference.py",
            "--cfg-path",
            cfg,
            "--in_file",
            test,
            "--out_file",
            pred,
            "--max_new_tokens",
            length,
            "--options",
            *base,
            "run.amp_encoder=false",
            "run.amp_proj=true",
            f"model.ckpt={ckpt}",
        )
        launch(
            a,
            sys.executable,
            "tools/evaluate_paper_protocol.py",
            "--mode",
            mode,
            "--pred-file",
            pred,
            "--benchmark-json",
            test,
            "--out-prefix",
            a.out / name,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=["vision", "protein", "molecule"])
    parser.add_argument("action", choices=["train", "eval"])
    parser.add_argument("method", choices=["encore", "mlp", "qformer"])
    parser.add_argument("--backbone", choices=VISION, default="qwen")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    if a.gpus < 1:
        parser.error("Specify at least one GPU")
    if a.checkpoint:
        a.checkpoint = a.checkpoint.resolve()
        if not a.dry_run and not a.checkpoint.exists():
            parser.error("Missing checkpoint")
    if a.action == "eval" and a.method != "encore" and not a.checkpoint:
        parser.error("Pass your trained baseline via --checkpoint")
    stem = Path(a.modality) / a.backbone if a.modality == "vision" else Path(a.modality)
    a.data = (a.data or ROOT / "data" / a.modality).resolve()
    a.out = (a.out or ROOT / "runs" / stem / a.method / a.action).resolve()
    if a.action == "eval" and not a.dry_run:
        a.out = a.out / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        print(f"Evaluation output in {a.out}", flush=True)
    {"vision": vision, "protein": protein, "molecule": molecule}[a.modality](a)
    if a.action == "eval":
        launch(a, sys.executable, ROOT / "score.py", a.modality, a.out)


if __name__ == "__main__":
    main()
