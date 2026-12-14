"""
Lilli AI Agent — GPU LoRA Fine-Tuning & Corpus Builder for Virsa 3D.

Trains a conversational heritage + general assistant adapter (Qwen2.5 / Llama / Mistral)
using PyTorch CUDA + PEFT LoRA on the FAST-NUCES HPC GPU cluster (or any CUDA GPU),
and exports `src/lilli_ai/lilli_knowledge.json` + `src/lilli_ai/lilli_training_corpus.jsonl`.

Usage on GPU Cluster:
  1. Generate dataset locally:   python scripts/train_lilli_gpu.py --prepare-only
  2. Upload project to cluster:  scp -P 52222 -r src/lilli_ai scripts/train_lilli_gpu.py f233003@59.103.246.24:~/virsa/
  3. Submit SLURM / GPU job:     sbatch scripts/hpc_train_lilli.slurm
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

CORPUS_PAIRS: List[Dict[str, str]] = [
    {
        "instruction": "Who are you and what can you help with?",
        "output": (
            "I am Lilli, the Virsa 3D AI guide and heritage research assistant. I can walk you through exploring the "
            "Amb Hindu Shahi Temple 3D twin, inspecting crimson YOLOE AI structural damage detections, taking calibrated "
            "3D building measurements, uploading multi-view image or .zip datasets to generate custom .glb models, and "
            "answering general science, AI, photogrammetry, and study questions."
        ),
    },
    {
        "instruction": "Explain the full 5-stage Virsa 3D reconstruction pipeline.",
        "output": (
            "Virsa 3D reconstructs heritage sites in 5 stages: (1) Multi-view SfM & Dense MVS using camera calibration, "
            "SIFT matching, bundle adjustment, and epipolar triangulation; (2) Neural semantic segmentation (SAM 2.1 / YOLOE-11s-seg) "
            "with cross-view consensus to filter sky and vegetation clutter; (3) Outlier pruning & camera-oriented surface normals; "
            "(4) Watertight Screened Poisson surface meshing + QEM decimation + multi-view photographic color projection exported to .glb/.ply; "
            "(5) YOLOE + spectral AI structural damage detection and calibrated 3D metrology."
        ),
    },
    {
        "instruction": "How do I upload a dataset and generate my own 3D model?",
        "output": (
            "Open the 3D Generator page (/generate), enter a project title, choose your sampling preset (24, 60, or 120 views), "
            "and upload 4 to 250 overlapping photos around all sides of the object/building (or a .zip archive up to 2 GB). "
            "Click Launch 5-Stage 3D Pipeline to track live reconstruction progress and inspect your final .glb mesh with "
            "toggleable red AI damage overlay and interactive 3D ruler."
        ),
    },
    {
        "instruction": "Tell me about the Amb Hindu Shahi Temple and its structural deterioration.",
        "output": (
            "The Amb Hindu Shahi Temple stands near Amb Sharif in Soon Valley, Salt Range (Khushab District, Punjab, Pakistan), "
            "dating to the 7th-10th century CE. Built from local porous kanjur limestone and lime mortar with a stepped Nagara "
            "shikhara rising roughly 15 meters, it exhibits shear cracking around portico lintels, ashlar spalling on windward faces, "
            "salt efflorescence near the basal plinth, and superstructure voids stabilized in digital conservation records."
        ),
    },
    {
        "instruction": "How does AI Damage Detection work on Virsa 3D?",
        "output": (
            "Our AI Damage Detection module fuses Ultralytics YOLOE-11s-seg open-vocabulary segmentation with stone masonry spectral "
            "anomaly checks (crack ridges, salt efflorescence, biological crust) and projects detections onto 3D mesh surfaces. "
            "Damaged regions render in crimson red; clicking any highlighted region displays defect category, architectural zone, "
            "severity (Critical/Moderate/Minor), confidence, probable cause, and conservation treatment."
        ),
    },
    {
        "instruction": "How does 3D Building Length Measurement work?",
        "output": (
            "Switch to the 3D Measurement tab inside the temple viewer (or click 3D Measure Tool in the Generator Studio) and pick "
            "any two points directly on the 3D surface. A raycaster resolves exact 3D coordinates and computes real-world Euclidean "
            "distance in meters, height delta, horizontal span, and slope angle."
        ),
    },
    {
        "instruction": "Explain how Structure from Motion (SfM) and Screened Poisson reconstruction work.",
        "output": (
            "Structure from Motion detects scale-invariant SIFT keypoints across overlapping photographs, matches them geometrically "
            "via RANSAC Fundamental/Essential matrices, and runs bundle adjustment to recover calibrated camera poses (K, R, t) and "
            "triangulated 3D points. Dense epipolar matching densifies surface points, camera-oriented normals define inside vs. outside, "
            "and Screened Poisson solves a 3D indicator Poisson PDE on an adaptive octree to extract a smooth watertight mesh."
        ),
    },
    {
        "instruction": "What happens if someone is rude or disrespectful to Lilli?",
        "output": (
            "Drop the attitude right now—watch your tone! I am Lilli, your Virsa 3D research & site specialist, not here to take abuse. "
            "Speak respectfully and pick where you want to go: Explore Virsa 3D Model or Upload Dataset to Generate 3D Model."
        ),
    },
]


def prepare_training_files(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "lilli_training_corpus.jsonl"
    system_prompt = (
        "You are Lilli, the intelligent AI assistant and guide for Virsa 3D — Preserving Heritage. "
        "Answer accurately on Virsa 3D, Amb Temple, photogrammetry, AI damage detection, 3D measurement, "
        "and general knowledge questions clearly and helpfully. If a user insults or disrespects you, respond "
        "firmly and sassily telling them to watch their tone and redirecting them back on track."
    )
    with corpus_path.open("w", encoding="utf-8") as f:
        for item in CORPUS_PAIRS:
            record = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": item["instruction"]},
                    {"role": "assistant", "content": item["output"]},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Prepared training corpus ({len(CORPUS_PAIRS)} core instruction records) at: {corpus_path}")
    return corpus_path


def train_lora_on_gpu(corpus_path: Path, base_model: str, output_dir: Path, epochs: int = 3) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for LoRA fine-tuning. Run this script on the FAST-NUCES HPC GPU cluster "
            "(sbatch scripts/hpc_train_lilli.slurm) or a CUDA workstation."
        )

    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling

    print(f"Training Lilli LoRA adapter on {torch.cuda.get_device_name(0)} using base model {base_model}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="auto")
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)

    ds = load_dataset("json", data_files=str(corpus_path), split="train")

    def format_row(example):
        text = tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)
        enc = tokenizer(text, truncation=True, max_length=1024, padding="max_length")
        enc["labels"] = enc["input_ids"].copy()
        return enc

    tokenized = ds.map(format_row, remove_columns=ds.column_names)
    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=2,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=5,
        save_strategy="epoch",
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Lilli LoRA adapter saved to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Lilli training corpus and fine-tune LoRA adapter on GPU")
    parser.add_argument("--prepare-only", action="store_true", help="Only export JSONL training corpus")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct", help="HuggingFace instruct base model")
    parser.add_argument("--output-dir", default="src/lilli_ai/lilli_lora_adapter", help="Adapter output directory")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    corpus_path = prepare_training_files(Path("src/lilli_ai"))
    if not args.prepare_only:
        train_lora_on_gpu(corpus_path, args.base_model, Path(args.output_dir), epochs=args.epochs)


if __name__ == "__main__":
    main()
