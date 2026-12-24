"""
BandRank training for text passage rerankers (Qwen3-8B on TREC DL).

Shares the BandRankTrainer, ListwiseBatchSampler, and scoring formulation
with train/train_reranker.py, loading causal LM checkpoints with plain text passages.
"""

import json
import logging
import os
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_reranker import (  # noqa: E402
    DEFAULT_INSTRUCTION,
    MAX_LENGTH,
    SYSTEM_PROMPT_TEXT,
    BandRankTrainer,
    ListwiseBatchSampler,
    LoraArguments,
    RerankerDataset,
    RerankerTrainingArguments,
    flatten_groups,
    load_rank_list_jsonl,
    patch_dataloaders,
    run_training_loop,
)

logger = logging.getLogger(__name__)


class TextRerankerCollator:
    def __init__(self, tokenizer, max_length: int = MAX_LENGTH, enable_thinking: bool = False):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.enable_thinking = enable_thinking
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"

        tail_text = "<|im_start|>assistant\n"
        if not self.enable_thinking:
            tail_text += "<think>\n\n</think>\n\n"
        self.gen_prompt_tail_len = max(
            5, len(self.tokenizer(tail_text, add_special_tokens=False)["input_ids"])
        )

    def _truncate_tokens(self, tokens: List[int], max_length: int) -> List[int]:
        if len(tokens) <= max_length:
            return tokens
        special = set(self.tokenizer.all_special_ids)
        keep_non_special = max(0, max_length - sum(1 for t in tokens if t in special))
        out, kept = [], 0
        for t in tokens:
            if t in special:
                out.append(t)
            elif kept < keep_non_special:
                out.append(t)
                kept += 1
        return out

    @staticmethod
    def _build_messages(ex: Dict) -> List[Dict[str, str]]:
        instruct = ex.get("instruction") or DEFAULT_INSTRUCTION
        user_content = (
            f"<Instruct>: {instruct}"
            f"<Query>:{ex['query_text']}"
            f"\n<Document>:{ex['doc_text']}"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT_TEXT},
            {"role": "user", "content": user_content},
        ]

    def __call__(self, batch: List[Dict]) -> Dict[str, Any]:
        texts = [
            self.tokenizer.apply_chat_template(
                self._build_messages(ex),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
            for ex in batch
        ]
        inputs = self.tokenizer(text=texts, truncation=False, padding=False)

        tail = self.gen_prompt_tail_len
        for i in range(len(inputs["input_ids"])):
            ids = inputs["input_ids"][i]
            inputs["input_ids"][i] = self._truncate_tokens(ids[:-tail], self.max_length) + ids[-tail:]

        padded = self.tokenizer.pad(
            {"input_ids": inputs["input_ids"]}, padding=True, return_tensors="pt"
        )
        inputs.update(padded)

        inputs["grades"] = torch.tensor([float(ex["grade"]) for ex in batch], dtype=torch.float32)
        inputs["fine_ranks"] = torch.tensor([float(ex["fine_rank"]) for ex in batch], dtype=torch.float32)
        qid_to_gid: Dict[str, int] = {}
        gids = [qid_to_gid.setdefault(str(ex["query_id"]), len(qid_to_gid)) for ex in batch]
        inputs["query_group_ids"] = torch.tensor(gids, dtype=torch.long)
        return inputs


@dataclass
class TextModelArguments:
    model_name_or_path: str = field(metadata={"help": "Pretrained causal LM path or HuggingFace repo ID."})
    attn_implementation: str = field(default="flash_attention_2")
    enable_thinking: bool = field(default=False)


@dataclass
class TextDataArguments:
    rank_list_jsonl: str = field(metadata={"help": "Path to text rank_list JSONL (with passage_text)."})
    list_size: int = field(default=8)
    eval_ratio: float = field(default=0.0)
    instruction: str = field(default=DEFAULT_INSTRUCTION)
    max_length: int = field(default=MAX_LENGTH)


def _load_causal_backbone(model_path: str, dtype: torch.dtype, attn_implementation: str):
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=dtype,
            attn_implementation=attn_implementation,
        )
    except Exception as e:
        if attn_implementation == "flash_attention_2":
            logger.warning("flash_attention_2 unavailable (%s); falling back to sdpa", e)
            return AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=dtype,
                attn_implementation="sdpa",
            )
        raise


def load_text_model(model_path: str, dtype: torch.dtype, attn_implementation: str):
    adapter_cfg_path = os.path.join(model_path, "adapter_config.json")
    if os.path.isfile(adapter_cfg_path):
        with open(adapter_cfg_path, encoding="utf-8") as f:
            base_path = json.load(f).get("base_model_name_or_path")
        if not base_path:
            raise ValueError(f"Missing base_model_name_or_path in {adapter_cfg_path}")
        base_model = _load_causal_backbone(base_path, dtype, attn_implementation)
        return PeftModel.from_pretrained(base_model, model_path).merge_and_unload()
    return _load_causal_backbone(model_path, dtype, attn_implementation)


def main():
    parser = HfArgumentParser((TextModelArguments, TextDataArguments, LoraArguments, RerankerTrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, lora_args, training_args = parser.parse_json_file(sys.argv[1])
    else:
        model_args, data_args, lora_args, training_args = parser.parse_args_into_dataclasses()

    if training_args.gradient_checkpointing and training_args.gradient_checkpointing_kwargs is None:
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": True}

    set_seed(training_args.seed)

    groups = load_rank_list_jsonl(
        data_args.rank_list_jsonl,
        data_args.instruction,
        allow_text_doc=True,
    )
    rng = random.Random(training_args.seed)
    rng.shuffle(groups)
    if data_args.eval_ratio > 0.0:
        n_eval = max(1, int(len(groups) * data_args.eval_ratio))
        eval_split, train_split = groups[:n_eval], groups[n_eval:]
        eval_examples, eval_groups = flatten_groups(eval_split)
        eval_dataset = RerankerDataset(eval_examples)
    else:
        train_split = groups
        eval_examples, eval_groups, eval_dataset = [], None, None

    train_examples, train_groups = flatten_groups(train_split)
    train_dataset = RerankerDataset(train_examples)
    logger.info("Split: %d train query groups, %d eval query groups",
                len(train_split), 0 if eval_groups is None else len(eval_groups))

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model_dtype = torch.bfloat16 if training_args.bf16 else torch.float32
    model = load_text_model(model_args.model_name_or_path, model_dtype, model_args.attn_implementation)
    model.config.use_cache = False

    vocab = tokenizer.get_vocab()
    yes_token_id, no_token_id = vocab["yes"], vocab["no"]

    if lora_args.use_lora:
        peft_config = LoraConfig(
            r=lora_args.lora_r,
            lora_alpha=lora_args.lora_alpha,
            lora_dropout=lora_args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=lora_args.lora_target_modules,
        )
        model = get_peft_model(model, peft_config)
        if training_args.gradient_checkpointing:
            model.enable_input_require_grads()
        model.print_trainable_parameters()

    collator = TextRerankerCollator(
        tokenizer,
        max_length=data_args.max_length,
        enable_thinking=model_args.enable_thinking,
    )

    if data_args.list_size > 0:
        training_args.per_device_train_batch_size = data_args.list_size
        training_args.per_device_eval_batch_size = data_args.list_size
    training_args.run_name = os.path.basename(training_args.output_dir)
    training_args.eval_strategy = "epoch" if eval_dataset is not None else "no"

    train_sampler = ListwiseBatchSampler(
        train_groups,
        [ex["grade"] for ex in train_examples],
        list_size=data_args.list_size,
        seed=training_args.seed,
        shuffle=True,
        drop_last=True,
    )
    eval_sampler = (
        ListwiseBatchSampler(
            eval_groups,
            [ex["grade"] for ex in eval_examples],
            list_size=0,
            seed=training_args.seed,
            shuffle=False,
            drop_last=False,
        )
        if eval_groups is not None
        else None
    )

    trainer = BandRankTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        yes_token_id=yes_token_id,
        no_token_id=no_token_id,
        lambda_listmle=training_args.lambda_listmle,
        lambda_anchor=training_args.lambda_anchor,
        tau_listmle=training_args.tau_listmle,
        anchor_boundaries=training_args.anchor_boundaries,
        anchor_beta=training_args.anchor_beta,
    )
    patch_dataloaders(trainer, train_sampler, eval_sampler, collator, training_args)
    run_training_loop(trainer, tokenizer, lora_args, training_args)


if __name__ == "__main__":
    main()
