"""
BandRank training for multimodal rerankers (video and document page images).

Optimizes the interval-anchored ListMLE objective on graded rank lists:
    L = lambda_listmle * L_ListMLE + lambda_anchor * L_Anchor
where score logits are z = logit("yes") - logit("no") at the final prompt token.
"""

import json
import logging
import math
import os
import random
import sys
import types
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import (
    AutoProcessor,
    HfArgumentParser,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

try:
    import torchcodec  # noqa: F401
except Exception:
    pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
for _lib in ("torchcodec", "qwen_vl_utils", "qwen-vl-utils"):
    logging.getLogger(_lib).setLevel(logging.WARNING)

MAX_LENGTH = 10240
IMAGE_BASE_FACTOR = 16
IMAGE_FACTOR = IMAGE_BASE_FACTOR * 2
MIN_PIXELS = 4 * IMAGE_FACTOR * IMAGE_FACTOR
MAX_PIXELS = 1800 * IMAGE_FACTOR * IMAGE_FACTOR
FPS = 1
MAX_FRAMES = 64
FRAME_MAX_PIXELS = 768 * IMAGE_FACTOR * IMAGE_FACTOR
MAX_TOTAL_PIXELS = 10 * FRAME_MAX_PIXELS

SYSTEM_PROMPT_TEXT = (
    'Judge whether the Document meets the requirements based on the Query '
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
)
DEFAULT_INSTRUCTION = "Given a search query, retrieve relevant candidates that answer the query."


def _is_image_path(path: str) -> bool:
    exts = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".svg"}
    if path.startswith(("http://", "https://")):
        from urllib.parse import urlparse
        path = urlparse(path).path
    return os.path.splitext(path.lower())[1] in exts


def _is_video_input(video: Any) -> bool:
    if isinstance(video, str):
        return True
    if isinstance(video, list) and video:
        first = video[0]
        return isinstance(first, Image.Image) or (isinstance(first, str) and _is_image_path(first))
    return False


def _sample_frames(frames: List, max_segments: int) -> List:
    if len(frames) <= max_segments:
        return frames
    idx = np.linspace(0, len(frames) - 1, max_segments, dtype=int).tolist()
    return [frames[i] for i in idx]


class RerankerFormatter:
    """Formats (query, candidate) pairs into Qwen3-VL chat messages."""

    def __init__(
        self,
        min_pixels: int = MIN_PIXELS,
        max_pixels: int = MAX_PIXELS,
        total_pixels: int = MAX_TOTAL_PIXELS,
        fps: float = FPS,
        max_frames: int = MAX_FRAMES,
        default_instruction: str = DEFAULT_INSTRUCTION,
    ):
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.total_pixels = total_pixels
        self.fps = fps
        self.max_frames = max_frames
        self.default_instruction = default_instruction

    def format_mm_content(
        self,
        text: Optional[Union[List[str], str]] = None,
        image: Optional[Any] = None,
        video: Optional[Any] = None,
        prefix: str = "Query:",
        fps: Optional[float] = None,
        max_frames: Optional[int] = None,
    ) -> List[Dict]:
        content: List[Dict] = [{"type": "text", "text": prefix}]
        texts = [] if text is None else ([text] if isinstance(text, str) else text)
        images = [] if image is None else ([image] if not isinstance(image, list) else image)
        videos = [] if video is None else ([video] if _is_video_input(video) else video)

        if not texts and not images and not videos:
            content.append({"type": "text", "text": "NULL"})
            return content

        for vid in videos:
            if isinstance(vid, list):
                vid_items = _sample_frames(vid, self.max_frames) if self.max_frames else vid
                video_content = [("file://" + e if isinstance(e, str) else e) for e in vid_items]
                video_kwargs = {"total_pixels": self.total_pixels}
            elif isinstance(vid, str):
                video_content = vid if vid.startswith(("http://", "https://")) else "file://" + vid
                video_kwargs = {
                    "fps": fps or self.fps,
                    "max_frames": max_frames or self.max_frames,
                    "total_pixels": self.total_pixels,
                }
            else:
                raise TypeError(f"Unrecognized video type: {type(vid)}")
            if video_content:
                content.append({"type": "video", "video": video_content, **video_kwargs})

        for img in images:
            if isinstance(img, Image.Image):
                image_content = img
            elif isinstance(img, str):
                image_content = img if img.startswith(("http://", "https://")) else "file://" + img
            else:
                raise TypeError(f"Unrecognized image type: {type(img)}")
            if image_content:
                content.append({
                    "type": "image",
                    "image": image_content,
                    "min_pixels": self.min_pixels,
                    "max_pixels": self.max_pixels,
                })

        for txt in texts:
            content.append({"type": "text", "text": txt})
        return content

    def format_mm_instruction(
        self,
        query_text: Optional[Union[str, tuple]] = None,
        query_image: Optional[Any] = None,
        query_video: Optional[Any] = None,
        doc_text: Optional[Union[List[str], str]] = None,
        doc_image: Optional[Any] = None,
        doc_video: Optional[Any] = None,
        instruction: Optional[str] = None,
        fps: Optional[float] = None,
        max_frames: Optional[int] = None,
    ) -> List[Dict]:
        instruct, q_txt = query_text if isinstance(query_text, tuple) else (instruction, query_text)
        contents: List[Dict] = [{
            "type": "text",
            "text": "<Instruct>: " + (instruct or self.default_instruction),
        }]
        contents.extend(self.format_mm_content(
            q_txt, query_image, query_video, prefix="<Query>:", fps=fps, max_frames=max_frames
        ))
        contents.extend(self.format_mm_content(
            doc_text, doc_image, doc_video, prefix="\n<Document>:", fps=fps, max_frames=max_frames
        ))
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_TEXT}]},
            {"role": "user", "content": contents},
        ]


def load_rank_list_jsonl(
    jsonl_path: str,
    instruction: str,
    require_video: bool = False,
    allow_text_doc: bool = False,
) -> List[List[Dict]]:
    """Load graded rank lists (one query per JSONL line); singleton queries are dropped."""
    groups: List[List[Dict]] = []
    skipped = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            qid = rec["query_id"]
            qtext = rec.get("query", "")
            group: List[Dict] = []
            for item in rec.get("rank_list", []):
                doc_video = item.get("video_path")
                doc_image = item.get("image_path")
                doc_text = (
                    (item.get("passage_text") or item.get("doc_text") or item.get("text"))
                    if allow_text_doc
                    else None
                )
                if require_video and not doc_video:
                    continue
                if doc_text is None and doc_video is None and doc_image is None:
                    continue
                grade = int(item.get("grade", 0))
                ex = {
                    "query_id": qid,
                    "query_text": qtext,
                    "doc_id": item["doc_id"],
                    "doc_text": doc_text,
                    "doc_video": doc_video,
                    "doc_image": doc_image,
                    "instruction": instruction,
                    "grade": grade,
                    "fine_rank": int(item["fine_rank"]) if item.get("fine_rank") is not None else int(1e9),
                }
                group.append(ex)
            if len(group) < 2:
                skipped += 1
                continue
            groups.append(group)

    n_docs = sum(len(g) for g in groups)
    logger.info("Loaded %d query groups (%d candidates) from %s (skipped %d)",
                len(groups), n_docs, jsonl_path, skipped)
    if not groups:
        raise ValueError(f"No usable query groups (>=2 candidates) found in {jsonl_path}")
    return groups


def flatten_groups(groups: List[List[Dict]]):
    examples: List[Dict] = []
    group_indices: List[List[int]] = []
    for g in groups:
        idxs = []
        for ex in g:
            idxs.append(len(examples))
            examples.append(ex)
        group_indices.append(idxs)
    return examples, group_indices


class RerankerDataset(Dataset):
    def __init__(self, examples: List[Dict]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict:
        return self.examples[idx]


class ListwiseBatchSampler(Sampler):
    """Yields one query group per batch, keeping top-grade positives and subsampling lower grades."""

    def __init__(
        self,
        group_indices: List[List[int]],
        grades: List[int],
        list_size: int = 8,
        seed: int = 42,
        shuffle: bool = True,
        drop_last: bool = True,
    ):
        self.groups = [list(g) for g in group_indices]
        self.grades = list(grades)
        self.list_size = int(list_size)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
        self.world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        self._epoch = 0

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)

    def __len__(self) -> int:
        n = len(self.groups)
        if self.world_size > 1:
            if self.drop_last:
                n = (n // self.world_size) * self.world_size
            n = n // self.world_size
        return n

    def _subsample(self, group: List[int], gen: torch.Generator) -> List[int]:
        batch = list(group)
        if self.list_size > 0 and len(batch) > self.list_size:
            max_grade = max(self.grades[i] for i in batch)
            keep = [i for i in batch if self.grades[i] == max_grade]
            rest = [i for i in batch if self.grades[i] != max_grade]
            n_rest = min(self.list_size - len(keep), len(rest))
            if n_rest > 0:
                perm = torch.randperm(len(rest), generator=gen).tolist()
                keep.extend(rest[j] for j in perm[:n_rest])
            batch = keep[: self.list_size]
        return batch

    def __iter__(self):
        gen = torch.Generator()
        gen.manual_seed(self.seed + self._epoch)

        order = list(range(len(self.groups)))
        if self.shuffle:
            perm = torch.randperm(len(order), generator=gen).tolist()
            order = [order[i] for i in perm]

        if self.world_size > 1:
            if self.drop_last:
                order = order[: (len(order) // self.world_size) * self.world_size]
            order = order[self.rank :: self.world_size]

        for gi in order:
            batch = self._subsample(self.groups[gi], gen)
            if not batch:
                continue
            if self.shuffle:
                bperm = torch.randperm(len(batch), generator=gen).tolist()
                batch = [batch[j] for j in bperm]
            yield batch

        self._epoch += 1


class RerankerCollator:
    def __init__(self, processor, formatter: RerankerFormatter, max_length: int = MAX_LENGTH):
        self.processor = processor
        self.formatter = formatter
        self.max_length = max_length
        self.processor.tokenizer.padding_side = "left"
        self.processor.tokenizer.truncation_side = "left"

    def _truncate_tokens(self, tokens: List[int], max_length: int) -> List[int]:
        if len(tokens) <= max_length:
            return tokens
        special = set(self.processor.tokenizer.all_special_ids)
        keep_non_special = max(0, max_length - sum(1 for t in tokens if t in special))
        out, kept = [], 0
        for t in tokens:
            if t in special:
                out.append(t)
            elif kept < keep_non_special:
                out.append(t)
                kept += 1
        return out

    def _extract_vision_inputs(self, msgs_list: List[List[Dict]], batch: List[Dict]):
        from qwen_vl_utils import process_vision_info

        images_out: List = []
        videos_out: List = []
        video_kwargs = {"do_sample_frames": False}

        for i, conv in enumerate(msgs_list):
            has_video = any(c.get("type") == "video" for m in conv for c in (m.get("content") or []))
            has_image = any(c.get("type") == "image" for m in conv for c in (m.get("content") or []))
            if not has_video and not has_image:
                continue
            try:
                imgs, vids, _ = process_vision_info(
                    [conv],
                    image_patch_size=16,
                    return_video_kwargs=True,
                    return_video_metadata=has_video,
                )
                if imgs:
                    images_out.extend(imgs)
                if vids:
                    videos_out.extend(vids)
            except Exception as e:
                logger.warning("Vision decode failed for doc %s (%s); falling back to text placeholder",
                               batch[i].get("doc_id"), e)
                ex = batch[i]
                msgs_list[i] = self.formatter.format_mm_instruction(
                    query_text=ex["query_text"],
                    doc_text=ex["doc_text"],
                    instruction=ex["instruction"],
                )

        return (images_out or None, videos_out or None, video_kwargs)

    def __call__(self, batch: List[Dict]) -> Dict[str, Any]:
        msgs_list = [
            self.formatter.format_mm_instruction(
                query_text=ex["query_text"],
                doc_text=ex["doc_text"],
                doc_video=ex["doc_video"],
                doc_image=ex.get("doc_image"),
                instruction=ex["instruction"],
            )
            for ex in batch
        ]
        images, videos, video_kwargs = self._extract_vision_inputs(msgs_list, batch)
        texts = [
            self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in msgs_list
        ]

        if videos is not None:
            videos, video_metadatas = map(list, zip(*videos))
        else:
            video_metadatas = None

        inputs = self.processor(
            text=texts,
            images=images,
            videos=videos,
            video_metadata=video_metadatas,
            truncation=False,
            padding=False,
            do_resize=False,
            **(video_kwargs or {}),
        )

        for i in range(len(inputs["input_ids"])):
            ids = inputs["input_ids"][i]
            inputs["input_ids"][i] = self._truncate_tokens(ids[:-5], self.max_length) + ids[-5:]

        padded = self.processor.tokenizer.pad(
            {"input_ids": inputs["input_ids"]}, padding=True, return_tensors="pt"
        )
        inputs.update(padded)

        inputs["grades"] = torch.tensor([float(ex["grade"]) for ex in batch], dtype=torch.float32)
        inputs["fine_ranks"] = torch.tensor([float(ex["fine_rank"]) for ex in batch], dtype=torch.float32)
        qid_to_gid: Dict[str, int] = {}
        gids = [qid_to_gid.setdefault(str(ex["query_id"]), len(qid_to_gid)) for ex in batch]
        inputs["query_group_ids"] = torch.tensor(gids, dtype=torch.long)
        return inputs


class BandRankTrainer(Trainer):
    """Interval-anchored ListMLE trainer (Eq. 1-3)."""

    def __init__(
        self,
        *args,
        yes_token_id: int,
        no_token_id: int,
        lambda_listmle: float = 1.0,
        lambda_anchor: float = 1.0,
        tau_listmle: float = 1.0,
        anchor_boundaries: str = "0.4,0.6,0.8",
        anchor_beta: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.yes_token_id = int(yes_token_id)
        self.no_token_id = int(no_token_id)
        self.lambda_listmle = float(lambda_listmle)
        self.lambda_anchor = float(lambda_anchor)
        self.tau_listmle = float(tau_listmle)
        self.anchor_beta = float(anchor_beta)

        cuts = [float(x) for x in anchor_boundaries.split(",")]
        if len(cuts) != 3 or not (0.0 < cuts[0] < cuts[1] < cuts[2] < 1.0):
            raise ValueError(f"anchor_boundaries must be 3 strictly increasing values in (0,1), got {anchor_boundaries!r}")
        bounds = [0.0] + cuts + [1.0]
        self._anchor_lo_logit = [math.log(b / (1.0 - b)) if b > 0.0 else None for b in bounds[:-1]]
        self._anchor_hi_logit = [math.log(b / (1.0 - b)) if b < 1.0 else None for b in bounds[1:]]

    def _anchor_loss(self, logits: torch.Tensor, grades: torch.Tensor) -> torch.Tensor:
        beta = self.anchor_beta
        loss = torch.zeros((), device=logits.device)
        g_int = grades.long()
        for g in range(4):
            mask = g_int == g
            if not bool(mask.any()):
                continue
            z = logits[mask]
            lo, hi = self._anchor_lo_logit[g], self._anchor_hi_logit[g]
            if lo is not None:
                loss = loss + F.softplus(beta * (lo - z)).sum() / beta
            if hi is not None:
                loss = loss + F.softplus(beta * (z - hi)).sum() / beta
        return loss / logits.numel()

    def _listmle_one_group(self, logits: torch.Tensor, grades: torch.Tensor, fine_ranks: torch.Tensor) -> torch.Tensor:
        z = logits / self.tau_listmle
        idx = torch.argsort(fine_ranks, stable=True)
        idx2 = torch.argsort(grades[idx], descending=True, stable=True)
        z_sorted = z[idx[idx2]]
        suffix_lse = torch.flip(torch.logcumsumexp(torch.flip(z_sorted, dims=[0]), dim=0), dims=[0])
        return -(z_sorted - suffix_lse).mean()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        grades = inputs.pop("grades").to(dtype=torch.float32)
        fine_ranks = inputs.pop("fine_ranks").to(dtype=torch.float32)
        query_group_ids = inputs.pop("query_group_ids").to(dtype=torch.long)

        try:
            outputs = model(**inputs, logits_to_keep=1)
        except TypeError:
            outputs = model(**inputs)
        last_logits = outputs.logits[:, -1, :]
        device = last_logits.device

        grades = grades.to(device)
        fine_ranks = fine_ranks.to(device)
        query_group_ids = query_group_ids.to(device)

        score = last_logits[:, self.yes_token_id] - last_logits[:, self.no_token_id]

        loss_anchor = (
            self._anchor_loss(score, grades)
            if self.lambda_anchor > 0.0
            else torch.zeros((), device=device)
        )

        loss_listmle = torch.zeros((), device=device)
        if self.lambda_listmle > 0.0:
            n_groups = 0
            for gid in torch.unique(query_group_ids).tolist():
                m = query_group_ids == gid
                if int(m.sum()) < 2:
                    continue
                loss_listmle = loss_listmle + self._listmle_one_group(score[m], grades[m], fine_ranks[m])
                n_groups += 1
            if n_groups > 0:
                loss_listmle = loss_listmle / n_groups

        loss = self.lambda_listmle * loss_listmle + self.lambda_anchor * loss_anchor
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        with torch.no_grad():
            loss = self.compute_loss(model, dict(inputs))
        return (loss.detach(), None, None)


@dataclass
class ModelArguments:
    model_name_or_path: str = field(metadata={"help": "Pretrained model path or HuggingFace repo ID."})
    attn_implementation: str = field(default="flash_attention_2")


@dataclass
class DataArguments:
    rank_list_jsonl: str = field(metadata={"help": "Path to listwise rank_list JSONL."})
    list_size: int = field(default=8, metadata={"help": "Candidates per query group in a training batch."})
    eval_ratio: float = field(default=0.0, metadata={"help": "Fraction of query groups held out for eval (0 disables)."})
    instruction: str = field(default=DEFAULT_INSTRUCTION)
    require_video: bool = field(default=False)
    max_length: int = field(default=MAX_LENGTH)
    fps: float = field(default=FPS)
    max_frames: int = field(default=MAX_FRAMES)
    min_pixels: int = field(default=MIN_PIXELS)
    max_pixels: int = field(default=MAX_PIXELS)


@dataclass
class LoraArguments:
    use_lora: bool = field(default=True)
    lora_r: int = field(default=16)
    lora_alpha: int = field(default=32)
    lora_dropout: float = field(default=0.05)
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )
    merge_and_save: bool = field(default=False)


@dataclass
class RerankerTrainingArguments(TrainingArguments):
    lambda_listmle: float = field(default=1.0)
    lambda_anchor: float = field(default=1.0)
    tau_listmle: float = field(default=1.0)
    anchor_boundaries: str = field(default="0.4,0.6,0.8")
    anchor_beta: float = field(default=1.0)

    output_dir: str = field(default="outputs/bandrank")
    num_train_epochs: float = field(default=2.0)
    per_device_train_batch_size: int = field(default=8)
    per_device_eval_batch_size: int = field(default=8)
    gradient_accumulation_steps: int = field(default=4)
    learning_rate: float = field(default=1e-5)
    warmup_ratio: float = field(default=0.03)
    lr_scheduler_type: str = field(default="cosine")
    weight_decay: float = field(default=0.0)
    max_grad_norm: float = field(default=1.0)
    bf16: bool = field(default=True)
    logging_steps: int = field(default=10)
    save_strategy: str = field(default="epoch")
    save_total_limit: int = field(default=3)
    dataloader_num_workers: int = field(default=4)
    dataloader_pin_memory: bool = field(default=True)
    remove_unused_columns: bool = field(default=False)
    ddp_find_unused_parameters: bool = field(default=False)
    gradient_checkpointing: bool = field(default=True)
    gradient_checkpointing_kwargs: Optional[dict] = field(default=None)
    report_to: str = field(default="tensorboard")


def _load_vl_backbone(model_path: str, dtype: torch.dtype, attn_implementation: str):
    try:
        return Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=dtype,
            attn_implementation=attn_implementation,
        )
    except Exception as e:
        if attn_implementation == "flash_attention_2":
            logger.warning("flash_attention_2 unavailable (%s); falling back to sdpa", e)
            return Qwen3VLForConditionalGeneration.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=dtype,
                attn_implementation="sdpa",
            )
        raise


def load_vl_model(model_path: str, dtype: torch.dtype, attn_implementation: str):
    adapter_cfg_path = os.path.join(model_path, "adapter_config.json")
    if os.path.isfile(adapter_cfg_path):
        with open(adapter_cfg_path, encoding="utf-8") as f:
            base_path = json.load(f).get("base_model_name_or_path")
        if not base_path:
            raise ValueError(f"Missing base_model_name_or_path in {adapter_cfg_path}")
        base_model = _load_vl_backbone(base_path, dtype, attn_implementation)
        return PeftModel.from_pretrained(base_model, model_path).merge_and_unload()
    return _load_vl_backbone(model_path, dtype, attn_implementation)


def patch_dataloaders(trainer: Trainer, train_sampler: Sampler, eval_sampler: Optional[Sampler], collator, training_args):
    trainer._train_batch_sampler = train_sampler

    def get_train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_sampler=train_sampler,
            collate_fn=collator,
            num_workers=training_args.dataloader_num_workers,
            pin_memory=training_args.dataloader_pin_memory,
        )

    trainer.get_train_dataloader = types.MethodType(get_train_dataloader, trainer)

    if eval_sampler is not None:
        def get_eval_dataloader(self, eval_dataset=None):
            ds = eval_dataset if eval_dataset is not None else self.eval_dataset
            return DataLoader(
                ds,
                batch_sampler=eval_sampler,
                collate_fn=collator,
                num_workers=training_args.dataloader_num_workers,
                pin_memory=training_args.dataloader_pin_memory,
            )

        trainer.get_eval_dataloader = types.MethodType(get_eval_dataloader, trainer)


def run_training_loop(trainer: BandRankTrainer, processor, lora_args: LoraArguments, training_args: RerankerTrainingArguments):
    last_ckpt = get_last_checkpoint(training_args.output_dir)
    if last_ckpt:
        logger.info("Resuming from checkpoint: %s", last_ckpt)
    trainer.train(resume_from_checkpoint=last_ckpt)

    if trainer.eval_dataset is not None:
        metrics = trainer.evaluate()
        if trainer.is_world_process_zero():
            with open(os.path.join(training_args.output_dir, "eval_metrics.json"), "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)

    final_dir = os.path.join(training_args.output_dir, "final")
    trainer.save_model(final_dir)
    if trainer.is_world_process_zero():
        processor.save_pretrained(final_dir)

    if lora_args.use_lora and lora_args.merge_and_save and trainer.is_world_process_zero():
        merged_dir = os.path.join(training_args.output_dir, "merged")
        logger.info("Merging LoRA adapter into base weights -> %s", merged_dir)
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(merged_dir, safe_serialization=True)
        processor.save_pretrained(merged_dir)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, LoraArguments, RerankerTrainingArguments))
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
        require_video=data_args.require_video,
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

    processor = AutoProcessor.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    model_dtype = torch.bfloat16 if training_args.bf16 else torch.float32
    model = load_vl_model(model_args.model_name_or_path, model_dtype, model_args.attn_implementation)
    model.config.use_cache = False

    vocab = processor.tokenizer.get_vocab()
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

    formatter = RerankerFormatter(
        fps=data_args.fps,
        max_frames=data_args.max_frames,
        min_pixels=data_args.min_pixels,
        max_pixels=data_args.max_pixels,
        default_instruction=data_args.instruction,
    )
    collator = RerankerCollator(processor, formatter, max_length=data_args.max_length)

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
    run_training_loop(trainer, processor, lora_args, training_args)


if __name__ == "__main__":
    main()
