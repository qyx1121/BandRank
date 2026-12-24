<p align="center">
  <h1 align="center">BandRank: Interval-Anchored ListMLE for Threshold-Transferable Pointwise Reranking</h1>
  <p align="center">
    <a href="">Yixin Qin</a>,
    <a href="">Shi-Zhe Chen</a>,
    <a href="">Zhiqi Yu</a>,
    <a href="">Siyuan Cheng</a>,
    <a href="">Jinwen Luo</a>,
    <a href="">Zheng Wei</a>
  </p>
  <p align="center">
    <a href="https://arxiv.org/abs/2612.36574v1">
      <img src="https://img.shields.io/badge/Paper-PDF-red?style=flat&logo=arXiv&logoColor=red" alt="Paper PDF">
    </a>
    <a href="https://huggingface.co/yixin1121/BandRank-8B" target="_blank" rel="noopener noreferrer">
      <img alt="HF Model: BandRank-8B" src="https://img.shields.io/badge/%F0%9F%A4%97%20_Model-BandRank_8B-ffc107?color=ffc107&logoColor=white" height="20" />
    </a>
    <a href="https://huggingface.co/datasets/yixin1121/BandRank_Data" target="_blank" rel="noopener noreferrer">
      <img alt="HF Data: BandRank_Data" src="https://img.shields.io/badge/%F0%9F%A4%97%20_Data-BandRank_Data-ffc107?color=ffc107&logoColor=white" height="20" />
    </a>
  </p>
</p>

BandRank couples Plackett–Luce ListMLE with a query-shared softplus band anchor to train pointwise rerankers with cross-query transferable thresholds.

## Setup

```bash
pip install -r requirements.txt
```

## Training & Evaluation

### MultiVENT 2.0

`data/` provides the training rank lists (`data/rank_list.jsonl`) and test pools. Download videos from [MultiVENT 2.0](https://huggingface.co/datasets/MultiVENT/MultiVENT-2.0) into `data/multivent_2_train_videos/` and `data/multivent_2_test_videos/`.

```bash
bash train/run_train.sh
bash rerank/run_rerank.sh  # or use released weights: RERANKER_MODEL=yixin1121/BandRank-8B bash rerank/run_rerank.sh
bash eval/run_eval.sh
```

### MMDocIR

`data/mmdocir/` provides the first-stage top-20 test pools. Obtain training lists from [BandRank_Data](https://huggingface.co/datasets/yixin1121/BandRank_Data) and `MMDocIR_pages.parquet` from [MMDocIR](https://huggingface.co/datasets/MMDocIR/MMDocIR).

```bash
RANK_LIST=/path/to/rank_list_mmdocir_train.jsonl bash train/run_train_mmdocir.sh
PAGES_PARQUET=/path/to/MMDocIR_pages.parquet bash rerank/run_rerank_mmdocir.sh
bash eval/run_eval_mmdocir.sh
```

### TREC DL19/20

`data/trec/` provides test queries, qrels, and BM25 top-100 pools. Obtain training lists from [BandRank_Data](https://huggingface.co/datasets/yixin1121/BandRank_Data) and MS MARCO `collection.tsv` via [Pyserini](https://github.com/castorini/pyserini).

```bash
RANK_LIST=/path/to/rank_list_trec_train.jsonl bash train/run_train_txt.sh
COLLECTION=/path/to/collection.tsv bash rerank/run_rerank_trec.sh
bash eval/run_eval_trec.sh
```

## Data Generation

Two-stage VLM annotation (coarse tiering + 5-permutation LCS intra-tier ranking) with `Qwen/Qwen3.6-27B` served via vLLM:

```bash
python data_gen/annotate.py coarse    --benchmark multivent --candidates candidates.jsonl --output coarse.jsonl
python data_gen/annotate.py finegrain --benchmark multivent --candidates candidates.jsonl --coarse coarse.jsonl --output finegrain.jsonl
python data_gen/build_ranklist.py     --candidates candidates.jsonl --coarse coarse.jsonl --finegrain finegrain.jsonl --output rank_list.jsonl
```

## Citation

```bibtex
@article{qin2026bandrank,
  title   = {BandRank: Interval-Anchored ListMLE for Threshold-Transferable Pointwise Reranking},
  author  = {Qin, Yixin and Chen, Shi-Zhe and Yu, Zhiqi and Cheng, Siyuan and Luo, Jinwen and Wei, Zheng},
  journal = {arXiv preprint arXiv:2612.36574},
  year    = {2026}
}
```
