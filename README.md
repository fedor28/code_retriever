# code_retriever

Training and evaluation models for code retrieval task.

Trained checkpoints are published separately on [Hugging Face](https://huggingface.co/fyaronskiy).

## Project Organization

```
├── LICENSE            <- Open-source license
├── Makefile           <- Convenience commands like `make requirements` or `make lint`
├── README.md          <- Project overview
├── logs/              <- TensorBoard logs from training runs
│
├── models/            <- Local directory for downloaded or trained checkpoints (gitignored)
│
├── notebooks/         <- Jupyter notebooks for data prep, training, and evaluation
│   └── accelerate_logs/
│
├── reports/           <- Generated analysis and benchmark outputs
│   └── bencmarks_results/   <- MTEB / RTEB / CodeRAG benchmark results
│
├── pyproject.toml     <- Project metadata and tool configuration
├── requirements.txt   <- Python dependencies
│
└── train/             <- Training scripts
    ├── train.py               <- Main SentenceTransformer training script
    ├── train.sh
    ├── train_accelerate.sh
    └── train_accelerate_1.sh
```
