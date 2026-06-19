#!/usr/bin/env python3

import os
import argparse
import gc
import torch
import datasets
from datasets import load_dataset, load_from_disk
from collections import Counter
from typing import List

from transformers import logging
from transformers.trainer_utils import get_last_checkpoint

from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.evaluation import (
    InformationRetrievalEvaluator,
    SequentialEvaluator
)
from sentence_transformers.losses import (
    MultipleNegativesRankingLoss,
    CachedMultipleNegativesRankingLoss,
    CoSENTLoss,
    MatryoshkaLoss
)
from sentence_transformers.training_args import BatchSamplers

logging.set_verbosity_info()
os.environ["TRANSFORMERS_VERBOSITY"] = "info"

RANDOM_SEED = 28

rank = int(os.environ.get("RANK", 0))
is_main_process = rank == 0


def reset_memory():
    gc.collect()
    torch.cuda.empty_cache()


# -----------------------
# Dataset utils
# -----------------------
def train_val_test_split(
    ds: datasets.Dataset,
    val_size,
    test_size,
    shuffle=False
) -> List[datasets.Dataset]:

    ds_train_test = ds.train_test_split(
        test_size=val_size,
        shuffle=shuffle,
        seed=RANDOM_SEED
    )
    ds_val = ds_train_test["test"]
    ds_remaining = ds_train_test["train"]

    test_ratio = test_size / len(ds_remaining)

    ds_train_test2 = ds_remaining.train_test_split(
        test_size=test_ratio,
        shuffle=shuffle,
        seed=RANDOM_SEED
    )
    return ds_train_test2["train"], ds_val, ds_train_test2["test"]


def convert_corn_dataset(dataset: datasets.Dataset, num_negatives: int = 16):
    dataset = dataset.select_columns(
        ["query", "ru_query", "document", "negatives"]
    )
    dataset = dataset.rename_column("query", "en_query")

    def get_lengths(batch):
        return {"lengths": [len(x) for x in batch["negatives"]]}

    dataset = dataset.map(get_lengths, batched=True, num_proc=16)
    dataset = dataset.filter(
        lambda x: x["lengths"] >= num_negatives,
        num_proc=16
    )

    def cut_negatives(example):
        example["negatives"] = example["negatives"][:num_negatives]
        return example

    dataset = dataset.map(cut_negatives, num_proc=16)

    def expand_negatives(example):
        for i, neg in enumerate(example["negatives"]):
            example[f"negative_{i}"] = neg
        return example

    dataset = dataset.map(
        expand_negatives,
        num_proc=16,
        remove_columns=["negatives", "lengths"]
    )
    return dataset


def add_label(example):
    example["label"] = 1.0
    return example


# -----------------------
# Evaluator utils
# -----------------------
def create_evaluator(dataset_val, query_col, doc_col):
    dataset_val = dataset_val.select_columns([query_col, doc_col])

    def add_id(example, idx):
        example["id"] = str(idx)
        return example

    dataset_val = dataset_val.map(add_id, with_indices=True)

    queries = dict(zip(dataset_val["id"], dataset_val[query_col]))
    corpus = dict(zip(dataset_val["id"], dataset_val[doc_col]))
    relevant_docs = {k: {k} for k in queries}

    return InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        batch_size=16,
        show_progress_bar=True,
    )


# -----------------------
# MAIN
# -----------------------
def main(batch_size):
    # =====================
    # Hyperparameters
    # =====================
    
    #batch_size = 32
    per_device_train_batch_size = 1
    gradient_accumulation_steps = batch_size // per_device_train_batch_size

    learning_rate = 2e-5
    num_train_epochs = 2

    #run_name = f"RuModernBERT-base_bs{batch_size}_lr_{learning_rate}_DDP"
    run_name = f"RuModernBERT-base_bs32_lr_{learning_rate}_DDP"

    model_dir = f"../models/{run_name}"
    log_dir = f"../logs/{run_name}"

    do_resume_train = True # если True, продолжаем тренировку с чекпоинта
        # Параметры для управления возобновлением тренировки с чекпоинта
    resume_checkpoint = None  # Укажите путь к чекпоинту или None для автоопределения
    auto_resume = True       # Автоматически искать последний чекпоинт

    resume_from_checkpoint = None

    if do_resume_train:
        # Определяем чекпоинт для возобновления
        if resume_checkpoint is not None:
            if os.path.exists(resume_checkpoint):
                resume_from_checkpoint = resume_checkpoint
            else:
                raise ValueError(f"Checkpoint path {resume_checkpoint} does not exist")
        elif auto_resume:
            last_checkpoint = get_last_checkpoint(model_dir)
            if last_checkpoint is not None:
                resume_from_checkpoint = last_checkpoint
    print(f'resume_from_checkpoint = {resume_from_checkpoint}')
    pretrain_model_name = "deepvk/RuModernBERT-base"
    if resume_from_checkpoint:
        model = SentenceTransformer(resume_from_checkpoint)
    else:
        model = SentenceTransformer(pretrain_model_name)

    #if do_resume_train:
    #    resume_from_checkpoint = get_last_checkpoint(model_dir)

    # =====================
    # Model
    # =====================
    '''model = SentenceTransformer(
        "deepvk/RuModernBERT-base",
        cache_folder="/home/raid_storage/hf_cache",
    )'''

    # =====================
    # Cornstack
    # =====================
    ds_corn = load_from_disk(
        "/home/raid_storage/datasets/cornstack-python-v1_translated_merged"
    )

    ds_corn_train, ds_corn_val, _ = train_val_test_split(
        ds_corn, val_size=30_000, test_size=100_000
    )

    ds_corn_train = convert_corn_dataset(ds_corn_train)
    ds_corn_val = convert_corn_dataset(ds_corn_val)

    ds_corn_train_pairs = (
        ds_corn_train.select_columns(["en_query", "ru_query"])
        .map(add_label, num_proc=16)
    )
    ds_corn_train = ds_corn_train.remove_columns("en_query")

    # =====================
    # CodeSearchNet
    # =====================
    ds_cds = load_dataset(
        "y/code_search_net_ru_en",
        cache_dir="/home/raid_storage/datasets"
    )
    ds_cds = ds_cds.select_columns(['func_documentation_string','ru_func_documentation_string', 'func_code_string'])
    ds_cds = ds_cds.rename_column("func_documentation_string", 'en_func_documentation_string')

    ds_cds_train = ds_cds["train"]
    ds_cds_val = ds_cds["validataion"].select(range(30_000))

    ds_cds_train_pairs = (
        ds_cds_train
        .select_columns(["en_func_documentation_string", "ru_func_documentation_string"])
        .map(add_label, num_proc=16)
    )

    ds_cds_train = ds_cds_train.select_columns(
        ["ru_func_documentation_string", "func_code_string"]
    )

    ds_cds_val_ru = ds_cds_val.select_columns(
        ["ru_func_documentation_string", "func_code_string"]
    )
    ds_cds_val_en = ds_cds_val.select_columns(
        ["en_func_documentation_string", "func_code_string"]
    )

    # =====================
    # Solyanka
    # =====================
    ds_solyanka = load_dataset(
        "ai-forever/solyanka",
        "stackoverflow_qa",
        cache_dir="/home/raid_storage/datasets"
    )

    ds_solyanka_train, ds_solyanka_val, _ = train_val_test_split(
        ds_solyanka["train"], val_size=5_000, test_size=10_000
    )

    # =====================
    # Train / Eval dicts
    # =====================
    train_dataset = {
        "cornstack_python": ds_corn_train,
        "cornstack_python_pairs": ds_corn_train_pairs.select(
            range(len(ds_corn_train_pairs) // 2)
        ),
        "codesearchnet": ds_cds_train,
        "codesearchnet_pairs": ds_cds_train_pairs.select(
            range(len(ds_cds_train_pairs) // 2)
        ),
        "solyanka_qa": ds_solyanka_train,
    }
    print('ds_corn_train[0]: ', ds_corn_train[0])
    print('ds_corn_train_pairs[0]: ', ds_corn_train_pairs[0])
    print('ds_cds_train[0]: ', ds_cds_train[0])
    print('ds_cds_train_pairs[0]: ', ds_cds_train_pairs[0])
    print('ds_solyanka_train[0]: ', ds_solyanka_train[0])

    eval_dataset = {
        "codesearchnet": ds_cds_val_ru,
        "codesearchnet_en": ds_cds_val_en,
        "solyanka_qa": ds_solyanka_val,
    }
    print('ds_cds_val_ru[0]: ', ds_cds_val_ru[0])
    print('ds_cds_val_en[0]: ', ds_cds_val_en[0])
    # =====================
    # Losses
    # =====================
    mnrl = CachedMultipleNegativesRankingLoss(model)
    mt_mnrl = MatryoshkaLoss(model, mnrl, [768, 512, 256, 128, 64])

    cos = CoSENTLoss(model)
    mt_cos = MatryoshkaLoss(model, cos, [768, 512, 256, 128, 64])

    losses = {
        "cornstack_python": mt_mnrl,
        "cornstack_python_pairs": mt_cos,
        "codesearchnet": mt_mnrl,
        "codesearchnet_en": mt_mnrl,
        "codesearchnet_pairs": mt_cos,
        "solyanka_qa": mt_mnrl,
    }

    # =====================
    # Evaluators (2 шт)
    # =====================
    cds_ru_eval = create_evaluator(
        ds_cds_val_ru,
        "ru_func_documentation_string",
        "func_code_string",
    )

    cds_en_eval = create_evaluator(
        ds_cds_val_en,
        "en_func_documentation_string",
        "func_code_string",
    )

    seq_evaluator = SequentialEvaluator(
        [cds_ru_eval, cds_en_eval],
        main_score_function=lambda scores: sum(scores) / len(scores),
    )

    # =====================
    # Training args (DDP)
    # =====================
    args = SentenceTransformerTrainingArguments(
        output_dir=model_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=gradient_accumulation_steps,
        dataloader_drop_last=True,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        fp16=True,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="steps" if is_main_process else 'no',
        eval_steps=500,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        logging_steps=100,
        logging_dir=log_dir,
        report_to="tensorboard",
        resume_from_checkpoint=resume_from_checkpoint,

        # ВАЖНО ДЛЯ DDP
        ddp_find_unused_parameters=False,
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if is_main_process else None,
        loss=losses,
        evaluator=seq_evaluator if is_main_process else None,
    )


    #print("Starting training")
    #trainer.train()
    if do_resume_train:
        print(f"Resuming from: {resume_from_checkpoint}")
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    else:
        print("Starting new training")
        trainer.train()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size для 1ой карты. Общий batch size, использующийся в оптимизации равен \
                                                                    Batch size * num_cards")
    args = parser.parse_args()
    batch_size = args.batch_size
    main(batch_size = batch_size)
