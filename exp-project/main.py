from datasets import load_dataset, concatenate_datasets, Dataset
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from matplotlib import pyplot as plt
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.training_args import BatchSamplers
from sentence_transformers.losses import BatchAllTripletLoss
import optuna
import tempfile
import os
import torch
from transformers import EarlyStoppingCallback, TrainerCallback
import wandb


def load_split_ds(name, val_size):
    ds = load_dataset(name, "default")
    train_ds, test_ds = ds["train"], ds["test"]
    train_data, val_data = train_test_split(train_ds.to_pandas(), test_size=val_size, random_state=42, stratify=train_ds.to_pandas()['label'])
    train_dataset = Dataset.from_dict(train_data)
    val_dataset = Dataset.from_dict(val_data)
    return train_dataset, val_dataset, test_ds

def acc(base_model, train_dataset, test_dataset, s):
    embeddings_train = base_model.encode(train_dataset['utterance'])
    embeddings_test = base_model.encode(test_dataset['utterance'])
    y_true, y_train = test_dataset['label'], train_dataset['label']
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(embeddings_train, y_train)
    y_pred = knn.predict(embeddings_test)
    print("Before train, KNN ", sum(y_pred==y_true) / len(y_pred))

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(embeddings_train)
    X_test_scaled = scaler.transform(embeddings_test)
    classif = LogisticRegressionCV(cv=3)
    
    classif.fit(X_train_scaled, y_train)
    preds = classif.predict(X_test_scaled)
    print(s + " train, LogReg ", sum(preds==y_true) / len(preds))
    return sum(y_pred==y_true) / len(y_pred), sum(preds==y_true) / len(preds)

def tsne(model, dataset):
    Tsne = TSNE(n_components=2)
    embeddings_train = model.encode(dataset['utterance'])
    emb_2d = Tsne.fit_transform(embeddings_train)

    plt.scatter(emb_2d[:, 0], emb_2d[:, 1], c=dataset['label'], alpha=0.5)
    plt.title('t-SNE визуализация эмбеддингов')
    plt.grid(True)
    plt.show()

def objective_wrapper(device, train_dataset, val_dataset):
    def objective(trial):
        base_model = SentenceTransformer("intfloat/multilingual-e5-small", device=device)
        wandb.init(
            project="exp-autoint",
            name=f"trial-{trial.number}",
            config={
                "trial_number": trial.number,
                "model_name": "intfloat/multilingual-e5-small",
                "dataset": "DeepPavlov/minds14"
            },
            reinit=True
        )
        batch_size = trial.suggest_categorical('batch_size', [8, 32, 64, 128])
        learning_rate = trial.suggest_float('learning_rate', 2e-5, 2e-3, log=True)
        warmup_ratio = trial.suggest_float('warmup_ratio', 0.0, 0.4)
        margin = trial.suggest_float('margin', 0.0, 1.0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            args = SentenceTransformerTrainingArguments(
                save_strategy="epoch",
                save_total_limit=1,
                output_dir=tmp_dir,
                num_train_epochs=5,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
                learning_rate=learning_rate,
                warmup_ratio=warmup_ratio,
                fp16=False,
                bf16=False,
                batch_sampler=BatchSamplers.NO_DUPLICATES,
                metric_for_best_model="eval_loss",
                load_best_model_at_end=True,
                eval_strategy="epoch",
                greater_is_better=False,
                logging_strategy="epoch",
                report_to="wandb",
            )
        callbacks: list[TrainerCallback] = [
            EarlyStoppingCallback(
                early_stopping_patience=True,
                early_stopping_threshold=0.02,
            )
        ]
        loss = BatchAllTripletLoss(model=base_model, margin=margin)
        trainer = SentenceTransformerTrainer(
            model=base_model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            loss=loss,
            callbacks=callbacks,
        )

        train_results = trainer.train()
        eval_results = trainer.evaluate()
        trial_params = {
            "trial_number": trial.number,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "warmup_ratio": warmup_ratio,
            "margin": margin
        }
        wandb.log(trial_params)
        return eval_results['eval_loss']
    return objective


def best_model(device, train_dataset, val_dataset, test_dataset, best_params):
    model = SentenceTransformer("intfloat/multilingual-e5-small", device=device)
    with tempfile.TemporaryDirectory() as tmp_dir:
        args = SentenceTransformerTrainingArguments(
            save_strategy="no",
            output_dir=tmp_dir,
            num_train_epochs=5,
            per_device_train_batch_size=best_params['batch_size'],
            per_device_eval_batch_size=best_params['batch_size'],
            learning_rate=best_params['learning_rate'],
            warmup_ratio=best_params['warmup_ratio'],
            fp16=False,
            bf16=False,
            batch_sampler=BatchSamplers.NO_DUPLICATES,
            metric_for_best_model="eval_loss",
            load_best_model_at_end=True,
            eval_strategy="epoch",
            greater_is_better=False,
        )
        loss = BatchAllTripletLoss(model=best_model, margin=best_params['margin'])
        trainer = SentenceTransformerTrainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            loss=loss,
            callbacks=[
                EarlyStoppingCallback(
                    early_stopping_patience=True,
                    early_stopping_threshold=0.02,
                )
            ],
        )

        trainer.train()
    acc(model, train_dataset, test_dataset, "After")

def main():
    device = torch.device("cuda")
    train_dataset, val_dataset, test_dataset = load_split_ds("DeepPavlov/minds14", 0.2)
    base_model = SentenceTransformer("intfloat/multilingual-e5-small", device=device)
    knn_acc, logreg_acc = acc(base_model, concatenate_datasets([train_dataset, val_dataset]), test_dataset, "before")

    tsne(base_model, concatenate_datasets([train_dataset, val_dataset, test_dataset]))

    objective_func = objective_wrapper(device, train_dataset, val_dataset)
    study = optuna.create_study(direction='minimize')
    study.optimize(objective_func, n_trials=3)
    print(study.best_trial.value, study.best_trial.params)
    best_model(device, train_dataset, val_dataset, test_dataset, study.best_trial.params)
    wandb.finish()


if __name__ == "__main__":
    main()
