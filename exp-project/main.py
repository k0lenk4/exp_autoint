from datasets import load_dataset, concatenate_datasets
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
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


def load_ds(name):
    ds = load_dataset(name, "default")
    return ds["train"], ds["test"]


def acc(base_model, train_dataset, test_dataset):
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
    print("Before train, LogReg ", sum(preds==y_true) / len(preds))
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
            reinit=True  # Важно для множественных trials
        )
        batch_size = trial.suggest_categorical('batch_size', [8, 32, 64, 128])
        learning_rate = trial.suggest_float('learning_rate', 2e-5, 2e-3, log=True)
        warmup_ratio = trial.suggest_float('warmup_ratio', 0.0, 0.5)
        margin = trial.suggest_float('margin', 0.0, 1.0)
        trial_params = {
            "trial_number": trial.number,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "warmup_ratio": warmup_ratio,
            "margin": margin
        }
        wandb.log(trial_params)

        with tempfile.TemporaryDirectory() as tmp_dir:
            args = SentenceTransformerTrainingArguments(
                save_strategy="epoch",
                save_total_limit=1,
                output_dir=tmp_dir,
                num_train_epochs=3,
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
        print(train_results, eval_results)

        return eval_results['eval_loss']
    return objective

def main():
    device = torch.device("cuda")
    train_dataset, test_dataset = load_ds("DeepPavlov/minds14")
    base_model = SentenceTransformer("intfloat/multilingual-e5-small", device=device)
    knn_acc, logreg_acc = acc(base_model, train_dataset, test_dataset)
    wandb.log({
        "initial_knn_accuracy": knn_acc,
        "initial_logreg_accuracy": logreg_acc
    })
    tsne(base_model, concatenate_datasets([train_dataset, test_dataset]))
    # wandb_callback = wandb.WeightsAndBiasesCallback(
    #     metric_name="eval_loss",
    #     wandb_kwargs={"project": "exp-autoint"}
    # )
    objective_func = objective_wrapper(device, train_dataset, test_dataset)
    study = optuna.create_study(direction='maximize')
    study.optimize(objective_func, n_trials=100)
    wandb.log({
        "best_trial_value": study.best_trial.value,
        "best_params": study.best_trial.params
    })
    wandb.finish()


if __name__ == "__main__":
    main()
