import argparse
import os
import time
from datetime import datetime
from pathlib import Path

import lightning
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import torch
import tsimcne
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from tsimcne.losses import infonce

from trace_neuro.datasets import NeuroDataModule
from trace_neuro.models import TimeSeriesMLP, TimeSeriesProjectionHead
from trace_neuro import knn_accuracy, ari_score
from trace_neuro.data_loaders import (
    load_data_sc,
    load_data_toy,
    load_data_allen,
    load_data_hcptrt,
    load_data_hcptrt_restingstate,
    load_data_hcptrt_task,
)

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m", "--model_name", type=str, default="TimeSeriesMLP"
    )
    parser.add_argument(
        "-ds",
        "--dataset_name",
        type=str,
        default="sc",  # "bc",
        help="Name of the data set.",
    )
    parser.add_argument(
        "-r",
        "--run",
        type=int,
        help="Seed for random number generator.",
        default=42,
    )
    parser.add_argument(
        "-e", "--epochs", default=200, type=int, help="Number of epochs."
    )
    parser.add_argument(
        "-b", "--batch_size", default=1024, type=int, help="Batch size."
    )
    parser.add_argument(
        "-lr",
        "--learning_rate",
        type=lambda x: None if x.lower() == 'none' else float(x),
        default=None,
        help="Learning rate (float or None).",
    )
    parser.add_argument(
        "-opt",
        "--optimizer",
        type=str,
        choices=['sgd', 'adam', 'adamw'],
        default='sgd',
        help="Optimizer type.",
    )
    parser.add_argument(
        "-met",
        "--metric",
        type=str,
        choices=['euclidean', 'cosine', 'gauss'],
        default='euclidean',
        help="Optimizer type.",
    )
    parser.add_argument(
        "-d",
        "--dir",
        type=Path,
        default="",
        help="Directory to save results."
    )
    parser.add_argument(
        "-pd",
        "--path_to_data",
        type=Path,
        default="",
        help="Path do the data file."
    )
    parser.add_argument(
        "-pl",
        "--path_to_labels",
        type=Path,
        default="",
        help="Path do the labels."
    )
    parser.add_argument(
        "-pa",
        "--path_to_augmented_data",
        type=Path,
        default="",
        help="Path do the pre-computed augmented data."
    )
    parser.add_argument(
        "-o",
        "--output_dim",
        type=int,
        help="Dimensions of final layer.",
        default=2,
    )
    parser.add_argument(
        "-tpp",
        "--n_trials_pp",
        type=int,
        nargs='+',  # Accept one or more integers
        default=[7, 5],
        help="Number of trials per pair to average over. Provide one or two integers (e.g., '7 5')."
    )
    parser.add_argument(
        "-sub",
        "--subject",
        type=str,
        default="sub-01",
        help="Subject for the hcptrt data.",
    )
    parser.add_argument(
        "-task",
        "--task",
        type=str,
        default="none",
        help="Specify task for the hcptrt data.",
    )
    parser.add_argument(
        "-a",
        "--augmentations",
        action="store_true",
        help="Use common data augmentations instead of partial means.",
    )
    parser.add_argument(
        "-fb",
        "--flatten_bar",
        action="store_true",
        help="Flatten responses 8 directions or use mean across directions.",
    )
    parser.add_argument(
        "-dev",
        "--device",
        type=str,
        default="cuda",
        help="Device used for computing positive pairs, either 'cpu' or 'cuda'.",
    )
    args = parser.parse_args()
    dataset_name = args.dataset_name

    # Set parameters
    model_name = str(args.model_name)
    torch.manual_seed(args.run)
    num_workers = 32
    if args.learning_rate is None:
        lr = 'auto_batch' # lr = 0.03 * batch_size / 256
    else:
        lr = args.learning_rate
    if len(args.n_trials_pp) == 1:
        formatted_n_trials_pp = f"{args.n_trials_pp[0]}"
    else:
        formatted_n_trials_pp = f"{args.n_trials_pp[0]}_{args.n_trials_pp[1]}"

    current_datetime = datetime.now()
    datetime_string = current_datetime.strftime("%Y%m%d_%H%M%S")
    file_name = (
        f"{datetime_string}"
        f"_{args.subject}"
        f"_embd_{model_name}"
        f"_dataset{dataset_name}"
        f"_epochs{args.epochs}"
        f"_lr{lr}"
        f"_batchsize{args.batch_size}"
        f"_outputdim{args.output_dim}"
        f"_seed{args.run}"
        f"_ntrialpp{formatted_n_trials_pp}"
        #f"_flattenbar{str(args.flatten_bar)}"
        f"_dataug{args.augmentations}"
        #f"_device{args.device}"
    )
    print(f"Directory: {args.dir}")
    print(f"File name: {file_name}")
    plots_dir = args.dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    models_dir = args.dir
    models_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    if dataset_name == "sc":
        data_chirp, data_bar, labels, type_names = load_data_sc(flatten_bar=args.flatten_bar)
        data = [data_chirp, data_bar]
        if args.augmentations:
            if args.flatten_bar:
                noise_samples = np.load(
                    "/gpfs01/berens/data/data/superior_colliculus/"
                    "noise_samples_flattenbarTrue.npy"
                )
            else:
                noise_samples = np.load(
                    "/gpfs01/berens/data/data/superior_colliculus/"
                    "noise_samples.npy"
                )
        else:
            noise_samples = None
    elif dataset_name == "bc":
        d1, labels, type_names = load_data_bc()
        data = [d1]
        if args.augmentations:
            noise_samples = np.load(
                "/gpfs01/berens/data/data/BC_Franke2017_simulated_trials/"
                "noise_samples_local_chirp.npy"
            )
        else:
            noise_samples = None
    elif dataset_name == "toy":
        d1, labels, type_names = load_data_toy(filename_data=args.path_to_data, filename_labels=args.path_to_labels)
        data = [d1]
        if args.augmentations:
            noise_samples = np.load(args.path_to_augmented_data)
        else:
            noise_samples = None
    elif dataset_name == "allen":
        data_flahses, data_gratings, labels, type_names = load_data_allen()
        data = [data_flahses, data_gratings]
        if args.augmentations:
            noise_samples = np.load(
                "/gpfs01/berens/data/data/Allen_neuropixels_visual_coding/flashes_drifting_gratings/"
                "noise_samples.npy"
            )
            print('Noise samples not available for Allen data.')
        else:
            noise_samples = None
    elif dataset_name == "hcptrt":
        (data_motor, data_gambling, data_wm, data_social, data_emotion, data_language, data_relational,
         labels, type_names) = load_data_hcptrt(subject=args.subject)
        data = [data_motor, data_gambling, data_wm, data_social, data_emotion, data_language, data_relational]
        if args.augmentations:
            print('Noise samples not available for hcptrt data.')
        else:
            noise_samples = None
    elif dataset_name == "hcptrt_restingstate":
        data_restingstate, labels, type_names = load_data_hcptrt_restingstate(subject=args.subject)
        data = [data_restingstate]
        if args.augmentations:
            print('Noise samples not available for hcptrt data.')
        else:
            noise_samples = None
    elif dataset_name == "hcptrt_task":
        data_task, labels, type_names = load_data_hcptrt_task(subject=args.subject, task=args.task)
        data = [data_task]
        if args.augmentations:
            print('Noise samples not available for hcptrt data.')
        else:
            noise_samples = None

    dm = NeuroDataModule(
        data,
        n_trials_pp=args.n_trials_pp,
        data_aug=args.augmentations,
        noise_samples=noise_samples,
        batch_size=(bs := args.batch_size),
        num_workers=num_workers,
        persistent_workers=True,
        drop_last=True,
        device=args.device
    )

    # Initialize model
    mod_neuro = tsimcne.PLtSimCNE(
        backbone=TimeSeriesMLP(
            input_features=sum(ds.shape[2] for ds in data),
            n_features=(bbdim := 128),
        ),
        backbone_dim=bbdim,
        projection_head=TimeSeriesProjectionHead(n_input=bbdim, n_output=args.output_dim),
        out_dim=args.output_dim,
        anneal_to_dim=args.output_dim,
        n_epochs=(n := args.epochs),
        batch_size=bs,
        warmup_epochs=0 if n < 99 else 10,
        loss=infonce.InfoNCET(dof=1),
        dof=1,
        eval_ann=False,
        lr=lr,
        optimizer_name=args.optimizer,
        metric=args.metric,
        temperature=0.5,

    )
    trainer = lightning.Trainer(
        max_epochs=n, check_val_every_n_epoch=20, log_every_n_steps=5
    )

    # Fit model
    start = time.time()
    trainer.fit(mod_neuro, datamodule=dm)
    train_time = time.time() - start
    mod_neuro.train_time = train_time
    print(f"Training time: {mod_neuro.train_time:.2f} sec")

    # Get embedding
    out = trainer.predict(mod_neuro, datamodule=dm)
    Z = torch.vstack([x[0] for x in out])
    print(f"Embedding shape: {Z.shape}")

    # Save embedding
    embd_filepath = os.path.join(models_dir, f"{file_name}.npy")
    np.save(embd_filepath, Z)

    # Evaluate embedding
    n_neighbors = 15
    mod_neuro.knn_acc = knn_accuracy(embedding=Z, labels=labels, n_neighbors=n_neighbors)
    mod_neuro.ari_score = ari_score(embedding=Z, true_labels=labels)

    # Save loss
    loss_df = pd.read_csv(os.path.join(mod_neuro.logger.log_dir, 'metrics.csv'))
    mod_neuro.loss_df = loss_df

    # Save model
    mod_neuro.rng = None
    model_filepath = os.path.join(models_dir, f"{file_name}.pth")
    torch.save(dict(model=mod_neuro, sd=mod_neuro.state_dict()), model_filepath)
    print(f"Model saved as: {model_filepath}")

    # Save metrics
    save_metrics = pd.DataFrame({
        'datetime_string': [datetime_string],
        'ARI': [mod_neuro.ari_score],
        'kNN_acc': [mod_neuro.knn_acc],
        'loss': [mod_neuro.loss_df.groupby('epoch')['loss'].mean().values[-1]],
        'train_time': [mod_neuro.train_time],
    })
    save_metrics.to_csv((f"{models_dir}/{datetime_string}_{args.dataset_name}"
                                                        f"_outputdim{args.output_dim}"
                                                        f"_ntrialpp{formatted_n_trials_pp}"
                                                        #f"_flattenbar{str(args.flatten_bar)}"
                                                        f"_seed{args.run}"
                                                        f"_dataug{args.augmentations}"
                                                        f"_batchsize{args.batch_size}"
                                                        f"_epochs{args.epochs}"
                                                        f"_lr{mod_neuro.lr}"
                                                        f"_{args.subject}"
                                                        f".csv"),
                        index=False)

    # Plot embedding
    style_file = Path.home() / "berenslab.mplstyle"
    if style_file.exists():
        plt.style.use(style_file)
    fig, ax = plt.subplots(figsize=(3, 3))
    cmap = ListedColormap(sns.husl_palette(np.unique(labels).shape[0]).as_hex())
    if Z.shape[1] == 2:
        ax.scatter(*Z.T, c=labels, cmap=cmap, alpha=1, s=2)
    elif Z.shape[1] > 2:
        # Apply PCA
        pca = sklearn.decomposition.PCA(n_components=2)
        X_pca = pca.fit_transform(Z)
        # Plot
        ax.scatter(*X_pca.T, c=labels, cmap=cmap, alpha=1, s=2)
    # Save figure
    print(Path(plots_dir) / f"{file_name}.png")
    fig.savefig(Path(plots_dir) / f"{file_name}.png")
    plt.close(fig)

    # Plot loss
    fig, ax = plt.subplots(1, 1, figsize=(5, 3))
    loss_by_epoch = mod_neuro.loss_df.groupby('epoch')['loss'].mean()
    loss_by_epoch_std = mod_neuro.loss_df.groupby('epoch')['loss'].std()
    ax.plot(loss_by_epoch.index, loss_by_epoch.values, 'k')
    ax.fill_between(loss_by_epoch.index,
                    loss_by_epoch.values - loss_by_epoch_std.values,
                    loss_by_epoch.values + loss_by_epoch_std.values,
                    facecolor='gray',
                    edgecolor='none',
                    alpha=0.5)
    ax.set_ylabel('Loss')
    ax.set_xlabel('Epochs')
    # Save figure
    print(Path(plots_dir) / f"{file_name}.png")
    fig.savefig(Path(plots_dir) / f"{file_name}_loss.png")
    plt.close(fig)

if __name__ == "__main__":
    main()