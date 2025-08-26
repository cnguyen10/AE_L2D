import jax
import jax.numpy as jnp

import flax.nnx as nnx
from flax.traverse_util import flatten_dict

import optax

import orbax.checkpoint as ocp

from tensorflow_probability.substrates import jax as tfp

import grain.python as grain

from omegaconf import DictConfig, OmegaConf

import hydra

import mlflow

import os
import random
from pathlib import Path
from tqdm import tqdm
from functools import partial

from DataSource import ImageDataSource
from utils import init_tx, initialize_dataloader


@partial(jax.jit, static_argnames=('num_classes',))
def augment_labels(y: jax.Array, t: jax.Array, num_classes: int) -> jax.Array:
    """augment the labels for the unified gating + classifier model

    Args:
        y: ground truth labels (batch,)
        t: expert's annotations (missing is denoted as -1)
            with shape of (num_experts,)
        num_classes:

    Return:
        y_augmented:  # (batch, num_experts, num_classes + 1)
    """
    y_one_hot = jax.nn.one_hot(
        x=y,
        num_classes=num_classes
    )  # (batch, num_classes)
    y_one_hot_broadcast = jnp.broadcast_to(
        array=y_one_hot[:, None, :],
        shape=(len(y), len(t), num_classes)
    )  # (batch, num_experts, num_classes)

    # binary flag of expert's predictions
    y_orthogonal = (t[None, :] == y[:, None]) * 1  # (batch, num_experts)
    y_orthogonal = jnp.expand_dims(
        a=y_orthogonal,
        axis=-1
    )  # (batch, num_experts, 1)

    y_augmented = jnp.concatenate(
        arrays=(y_one_hot_broadcast, y_orthogonal),
        axis=-1
    )  # (batch, num_experts, num_classes + 1)

    return y_augmented


def human_beta_representation(
        t: jax.Array,
        y: jax.Array,
        num_classes: int
) -> tuple[jax.Array, jax.Array]:
    """calculate the class-dependent posterior of human representation

    Args:
        t: human's annotations (batch, num_experts)
        y: ground truth (batch,)
        num_classes: the number of classes in the classification task

    Returns:
        beta_mean, beta_var: the parameters of the Beta posterior with
            shape (num_experts, num_classes)
    """
    num_experts = t.shape[-1]

    num_correct = jnp.zeros(shape=(num_classes, num_experts))
    total = jnp.zeros(shape=(num_classes,))

    corrects = t == jnp.expand_dims(a=y, axis=-1)  # (batch, num_experts)

    for i in range(num_classes):
        idx = y == i  # (batch,)
        total = total.at[i].set(values=jnp.sum(a=idx, axis=0))

        num_correct = num_correct.at[i].set(
            values=jnp.sum(a=corrects[idx], axis=0)  # (num_experts,)
        )

    total = jnp.expand_dims(a=total, axis=-1)  # (num_classes, 1)

    beta_mean = (1 + num_correct) / (2 + total)
    beta_var = (1 + num_correct) * (1 + total - num_correct) \
        / (jnp.square(2 + total) * (3 + total))

    return beta_mean.T, beta_var.T


@nnx.jit
def calculate_logits(
        clf: nnx.Module,
        rejector: nnx.Module,
        x: jax.Array,
        beta_mean: jax.Array,  # (num_experts, num_classes)
        beta_var: jax.Array  # (num_experts, num_classes)
) -> jax.Array:
    """
    """
    # expert's best classes
    expert_best_class = jnp.argmax(a=beta_mean, axis=-1)  # (num_experts,)

    clf_logits = clf(x)  # (batch, num_classes)

    _, num_classes = clf_logits.shape

    clf_best_class = jax.lax.stop_gradient(
        x=jnp.argmax(a=clf_logits, axis=-1)
    )  # (batch,)

    clf_pred = jax.nn.softmax(x=clf_logits, axis=-1)

    rejector_input = jnp.concatenate(
        arrays=(
            jnp.broadcast_to(
                array=jnp.expand_dims(
                    a=clf_pred[jnp.arange(len(x)), clf_best_class],  # (batch,)
                    axis=(-1, -2)
                ),
                shape=(len(x), len(beta_mean), 1)
            ),  # (batch, num_experts, 1)
            jnp.expand_dims(
                a=clf_pred[:, expert_best_class],  # (batch, num_experts)
                axis=-1
            ),  # (batch, num_experts, 1)
            jnp.expand_dims(
                a=jnp.transpose(
                    a=beta_mean[:, clf_best_class],  # (num_experts, batch)
                    axes=(-1, -2)
                ),
                axis=-1
            ),  # (batch, num_experts, 1)
            jnp.expand_dims(
                a=jnp.transpose(
                    a=beta_var[:, clf_best_class],  # (num_experts, batch)
                    axes=(-1, -2)
                ),
                axis=-1
            ),  # (batch, num_experts, 1)
            jnp.broadcast_to(
                array=jnp.expand_dims(
                    a=beta_mean[
                        jnp.arange(len(beta_mean)),
                        expert_best_class],  # (num_experts,)
                    axis=(0, -1)
                ),
                shape=(len(x), len(beta_mean), 1)
            ),  # (batch, num_experts, 1)
            jnp.broadcast_to(
                array=jnp.expand_dims(
                    a=beta_var[
                        jnp.arange(len(beta_var)),
                        expert_best_class],  # (num_experts,)
                    axis=(0, -1)
                ),
                shape=(len(x), len(beta_var), 1)
            )  # (batch, num_experts, 1)
        ),
        axis=-1
    )  # (batch, num_experts, 6)
    rejector_logits = rejector(rejector_input)  # (batch, num_experts, 1)

    logits = jnp.concatenate(
        arrays=(
            jnp.broadcast_to(
                array=clf_logits[:, None, :],
                shape=(len(clf_logits), len(beta_mean), num_classes)
            ),
            rejector_logits
        ),
        axis=-1
    )  # (batch, num_experts, num_classes + 1)

    return logits


@partial(
        nnx.jit,
        static_argnames=(
            'bernoulli_param',
            'dataset_length',
            'num_classes',
        )
)
def training_loss(
        clf: nnx.Module,
        rejector: nnx.Module,
        x: jax.Array,
        y: jax.Array,
        beta_mean: jax.Array,
        beta_var: jax.Array,
        bernoulli_param: float,
        dataset_length: int,
        num_classes: int
) -> jax.Array:
    """
    """
    loss: jax.Array

    # expert's best classes
    expert_best_class = jnp.argmax(a=beta_mean, axis=-1)  # (num_experts,)

    logits = calculate_logits(
        clf=clf,
        rejector=rejector,
        x=x,
        beta_mean=beta_mean,
        beta_var=beta_var
    )  # (batch, num_experts, num_classes + 1)

    y_augmented = augment_labels(
        y=y,
        t=expert_best_class,
        num_classes=num_classes
    )  # (batch, num_experts, num_classes + 1)

    # calculate lower confidence bound
    w = beta_mean[:, y] - jnp.sqrt(beta_var[:, y])  # (num_experts, batch)
    w = jnp.transpose(a=w, axes=(-1, -2))  # (batch, num_experts)
    w = jax.nn.relu(w)
    w = jnp.expand_dims(a=w, axis=-1)  # (batch, num_experts, 1)

    w_pad = jnp.ones(shape=(len(x), len(expert_best_class), num_classes))

    w = jnp.concatenate(arrays=(w_pad, w), axis=-1)

    loss = optax.softmax_cross_entropy(
        logits=logits,
        labels=y_augmented * w
    )  # (batch, num_experts)

    loss = jnp.mean(a=loss)

    # prior
    bernoulli_dist = tfp.distributions.Bernoulli(
        probs=jnp.array(object=bernoulli_param)
    )
    log_bernoulli = bernoulli_dist.log_prob(value=logits[:, :, -1])
    log_bernoulli = jnp.mean(a=log_bernoulli)

    loss = loss - len(x) / dataset_length * log_bernoulli

    return loss


@partial(
        nnx.jit,
        static_argnames=(
            'bernoulli_param',
            'dataset_length',
            'num_classes',
        )
)
def train_step(
        x: jax.Array,
        y: jax.Array,
        clf: nnx.Module,
        clf_optimizer: nnx.Optimizer,
        rejector: nnx.Module,
        rejector_optimizer: nnx.Optimizer,
        beta_mean: jax.Array,
        beta_var: jax.Array,
        bernoulli_param: float,
        dataset_length: int,
        num_classes: int
) -> tuple[
    nnx.Module,
    nnx.Optimizer,
    nnx.Module,
    nnx.Optimizer,
    jax.Array
]:
    """
    """
    grad_value_fn = nnx.value_and_grad(f=training_loss, argnums=(0, 1))
    loss, (grad_clf, grad_rejector) = grad_value_fn(
        clf,
        rejector,
        x,
        y,
        beta_mean,
        beta_var,
        bernoulli_param,
        dataset_length,
        num_classes
    )

    clf_optimizer.update(model=clf, grads=grad_clf)
    rejector_optimizer.update(model=rejector, grads=grad_rejector)

    return (
        clf,
        clf_optimizer,
        rejector,
        rejector_optimizer,
        loss
    )


def train(
        dataloader: grain.IterDataset,
        clf: nnx.Module,
        clf_optimizer: nnx.Optimizer,
        rejector: nnx.Module,
        rejector_optimizer: nnx.Optimizer,
        cfg: DictConfig
) -> tuple[
    nnx.Module,
    nnx.Optimizer,
    nnx.Module,
    nnx.Optimizer,
    jax.Array
]:
    """
    """
    clf.train()
    rejector.train()

    loss_accum = nnx.metrics.Average()

    for _ in tqdm(
        iterable=range(cfg.dataset.length.train // cfg.training.batch_size),
        desc='train',
        ncols=80,
        leave=False,
        position=2,
        colour='blue',
        disable=not cfg.data_loading.progress_bar
    ):
        samples = next(dataloader)
        x = jnp.asarray(a=samples['image'], dtype=jnp.float32)
        t = jnp.asarray(
            a=samples['label'],
            dtype=jnp.int32
        )  # (2*batch, num_experts)
        y = jnp.asarray(a=samples['ground_truth'], dtype=jnp.int32)

        # expert's representation
        beta_mean, beta_var = human_beta_representation(
            t=t[:cfg.training.batch_size, :],
            y=y[:cfg.training.batch_size],
            num_classes=cfg.dataset.num_classes
        )

        clf, clf_optimizer, rejector, rejector_optimizer, loss = train_step(
            x=x[cfg.training.batch_size:],
            y=y[cfg.training.batch_size:],
            clf=clf,
            clf_optimizer=clf_optimizer,
            rejector=rejector,
            rejector_optimizer=rejector_optimizer,
            beta_mean=beta_mean,
            beta_var=beta_var,
            bernoulli_param=cfg.hparams.bernoulli_param,
            dataset_length=cfg.dataset.length.train,
            num_classes=cfg.dataset.num_classes
        )

        if jnp.isnan(loss):
            raise ValueError('Training loss is NaN')

        loss_accum.update(values=loss)

    return (
        clf,
        clf_optimizer,
        rejector,
        rejector_optimizer,
        loss_accum.compute()
    )


def evaluate(
        dataloader: grain.DataLoader,
        clf: nnx.Module,
        rejector: nnx.Module,
        beta_mean: jax.Array,
        beta_var: jax.Array,
        cfg: DictConfig
) -> tuple[list[jax.Array], list[jax.Array], jax.Array]:
    """
    """
    clf.eval()
    rejector.eval()

    accuracy_accums = [nnx.metrics.Accuracy()
                       for _ in range(len(cfg.dataset.test_files))]
    coverages = [nnx.metrics.Average()
                 for _ in range(len(cfg.dataset.test_files))]
    clf_accuracy_accum = nnx.metrics.Accuracy()

    for samples in tqdm(
        iterable=dataloader,
        total=cfg.dataset.length.test//cfg.training.batch_size + 1,
        desc='evaluate',
        ncols=80,
        leave=False,
        position=2,
        colour='blue',
        disable=not cfg.data_loading.progress_bar
    ):
        x = jnp.asarray(
            a=samples['image'],
            dtype=jnp.float32
        )  # input samples
        y = jnp.asarray(
            a=samples['ground_truth'],
            dtype=jnp.int32
        )  # true labels (batch,)
        t = jnp.asarray(
            a=samples['label'],
            dtype=jnp.int32
        )  # annotated labels (batch, num_experts)

        logits = calculate_logits(
            clf=clf,
            rejector=rejector,
            x=x,
            beta_mean=beta_mean,
            beta_var=beta_var
        )  # (batch, num_experts, num_classes + 1)

        # classifier predictions
        clf_logits = logits[:, :, :cfg.dataset.num_classes]
        clf_logits = jnp.mean(a=clf_logits, axis=1)  # (batch, num_classes)
        clf_predictions = jnp.argmax(
            a=clf_logits,
            axis=-1
        )  # (batch,)

        clf_accuracy_accum.update(
            logits=clf_logits,
            labels=y
        )

        labels_concatenated = jnp.concatenate(
            arrays=(
                jnp.broadcast_to(
                    array=clf_predictions[:, None, None],
                    shape=(len(clf_predictions), t.shape[1], 1)
                ),
                t[:, :, None],
            ),
            axis=-1
        )  # (batch, num_experts, 2)

        logits_max_id = jnp.argmax(a=logits, axis=-1)  # (batch, num_experts)
        logits_max_id = logits_max_id - cfg.dataset.num_classes

        # which samples are predicted by classifier # (batch, num_experts)
        samples_predicted_by_clf = (logits_max_id < 0) * 1

        for i in range(len(coverages)):
            coverages[i].update(values=samples_predicted_by_clf[:, i])

        # system's predictions
        y_predicted = jnp.take_along_axis(
            arr=labels_concatenated,
            indices=1 - samples_predicted_by_clf[:, :, None],
            axis=-1
        )  # (batch, num_experts, 1)
        y_predicted = jnp.squeeze(a=y_predicted)  # (batch, num_experts)

        for i in range(len(accuracy_accums)):
            accuracy_accums[i].update(
                logits=jax.nn.one_hot(
                    x=y_predicted[:, i],
                    num_classes=cfg.dataset.num_classes
                ),
                labels=y
            )

    return (
        [accuracy_accum.compute() for accuracy_accum in accuracy_accums],
        [coverage.compute() for coverage in coverages],
        clf_accuracy_accum.compute()
    )


@hydra.main(config_path='conf', config_name='conf', version_base=None)
def main(cfg: DictConfig) -> None:
    """
    """
    # region JAX ENVIRONMENT
    jax.config.update('jax_disable_jit', cfg.jax.disable_jit)
    jax.config.update('jax_platforms', cfg.jax.platform)

    os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = str(cfg.jax.mem)
    # endregion

    # region DATA SOURCE
    source_train = ImageDataSource(
        annotation_files=cfg.dataset.train_files,
        ground_truth_file=cfg.dataset.train_ground_truth_file,
        root=cfg.dataset.root,
        num_samples=cfg.training.num_samples,
        seed=cfg.training.seed
    )
    source_test = ImageDataSource(
        annotation_files=cfg.dataset.test_files,
        ground_truth_file=cfg.dataset.test_ground_truth_file,
        root=cfg.dataset.root
    )

    OmegaConf.set_struct(conf=cfg, value=True)
    OmegaConf.update(
        cfg=cfg,
        key='dataset.length.train',
        value=len(source_train),
        force_add=True
    )
    OmegaConf.update(
        cfg=cfg,
        key='dataset.length.test',
        value=len(source_test),
        force_add=True
    )
    # endregion

    # region MODELS
    model_fn = hydra.utils.instantiate(config=cfg.model)

    clf = model_fn(
        num_classes=cfg.dataset.num_classes,
        rngs=nnx.Rngs(random.randint(a=0, b=100)),
        dropout_rate=cfg.training.dropout_rate,
        dtype=eval(cfg.jax.dtype)
    )
    clf_optimizer = nnx.Optimizer(
        model=clf,
        tx=init_tx(
            dataset_length=len(source_train),
            lr=cfg.training.lr,
            batch_size=cfg.training.batch_size,
            num_epochs=cfg.training.num_epochs,
            weight_decay=cfg.training.weight_decay,
            momentum=cfg.training.momentum,
            clipped_norm=cfg.training.clipped_norm,
            key=random.randint(a=0, b=100)
        ),
        wrt=nnx.Param
    )

    rejector = nnx.Sequential(
        nnx.Linear(
            in_features=6,
            out_features=3,
            use_bias=True,
            dtype=eval(cfg.jax.dtype),
            rngs=nnx.Rngs(random.randint(a=0, b=100))
        ),
        nnx.BatchNorm(
            num_features=3,
            dtype=eval(cfg.jax.dtype),
            rngs=nnx.Rngs(random.randint(a=0, b=100))
        ),
        nnx.relu,
        nnx.Linear(
            in_features=3,
            out_features=1,
            use_bias=True,
            dtype=eval(cfg.jax.dtype),
            rngs=nnx.Rngs(random.randint(a=0, b=100))
        )
    )
    rejector_optimizer = nnx.Optimizer(
        model=rejector,
        tx=init_tx(
            dataset_length=len(source_train),
            lr=cfg.training.lr,
            batch_size=cfg.training.batch_size,
            num_epochs=cfg.training.num_epochs,
            weight_decay=cfg.training.weight_decay,
            momentum=cfg.training.momentum,
            clipped_norm=cfg.training.clipped_norm,
            key=random.randint(a=0, b=100)
        ),
        wrt=nnx.Param
    )
    # endregion

    # options to store models
    ckpt_options = ocp.CheckpointManagerOptions(
        save_interval_steps=100,
        max_to_keep=1,
        step_format_fixed_length=3,
        enable_async_checkpointing=True
    )

    mlflow.set_tracking_uri(uri=cfg.experiment.tracking_uri)
    mlflow.set_experiment(experiment_name=cfg.experiment.name)
    mlflow.disable_system_metrics_logging()

    # create a directory for storage (if not existed)
    if not os.path.exists(path=cfg.experiment.logdir):
        Path(cfg.experiment.logdir).mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(
            run_id=cfg.experiment.run_id,
            log_system_metrics=False) as mlflow_run, \
        ocp.CheckpointManager(
            directory=os.path.join(
                os.getcwd(),
                cfg.experiment.logdir,
                cfg.experiment.name,
                mlflow_run.info.run_id
            ),
            options=ckpt_options,
            item_names=('clf', 'rejector')) as ckpt_mngr:

        # region LOGGING and RESTORING
        if cfg.experiment.run_id is None:
            start_epoch_id = 0

            # log hyper-parameters
            mlflow.log_params(
                params=flatten_dict(
                    xs=OmegaConf.to_container(cfg=cfg), sep='.'
                )
            )

            # log source code
            mlflow.log_artifact(
                local_path=os.path.abspath(path=__file__),
                artifact_path='source_code'
            )
        else:
            start_epoch_id = ckpt_mngr.latest_step()

            checkpoint = ckpt_mngr.restore(
                step=start_epoch_id,
                args=ocp.args.Composite(
                    clf=ocp.args.StandardRestore(item=nnx.state(clf)),
                    rejector=ocp.args.StandardRestore(item=nnx.state(rejector))
                )
            )

            nnx.update(clf, checkpoint.clf)
            nnx.update(rejector, checkpoint.rejector)

            del checkpoint
        # endregion

        # region DATA LOADERS
        dataloader_train = initialize_dataloader(
            data_source=source_train,
            num_epochs=5*(cfg.training.num_epochs - start_epoch_id + 1),
            shuffle=True,
            seed=random.randint(a=0, b=255),
            batch_size=2 * cfg.training.batch_size,
            resize=cfg.data_augmentation.resize,
            padding_px=cfg.data_augmentation.padding_px,
            crop_size=cfg.data_augmentation.crop_size,
            mean=cfg.data_augmentation.mean,
            std=cfg.data_augmentation.std,
            p_flip=cfg.data_augmentation.prob_random_flip,
            num_workers=cfg.data_loading.num_workers,
            num_threads=cfg.data_loading.num_threads,
            prefetch_size=cfg.data_loading.prefetch_size
        )
        dataloader_train = iter(dataloader_train)

        dataloader_ctx_fn = partial(
            initialize_dataloader,
            data_source=source_train,
            num_epochs=1,
            shuffle=True,
            batch_size=cfg.training.batch_size,
            resize=cfg.data_augmentation.resize,
            padding_px=cfg.data_augmentation.padding_px,
            crop_size=cfg.data_augmentation.crop_size,
            mean=cfg.data_augmentation.mean,
            std=cfg.data_augmentation.std,
            p_flip=cfg.data_augmentation.prob_random_flip,
            num_workers=cfg.data_loading.num_workers,
            num_threads=cfg.data_loading.num_threads,
            prefetch_size=cfg.data_loading.prefetch_size
        )

        dataloader_test = initialize_dataloader(
            data_source=source_test,
            num_epochs=1,
            shuffle=False,
            seed=0,
            batch_size=cfg.training.batch_size,
            resize=cfg.data_augmentation.crop_size,
            padding_px=None,
            crop_size=None,
            mean=cfg.data_augmentation.mean,
            std=cfg.data_augmentation.std,
            p_flip=None,
            is_color_img=True,
            num_workers=cfg.data_loading.num_workers,
            num_threads=cfg.data_loading.num_threads,
            prefetch_size=cfg.data_loading.prefetch_size
        )
        # endregion

        for epoch_id in tqdm(
            iterable=range(start_epoch_id, cfg.training.num_epochs, 1),
            desc='progress',
            ncols=80,
            leave=True,
            position=1,
            colour='green',
            disable=not cfg.data_loading.progress_bar
        ):
            # training
            clf, clf_optimizer, rejector, rejector_optimizer, loss = train(
                dataloader=dataloader_train,
                clf=clf,
                clf_optimizer=clf_optimizer,
                rejector=rejector,
                rejector_optimizer=rejector_optimizer,
                cfg=cfg
            )

            mlflow.log_metric(
                key='loss',
                value=loss.item(),
                step=epoch_id + 1,
                synchronous=False
            )

            if (epoch_id + 1) % cfg.training.eval_every_n_epochs == 0:
                dataloader_ctx = iter(dataloader_ctx_fn(
                    seed=random.randint(a=0, b=255)
                ))
                samples = next(dataloader_ctx)
                t_ctx = jnp.array(
                    object=samples['label'],
                    dtype=jnp.int32
                )
                y_ctx = jnp.array(
                    object=samples['ground_truth'],
                    dtype=jnp.int32
                )

                # expert's representation
                beta_mean, beta_var = human_beta_representation(
                    t=t_ctx,
                    y=y_ctx,
                    num_classes=cfg.dataset.num_classes
                )

                # evaluation
                accuracies, coverages, clf_accuracy = evaluate(
                    dataloader=dataloader_test,
                    clf=clf,
                    rejector=rejector,
                    beta_mean=beta_mean,
                    beta_var=beta_var,
                    cfg=cfg
                )

                mlflow.log_metric(
                    key='accuracy/clf',
                    value=clf_accuracy.item(),
                    step=epoch_id + 1,
                    synchronous=False
                )
                mlflow.log_metrics(
                    metrics={
                        f'human_{str(i).zfill(2)}/accuracy':
                        accuracies[i].item() for i in range(len(accuracies))
                    },
                    step=epoch_id + 1,
                    synchronous=False
                )
                mlflow.log_metrics(
                    metrics={
                        f'human_{str(i).zfill(2)}/coverage':
                        coverages[i].item() for i in range(len(coverages))
                    },
                    step=epoch_id + 1,
                    synchronous=False
                )

            # save parameters asynchronously
            ckpt_mngr.save(
                step=epoch_id + 1,
                args=ocp.args.Composite(
                    clf=ocp.args.StandardSave(nnx.state(clf)),
                    rejector=ocp.args.StandardSave(nnx.state(rejector))
                )
            )
        # wait until completing the asynchronous saving
        ckpt_mngr.wait_until_finished()
    return None


if __name__ == '__main__':
    main()
