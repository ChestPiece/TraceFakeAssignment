import argparse
import random
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def iter_images(root: Path):
    if not root.exists():
        return []
    return [
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]


def split_dataset(processed_root: Path, split_root: Path, seed: int, force: bool):
    train_dir = split_root / "train"
    val_dir = split_root / "val"
    test_dir = split_root / "test"

    if split_root.exists() and not force:
        if (train_dir / "real").exists() and (train_dir / "fake").exists():
            return

    if split_root.exists() and force:
        shutil.rmtree(split_root)

    real_paths = iter_images(processed_root / "real")
    fake_paths = iter_images(processed_root / "fake")

    items = [(p, 0) for p in real_paths] + [(p, 1) for p in fake_paths]
    labels = [label for _, label in items]

    train_val, test = train_test_split(
        items, test_size=0.2, random_state=seed, stratify=labels
    )
    train_val_labels = [label for _, label in train_val]
    train, val = train_test_split(
        train_val, test_size=0.18, random_state=seed, stratify=train_val_labels
    )

    for split_name, split_items in [("train", train), ("val", val), ("test", test)]:
        for path, label in split_items:
            label_name = "real" if label == 0 else "fake"
            out_dir = split_root / split_name / label_name
            out_dir.mkdir(parents=True, exist_ok=True)

            out_path = out_dir / path.name
            i = 1
            while out_path.exists():
                out_path = out_dir / f"{path.stem}_{i}{path.suffix}"
                i += 1
            shutil.copy2(path, out_path)


def build_model(input_shape):
    return tf.keras.Sequential(
        [
            tf.keras.layers.Rescaling(1.0 / 255, input_shape=input_shape),
            tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )


def save_training_curves(history, output_dir: Path):
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])

    plt.figure()
    plt.plot(acc, label="train")
    if val_acc:
        plt.plot(val_acc, label="val")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(output_dir / "training_accuracy.png", bbox_inches="tight")
    plt.close()

    plt.figure()
    plt.plot(loss, label="train")
    if val_loss:
        plt.plot(val_loss, label="val")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(output_dir / "training_loss.png", bbox_inches="tight")
    plt.close()


def save_sample_predictions(model, test_ds, output_dir: Path, class_names):
    for images, labels in test_ds.take(1):
        images_np = images.numpy()
        labels_np = labels.numpy().astype(int).flatten()
        preds = model.predict(images, verbose=0).flatten()
        pred_labels = (preds >= 0.5).astype(int)

        count = min(5, len(images_np))
        plt.figure(figsize=(12, 3))
        for i in range(count):
            plt.subplot(1, count, i + 1)
            plt.imshow(images_np[i])
            true_label = class_names[labels_np[i]]
            pred_label = class_names[pred_labels[i]]
            color = "green" if labels_np[i] == pred_labels[i] else "red"
            plt.title(f"T:{true_label} P:{pred_label}", color=color, fontsize=9)
            plt.axis("off")
        plt.tight_layout()
        plt.savefig(output_dir / "sample_predictions.png", bbox_inches="tight")
        plt.close()
        break


def main():
    parser = argparse.ArgumentParser(description="Train a simple CNN classifier.")
    parser.add_argument(
        "--processed-root",
        default="dataset_processed",
        help="Path with processed real/ and fake/ folders.",
    )
    parser.add_argument(
        "--split-root",
        default="dataset_split",
        help="Path to store train/val/test splits.",
    )
    parser.add_argument("--outputs", default="outputs", help="Output directory.")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-split", action="store_true")
    args = parser.parse_args()

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    processed_root = Path(args.processed_root)
    split_root = Path(args.split_root)
    output_dir = Path(args.outputs)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_dataset(processed_root, split_root, args.seed, args.force_split)

    image_size = (args.image_size, args.image_size)
    class_names = ["real", "fake"]

    train_ds = tf.keras.utils.image_dataset_from_directory(
        split_root / "train",
        labels="inferred",
        label_mode="binary",
        class_names=class_names,
        image_size=image_size,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        split_root / "val",
        labels="inferred",
        label_mode="binary",
        class_names=class_names,
        image_size=image_size,
        batch_size=args.batch_size,
        shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        split_root / "test",
        labels="inferred",
        label_mode="binary",
        class_names=class_names,
        image_size=image_size,
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = build_model((args.image_size, args.image_size, 3))
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=5, restore_best_weights=True, monitor="val_loss"
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    save_training_curves(history, output_dir)

    y_true = []
    y_scores = []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0).flatten()
        y_scores.extend(preds.tolist())
        y_true.extend(labels.numpy().astype(int).flatten().tolist())

    y_pred = [1 if p >= 0.5 else 0 for p in y_scores]

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)

    report = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    )

    with open(output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write("Classification Report\n")
        f.write("=====================\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall: {rec:.4f}\n\n")
        f.write(report)

    save_sample_predictions(model, test_ds, output_dir, class_names)

    model.save(output_dir / "model.h5")

    print("Training complete")
    print(f"Accuracy: {acc:.4f}  Precision: {prec:.4f}  Recall: {rec:.4f}")


if __name__ == "__main__":
    main()
