import os
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, optimizers


def build_model(input_shape=(150, 150, 3)):
    model = models.Sequential(
        [
            layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(128, (3, 3), activation="relu"),
            layers.MaxPooling2D(2, 2),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(1, activation="sigmoid"),  # 1 = pneumonia, 0 = normal
        ]
    )

    model.compile(
        loss="binary_crossentropy",
        optimizer=optimizers.Adam(learning_rate=1e-4),
        metrics=["accuracy"],
    )
    return model


def train(
    dataset_root: str = "chest_xray",
    batch_size: int = 32,
    epochs: int = 5,
    img_size=(150, 150),
    output_model_path: str = "models/pneumonia_model.h5",
):
    """
    Train a simple CNN on the Kaggle Chest X-Ray Pneumonia dataset.

    Expected folder structure (after unzipping Kaggle dataset):
        chest_xray/
            train/
                NORMAL/
                PNEUMONIA/
            val/
                NORMAL/
                PNEUMONIA/
            test/
                NORMAL/
                PNEUMONIA/
    """
    dataset_root = Path(dataset_root)
    train_dir = dataset_root / "train"
    val_dir = dataset_root / "val"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"Could not find train/val folders under '{dataset_root}'. "
            "Please point dataset_root to the extracted Kaggle dataset directory."
        )

    # Data generators with basic augmentation on training set
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="binary",
    )

    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="binary",
    )

    model = build_model(input_shape=(img_size[0], img_size[1], 3))

    model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
    )

    out_path = Path(output_model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))
    print(f"Model saved to {output_model_path}")


if __name__ == "__main__":
    # You can change these values or pass environment variables if you like
    dataset_root = os.environ.get("DATASET_ROOT", "chest_xray")
    epochs = int(os.environ.get("EPOCHS", "5"))
    train(dataset_root=dataset_root, epochs=epochs)

