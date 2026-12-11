"""CNN architectures for Facial Emotion Recognition (baseline Custom CNN and optional MobileNetV2)."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from ml.config import INPUT_SHAPE, NUM_CLASSES


def _conv_block(
    x: tf.Tensor,
    filters: int,
    block_name: str,
    dropout_rate: float = 0.25,
    apply_pool: bool = True,
) -> tf.Tensor:
    """Apply two 3x3 Conv2D + BatchNorm + ReLU layers, with optional MaxPool and Dropout."""
    x = layers.Conv2D(
        filters,
        kernel_size=(3, 3),
        padding="same",
        kernel_initializer="he_normal",
        use_bias=False,
        name=f"{block_name}_conv1",
    )(x)
    x = layers.BatchNormalization(name=f"{block_name}_bn1")(x)
    x = layers.Activation("relu", name=f"{block_name}_relu1")(x)

    x = layers.Conv2D(
        filters,
        kernel_size=(3, 3),
        padding="same",
        kernel_initializer="he_normal",
        use_bias=False,
        name=f"{block_name}_conv2",
    )(x)
    x = layers.BatchNormalization(name=f"{block_name}_bn2")(x)
    x = layers.Activation("relu", name=f"{block_name}_relu2")(x)

    if apply_pool:
        x = layers.MaxPooling2D(pool_size=(2, 2), name=f"{block_name}_pool")(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name=f"{block_name}_dropout")(x)
    return x


def build_custom_cnn(
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
) -> keras.Model:
    """Build a clean, Grad-CAM-compatible baseline CNN for 48x48 grayscale images.

    Architecture overview:
        - Input: (48, 48, 1) normalized grayscale face crop
        - Block 1: 2x Conv2D(32) + BN + ReLU + MaxPool + Dropout(0.20) -> 24x24x32
        - Block 2: 2x Conv2D(64) + BN + ReLU + MaxPool + Dropout(0.25) -> 12x12x64
        - Block 3: 2x Conv2D(128) + BN + ReLU + MaxPool + Dropout(0.25) -> 6x6x128
        - Block 4: Conv2D(256, name='last_conv') + BN + ReLU -> 6x6x256 (preserved for Grad-CAM)
        - Head: GlobalAveragePooling2D -> Dropout(0.35) -> Dense(128) -> BN -> ReLU -> Dropout(0.30) -> Softmax(7)
    """
    inputs = keras.Input(shape=input_shape, name="face_input")

    x = _conv_block(inputs, filters=32, block_name="block1", dropout_rate=0.20, apply_pool=True)
    x = _conv_block(x, filters=64, block_name="block2", dropout_rate=0.25, apply_pool=True)
    x = _conv_block(x, filters=128, block_name="block3", dropout_rate=0.25, apply_pool=True)

    # Final spatial convolutional block kept at 6x6 resolution for sharp Grad-CAM heatmaps.
    x = layers.Conv2D(
        256,
        kernel_size=(3, 3),
        padding="same",
        kernel_initializer="he_normal",
        use_bias=False,
        name="last_conv",
    )(x)
    x = layers.BatchNormalization(name="last_conv_bn")(x)
    x = layers.Activation("relu", name="last_conv_relu")(x)

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.35, name="head_dropout1")(x)
    x = layers.Dense(128, kernel_initializer="he_normal", use_bias=False, name="head_dense")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Activation("relu", name="head_relu")(x)
    x = layers.Dropout(0.30, name="head_dropout2")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="fer_custom_cnn")


def build_mobilenetv2_model(
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    target_size: tuple[int, int] = (96, 96),
    trainable_backbone: bool = False,
) -> keras.Model:
    """Optional transfer-learning experiment using MobileNetV2 (kept separate from baseline).

    Adapts 48x48 grayscale [0, 1] inputs into 96x96 3-channel inputs scaled to [-1, 1]
    for ImageNet-pretrained MobileNetV2 weights.
    """
    inputs = keras.Input(shape=input_shape, name="face_input")

    # Convert [0, 1] single-channel grayscale to 3-channel [-1, 1] expected by MobileNetV2.
    x = layers.Resizing(target_size[0], target_size[1], name="resize_for_mobilenet")(inputs)
    x = layers.Concatenate(axis=-1, name="gray_to_rgb")([x, x, x])
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="scale_to_minus1_plus1")(x)

    backbone = keras.applications.MobileNetV2(
        input_shape=(target_size[0], target_size[1], 3),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = trainable_backbone

    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D(name="mobilenet_gap")(x)
    x = layers.Dropout(0.35, name="mobilenet_drop1")(x)
    x = layers.Dense(128, activation="relu", name="mobilenet_dense")(x)
    x = layers.Dropout(0.25, name="mobilenet_drop2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="fer_mobilenetv2")


def compile_emotion_model(
    model: keras.Model,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Compile a facial expression CNN with Adam optimizer and categorical cross-entropy."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model
