"""Compact baseline CNN suitable for 224x224 RGB inputs."""

import tensorflow as tf


# Small CNN used as our starting point
def build_baseline(input_shape=(224, 224, 3), num_classes=4):
    inputs = tf.keras.Input(shape=input_shape, name="mri")
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)
    # Three convolution blocks
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_scores")(x)
    model = tf.keras.Model(inputs, outputs, name="obex_baseline_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
