"""EfficientNetB0 transfer model; keep input pixel values in 0..255."""

import tensorflow as tf


# EfficientNetB0 with our own output layer
def build_efficientnet(input_shape=(224, 224, 3), num_classes=4, weights="imagenet"):
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False, weights=weights, input_shape=input_shape, pooling=None
    )
    # Freeze the pretrained layers at first
    backbone.trainable = False
    inputs = tf.keras.Input(shape=input_shape, name="mri")
    features = backbone(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(features)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_scores")(x)
    model = tf.keras.Model(inputs, outputs, name="obex_efficientnetb0")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, backbone
