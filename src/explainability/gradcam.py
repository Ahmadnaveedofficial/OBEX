"""Grad-CAM for a selected convolutional layer in a Keras classifier."""

import numpy as np
import tensorflow as tf
from PIL import Image


# Grad-CAM needs the last feature map layer
def find_last_conv_layer(model):
    # Find the last feature-map layer
    for layer in reversed(model.layers):
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.Model)):
            return layer.name
    raise ValueError("No convolution layer found; pass layer_name explicitly.")


# Find which areas pushed the score up
def make_gradcam(model, image_tensor, class_index=None, layer_name=None):
    if layer_name is None:
        layer_name = find_last_conv_layer(model)
    with tf.GradientTape() as tape:
        # Keep the feature map while running layers
        x = image_tensor
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            x = layer(x, training=False)
            if layer.name == layer_name:
                conv = x
        scores = x
        if class_index is None:
            class_index = tf.argmax(scores[0])
        objective = scores[:, class_index]
    grads = tape.gradient(objective, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    heatmap = tf.maximum(tf.reduce_sum(weights * conv, axis=-1)[0], 0)
    heatmap /= tf.maximum(tf.reduce_max(heatmap), tf.keras.backend.epsilon())
    return heatmap.numpy()


# Color the heatmap and blend it with the scan
def overlay_heatmap(image: Image.Image, heatmap, alpha=0.4):
    import matplotlib

    rgb = image.convert("RGB")
    hm = Image.fromarray(np.uint8(255 * heatmap)).resize(rgb.size)
    color = Image.fromarray(
        np.uint8(matplotlib.colormaps["jet"](np.asarray(hm) / 255.0)[..., :3] * 255)
    )
    return Image.blend(rgb, color, alpha)
