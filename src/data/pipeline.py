"""TensorFlow input pipeline. Augmentation is applied only to training batches."""

import tensorflow as tf

from src.utils.config import CLASS_TO_INDEX, IMAGE_SIZE, SEED


# Read one image and resize it
def load_image(path, label):
    data = tf.io.read_file(path)
    image = tf.io.decode_image(data, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32)  # EfficientNet needs 0..255
    return image, tf.cast(label, tf.int32)


# Build batches, with augmentation only for training
def make_dataset(frame, training=False, batch_size=32):
    labels = frame.label.map(CLASS_TO_INDEX).to_numpy()
    ds = tf.data.Dataset.from_tensor_slices((frame.path.to_numpy(), labels))
    if training:
        ds = ds.shuffle(len(frame), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        augment = tf.keras.Sequential(
            [
                tf.keras.layers.RandomRotation(0.04),
                tf.keras.layers.RandomZoom(0.08),
                tf.keras.layers.RandomContrast(0.1),
            ]
        )
        ds = ds.map(
            lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE
        )
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
