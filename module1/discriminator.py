import tensorflow as tf
from tensorflow.keras import layers

def build_discriminator():
    model = tf.keras.Sequential(name="Discriminator")

    model.add(layers.Flatten(input_shape=(28, 28, 1)))
    model.add(layers.Dense(256))
    model.add(layers.LeakyReLU(0.2))

    model.add(layers.Dense(128))
    model.add(layers.LeakyReLU(0.2))

    model.add(layers.Dense(1, activation='sigmoid'))

    return model
