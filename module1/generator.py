import tensorflow as tf
from tensorflow.keras import layers

def build_generator(latent_dim=100):
    model = tf.keras.Sequential(name="Generator")

    # Fully connected layer
    model.add(layers.Dense(128, input_dim=latent_dim))
    model.add(layers.ReLU())

    model.add(layers.Dense(256))
    model.add(layers.ReLU())

    # Output layer (28x28 = 784)
    model.add(layers.Dense(28 * 28, activation='tanh'))
    model.add(layers.Reshape((28, 28, 1)))

    return model
