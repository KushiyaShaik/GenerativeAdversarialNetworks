import tensorflow as tf
import numpy as np
import os

# Load MNIST handwritten digit dataset
(x_train, _), (_, _) = tf.keras.datasets.mnist.load_data()

# Create raw data directory if not exists
os.makedirs("data/raw", exist_ok=True)

# Save raw images
np.save("data/raw/mnist_images.npy", x_train)

print("MNIST dataset downloaded successfully")
print("Total images:", x_train.shape[0])
print("Image shape:", x_train.shape[1:])
