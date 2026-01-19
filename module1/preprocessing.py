import numpy as np
import os

# Load raw MNIST images
images = np.load("data/raw/mnist_images.npy")

# Normalize images to [-1, 1] for GAN (Tanh activation)
images = (images.astype("float32") - 127.5) / 127.5

# Create processed data directory
os.makedirs("data/processed", exist_ok=True)

# Save processed images
np.save("data/processed/mnist_processed.npy", images)

print("Preprocessing completed successfully")
print("Processed image shape:", images.shape)
print("Pixel value range:", images.min(), images.max())
