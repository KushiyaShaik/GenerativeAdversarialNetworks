import numpy as np
import tensorflow as tf
import os
import matplotlib.pyplot as plt

from module1.vanilla_gan import build_vanilla_gan


# Load preprocessed MNIST data
images = np.load("data/processed/mnist_processed.npy")
images = np.expand_dims(images, axis=-1)  # (60000, 28, 28, 1)

# Build GAN
generator, discriminator, gan = build_vanilla_gan()

# Training parameters
epochs = 300
batch_size = 64
save_interval = 200

# Create output directory
os.makedirs("samples", exist_ok=True)

# Labels
real = np.ones((batch_size, 1))
fake = np.zeros((batch_size, 1))


def save_generated_images(epoch):
    noise = np.random.normal(0, 1, (25, 100))
    gen_images = generator.predict(noise)

    gen_images = 0.5 * gen_images + 0.5  # Scale back to [0,1]

    fig, axs = plt.subplots(5, 5, figsize=(5, 5))
    cnt = 0
    for i in range(5):
        for j in range(5):
            axs[i, j].imshow(gen_images[cnt, :, :, 0], cmap='gray')
            axs[i, j].axis('off')
            cnt += 1

    plt.savefig(f"samples/epoch_{epoch}.png")
    plt.close()


# Training loop
for epoch in range(epochs):
    # Train Discriminator
    idx = np.random.randint(0, images.shape[0], batch_size)
    real_images = images[idx]

    noise = np.random.normal(0, 1, (batch_size, 100))
    fake_images = generator.predict(noise)

    d_loss_real = discriminator.train_on_batch(real_images, real)
    d_loss_fake = discriminator.train_on_batch(fake_images, fake)
    d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

    # Train Generator
    noise = np.random.normal(0, 1, (batch_size, 100))
    g_loss = gan.train_on_batch(noise, real)

    # Print progress
    print(f"Epoch {epoch} | D loss: {d_loss[0]:.4f} | G loss: {g_loss:.4f}")

    # Save images
    if epoch % save_interval == 0:
        save_generated_images(epoch)
