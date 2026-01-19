import os
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from models.generator import Generator
from models.discriminator import Discriminator

# =====================
# Device configuration
# =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================
# Hyperparameters
# =====================
latent_dim = 100
batch_size = 128
epochs = 50
lr = 0.0002

# =====================
# Create output folder
# =====================
os.makedirs("samples", exist_ok=True)

# =====================
# Dataset & DataLoader
# =====================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = torchvision.datasets.MNIST(
    root="data",
    train=True,
    transform=transform,
    download=True
)

dataloader = torch.utils.data.DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True
)

# =====================
# Models
# =====================
G = Generator(latent_dim).to(device)
D = Discriminator().to(device)

# =====================
# Loss & Optimizers
# =====================
criterion = nn.BCELoss()

optimizer_G = torch.optim.Adam(
    G.parameters(), lr=lr, betas=(0.5, 0.999)
)

optimizer_D = torch.optim.Adam(
    D.parameters(), lr=lr, betas=(0.5, 0.999)
)

# Fixed noise for visualization
fixed_noise = torch.randn(25, latent_dim, 1, 1).to(device)

print("DCGAN training started...", flush=True)

# =====================
# Training Loop
# =====================
for epoch in range(epochs):

    for real_images, _ in dataloader:
        real_images = real_images.to(device)
        batch = real_images.size(0)

        # ---------------------
        # Train Discriminator
        # ---------------------
        noise = torch.randn(batch, latent_dim, 1, 1).to(device)
        fake_images = G(noise)

        real_labels = torch.ones(batch, device=device)
        fake_labels = torch.zeros(batch, device=device)

        loss_D_real = criterion(D(real_images), real_labels)
        loss_D_fake = criterion(D(fake_images.detach()), fake_labels)
        loss_D = loss_D_real + loss_D_fake

        optimizer_D.zero_grad()
        loss_D.backward()
        optimizer_D.step()

        # -----------------
        # Train Generator
        # -----------------
        loss_G = criterion(D(fake_images), real_labels)

        optimizer_G.zero_grad()
        loss_G.backward()
        optimizer_G.step()

    # =====================
    # Logging
    # =====================
    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"D Loss: {loss_D.item():.4f} "
        f"G Loss: {loss_G.item():.4f}",
        flush=True
    )

    # =====================
    # Save generated images
    # =====================
    if (epoch + 1) % 5 == 0:
        torchvision.utils.save_image(
            G(fixed_noise),
            f"samples/epoch_{epoch+1}.png",
            nrow=5,
            normalize=True
        )
