from PIL import Image
import matplotlib.pyplot as plt

img = Image.open("samples/epoch_400.png")

plt.imshow(img)
plt.axis("off")
plt.title("Generated Handwritten Digits (Epoch 400)")
plt.show()
