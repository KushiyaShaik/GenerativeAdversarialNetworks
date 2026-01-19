from PIL import Image
import matplotlib.pyplot as plt

img = Image.open("samples/epoch_50.png")
plt.imshow(img)
plt.axis("off")
plt.title("DCGAN Generated Handwritten Digits")
plt.show()
