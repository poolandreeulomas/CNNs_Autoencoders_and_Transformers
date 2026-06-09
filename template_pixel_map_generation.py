import numpy as np
import matplotlib.pyplot as plt

d_h=2
SIZE = 10
#sample systematically from latent space
h_1_array = np.linspace(-4, 4, SIZE) #First latent space coordinate
h_2_array = np.linspace(-4, 4, SIZE) #Second latent space coordinate
#generate pixelmap (Code provided on TUWEL)
pixel_map = np.zeros((28*SIZE, 28*SIZE))
fig = plt.figure(figsize=(15,15))
plt.title("Sampled Latent Space")
for i in range(SIZE):
    for j in range(SIZE):
        latent_coords = np.array([[h_1_array[i], h_2_array[j]]])
        output = your_model.network.decoder(latent_coords)[0, :, :, 0]
        pixel_map[
            (SIZE-j-1)*28:(SIZE-j)*28,
            i*28:(i+1)*28
        ] = output #Fill the pixel map with the output
plt.imshow(pixel_map, cmap='gray', vmin=0, vmax=1)
plt.xlabel("h_1")
plt.ylabel("h_2")
plt.savefig("sampled_latent_space.pdf", bbox_inches="tight")
plt.show()