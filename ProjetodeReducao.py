import cv2
import numpy as np
import urllib.request
import matplotlib.pyplot as plt

# URL da imagem
url = "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcQ22dCuPERO8EQoUfiS669qXdW5OBHJNG31QQ&s"

# Baixa a imagem da internet
resp = urllib.request.urlopen(url)
img_array = np.asarray(bytearray(resp.read()), dtype=np.uint8)
img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)  # carrega em formato OpenCV

# Converte para escala de cinza
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Binarização
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# Mostrar os resultados
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(gray, cmap="gray")
plt.title("Escala de Cinza")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(binary, cmap="gray")
plt.title("Binarizada")
plt.axis("off")

plt.show()
