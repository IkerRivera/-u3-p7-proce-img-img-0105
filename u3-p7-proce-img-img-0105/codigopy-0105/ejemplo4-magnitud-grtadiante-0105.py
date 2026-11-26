# =====================================================
# EJEMPLO 4: MAGNITUD DEL GRADIENTE (SOBEL X + SOBEL Y)
# =====================================================

print("Iker Montoya NC 0105")

import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

# 1. Buscar carpetas del proyecto
carpeta = os.path.dirname(os.path.abspath(__file__))
carpeta_principal = os.path.dirname(carpeta)

# 2. Crear carpeta de resultados
carpeta_resultados = os.path.join(
    carpeta, "resultados-img-0105"
)
os.makedirs(carpeta_resultados, exist_ok=True)

# 3. Cargar imagen desde la carpeta principal
ruta_imagen = os.path.join(
    carpeta_principal, "tambor.jpg"
)

imagen = cv2.imread(
    ruta_imagen, cv2.IMREAD_GRAYSCALE
)

if imagen is None:
    print("No se encontró tambor.jpg")
    print("Ruta buscada:", ruta_imagen)
    exit()

print("Imagen tambor.jpg cargada correctamente.")

# 4. Función para obtener el espectro
def obtener_espectro(imagen):
    f_transform = np.fft.fft2(imagen)
    f_shift = np.fft.fftshift(f_transform)
    espectro = 20 * np.log(np.abs(f_shift) + 1)
    return espectro

# 5. Función para aplicar filtro en frecuencia
def aplicar_filtro_frecuencia(imagen, kernel):
    pad_size = 1
    imagen_padded = np.pad(
        imagen, pad_size, mode="reflect"
    )

    rows, cols = imagen_padded.shape
    kernel_padded = np.zeros(
        (rows, cols), dtype=np.float32
    )

    k_rows, k_cols = kernel.shape

    start_r = (rows - k_rows) // 2
    start_c = (cols - k_cols) // 2

    kernel_padded[
        start_r:start_r+k_rows,
        start_c:start_c+k_cols
    ] = kernel

    kernel_padded_shifted = np.fft.ifftshift(
        kernel_padded
    )

    fft_img = np.fft.fft2(imagen_padded)
    fft_ker = np.fft.fft2(kernel_padded_shifted)

    resultado_fft = fft_img * fft_ker
    resultado_complejo = np.fft.ifft2(resultado_fft)

    resultado_real = np.real(resultado_complejo)

    return resultado_real[
        pad_size:-pad_size,
        pad_size:-pad_size
    ]

# 6. Función para normalizar imágenes
def normalizar_visualizacion(imagen):
    imagen_abs = np.abs(imagen)

    imagen_normalizada = cv2.normalize(
        imagen_abs,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return imagen_normalizada.astype(np.uint8)

# 7. Definir kernels Sobel X y Sobel Y
sobel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float32)

sobel_y = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
], dtype=np.float32)

# 8. Aplicar ambos filtros
resultado_x = aplicar_filtro_frecuencia(
    imagen, sobel_x
)

resultado_y = aplicar_filtro_frecuencia(
    imagen, sobel_y
)

# 9. Calcular magnitud del gradiente
magnitud_gradiente = np.sqrt(
    resultado_x**2 + resultado_y**2
)

# 10. Normalizar respuestas
img_x_norm = normalizar_visualizacion(resultado_x)
img_y_norm = normalizar_visualizacion(resultado_y)
img_mag_norm = normalizar_visualizacion(
    magnitud_gradiente
)

# 11. Calcular espectros
espectro_x = obtener_espectro(resultado_x)
espectro_y = obtener_espectro(resultado_y)

# 12. Mostrar los 6 resultados
figura, ejes = plt.subplots(
    2, 3, figsize=(18, 10)
)

# Fila 1: Imagen original y espectros
ejes[0, 0].imshow(imagen, cmap="gray")
ejes[0, 0].set_title("1. Imagen Original")
ejes[0, 0].axis("off")

ejes[0, 1].imshow(espectro_x, cmap="gray")
ejes[0, 1].set_title("2. Espectro Sobel X")
ejes[0, 1].axis("off")

ejes[0, 2].imshow(espectro_y, cmap="gray")
ejes[0, 2].set_title("3. Espectro Sobel Y")
ejes[0, 2].axis("off")

# Fila 2: Respuestas y magnitud
ejes[1, 0].imshow(img_x_norm, cmap="gray")
ejes[1, 0].set_title("4. Respuesta Sobel X (Verticales)")
ejes[1, 0].axis("off")

ejes[1, 1].imshow(img_y_norm, cmap="gray")
ejes[1, 1].set_title("5. Respuesta Sobel Y (Horizontales)")
ejes[1, 1].axis("off")

ejes[1, 2].imshow(img_mag_norm, cmap="gray")
ejes[1, 2].set_title(
    "6. Magnitud del Gradiente (Todos los bordes)"
)
ejes[1, 2].axis("off")

plt.tight_layout()

# 13. Guardar gráfica
ruta_guardado = os.path.join(
    carpeta_resultados,
    "04_comparacion_magnitud_gradiente_0105.png"
)

figura.savefig(
    ruta_guardado,
    dpi=150,
    bbox_inches="tight"
)

print("Gráfica guardada correctamente en:")
print(ruta_guardado)

# 14. Mostrar gráfica
plt.show()

# =====================================================
# FIN DEL EJEMPLO 4
# =====================================================

print("Ejemplo 4 ejecutado correctamente.")
print("Iker Montoya NC 0105")