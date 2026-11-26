
# =====================================================
# ARCHIVO: funciones-frecuencia-0105.py
# PROPÓSITO: Funciones compartidas para procesamiento
# en el dominio de la frecuencia
# =====================================================

print("Iker Montoya NC 0105")

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt


def cargar_imagen():
    """Carga la imagen tambor.jpg en escala de grises."""

    carpeta_actual = os.path.dirname(os.path.abspath(__file__))
    carpeta_principal = os.path.dirname(carpeta_actual)

    ruta_imagen = os.path.join(carpeta_principal, "tambor.jpg")

    imagen = cv2.imread(ruta_imagen, cv2.IMREAD_GRAYSCALE)

    if imagen is None:
        raise FileNotFoundError(
            f"No se pudo encontrar o cargar la imagen: {ruta_imagen}"
        )

    print("Imagen tambor.jpg cargada correctamente:", imagen.shape)

    return imagen


def obtener_espectro(imagen):
    """Calcula la Transformada de Fourier."""

    f_transform = np.fft.fft2(imagen)

    f_shift = np.fft.fftshift(f_transform)

    espectro = 20 * np.log(np.abs(f_shift) + 1)

    return espectro


def aplicar_filtro_frecuencia(imagen, kernel):
    """
    Aplica un kernel en el dominio de la frecuencia.
    """

    pad_size = 1

    imagen_padded = np.pad(
        imagen,
        pad_size,
        mode='reflect'
    )

    rows, cols = imagen_padded.shape

    kernel_padded = np.zeros(
        (rows, cols),
        dtype=np.float32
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


def normalizar_visualizacion(imagen):
    """Normaliza la imagen entre 0 y 255."""

    imagen_abs = np.abs(imagen)

    imagen_normalizada = cv2.normalize(
        imagen_abs,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return imagen_normalizada.astype(np.uint8)


def guardar_grafica(figura, nombre_archivo):
    """Guarda gráficas en la carpeta resultados-img-0105."""

    carpeta_actual = os.path.dirname(os.path.abspath(__file__))

    carpeta = os.path.join(
        carpeta_actual,
        "resultados-img-0105"
    )

    os.makedirs(carpeta, exist_ok=True)

    ruta = os.path.join(carpeta, nombre_archivo)

    figura.savefig(
        ruta,
        dpi=150,
        bbox_inches="tight"
    )

    print("Imagen guardada correctamente en:", ruta)


# =====================================================
# PROGRAMA PRINCIPAL
# =====================================================

if __name__ == "__main__":

    # Cargar imagen
    imagen = cargar_imagen()

    # Obtener espectro de Fourier
    espectro = obtener_espectro(imagen)

    # Crear gráfica
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(imagen, cmap="gray")
    plt.title("Imagen original: tambor.jpg")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(espectro, cmap="gray")
    plt.title("Espectro de Fourier")
    plt.axis("off")

    plt.tight_layout()

    # Guardar resultado
    guardar_grafica(
        plt.gcf(),
        "espectro-tambor-0105.jpg"
    )

    # Mostrar resultados
    plt.show()