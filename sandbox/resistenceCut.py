import cv2
import matplotlib.pyplot as plt
import numpy as np


def rotate_image(image, angle):
    """ Rota la imagen sin cortar las esquinas """
    image_center = tuple(np.array(image.shape[1::-1]) / 2)
    rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
    abs_cos = abs(rot_mat[0, 0])
    abs_sin = abs(rot_mat[0, 1])
    bound_w = int(image.shape[0] * abs_sin + image.shape[1] * abs_cos)
    bound_h = int(image.shape[0] * abs_cos + image.shape[1] * abs_sin)
    rot_mat[0, 2] += bound_w / 2 - image_center[0]
    rot_mat[1, 2] += bound_h / 2 - image_center[1]
    return cv2.warpAffine(image, rot_mat, (bound_w, bound_h), flags=cv2.INTER_LINEAR)


def crop_straighten_convex(image_path):
    # 1. CARGAR IMAGEN
    img = cv2.imread(image_path)
    if img is None: print(f"Error: {image_path}"); return

    # --- FASE 1: DETECTAR ÁNGULO Y ENDEREZAR ---
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Rango amplio para detectar todo lo que sea "cuerpo de resistencia"
    lower_beige = np.array([5, 30, 80])
    upper_beige = np.array([40, 180, 255])
    mask_orientation = cv2.inRange(hsv, lower_beige, upper_beige)

    # Encontrar TODOS los trozos beige
    contours, _ = cv2.findContours(mask_orientation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours: print("No se detectó resistencia."); return

    # Unir todos los puntos de todos los trozos en una sola nube de puntos
    all_points = np.vstack(contours)

    # Calcular el rectángulo rotado que encierra TODO (aunque esté a trozos)
    rect_rotated = cv2.minAreaRect(all_points)
    (center), (w, h), angle = rect_rotated

    # Ajustar ángulo para que quede horizontal
    if w < h:
        angle = angle + 90

    print(f"Enderezando... Ángulo detectado: {angle:.2f}°")

    # Rotar la imagen ORIGINAL
    img_rotated = rotate_image(img, angle)

    # --- FASE 2: RECORTAR CON CONVEX HULL (Sobre la imagen ya recta) ---

    # Volvemos a detectar el beige en la imagen ROTADA
    hsv_rot = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2HSV)
    mask_rot = cv2.inRange(hsv_rot, lower_beige, upper_beige)

    # Limpieza básica
    kernel = np.ones((5, 5), np.uint8)
    mask_rot = cv2.morphologyEx(mask_rot, cv2.MORPH_OPEN, kernel)

    # Buscar contornos de nuevo
    contours_rot, _ = cv2.findContours(mask_rot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours_rot:
        # Unir puntos de nuevo
        all_points_rot = np.vstack(contours_rot)

        # CREAR EL CONVEX HULL ("La Goma Elástica")
        hull = cv2.convexHull(all_points_rot)

        # Crear máscara sólida final
        mask_final = np.zeros_like(mask_rot)
        cv2.drawContours(mask_final, [hull], 0, 255, -1)  # Rellenar huecos

        # Limpiar bordes
        mask_final = cv2.erode(mask_final, kernel, iterations=1)

        # Aplicar máscara a la imagen recta
        result_masked = cv2.bitwise_and(img_rotated, img_rotated, mask=mask_final)

        # Recorte final (Bounding Box del Hull)
        x, y, w_rect, h_rect = cv2.boundingRect(hull)
        final_crop = result_masked[y:y + h_rect, x:x + w_rect]
    else:
        final_crop = img_rotated  # Fallback

    # --- VISUALIZACIÓN ---
    plt.figure(figsize=(15, 6))

    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("1. Original (Posiblemente Inclinada)")
    plt.axis('off')

    plt.subplot(1, 3, 2)
    # Mostramos la máscara rotada para ver que ahora está recta
    plt.imshow(mask_rot, cmap='gray')
    plt.title(f"2. Enderezada ({angle:.1f}°) + Detección")
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(final_crop, cv2.COLOR_BGR2RGB))
    plt.title("3. Recorte Final (Recto + Completo)")
    plt.axis('off')

    plt.tight_layout()
    plt.show()


# --- EJECUCIÓN ---
if __name__ == "__main__":
    crop_straighten_convex('../images/resistenciaRot.jpg')
