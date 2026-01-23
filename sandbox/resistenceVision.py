import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks


# ==========================================
# 1. UTILIDADES (ROTACIÓN Y COLOR)
# ==========================================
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


def get_dominant_color_kmeans(roi):
    """ Busca color más oscuro (anti-brillo) """
    if roi.size == 0: return np.array([0, 0, 0], dtype=np.uint8)
    data = roi.reshape((-1, 3))
    data = np.float32(data)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    try:
        k = 2
        ret, label, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        brightness = [np.sum(c) for c in centers]
        darker_index = np.argmin(brightness)
        return np.uint8(centers[darker_index])
    except:
        return np.mean(data, axis=0).astype(np.uint8)


def classify_color_knn(bgr_color):
    """
    Clasificador por Distancia (Nearest Neighbor).
    Compara el color detectado con una tabla de colores 'ideales' de resistencias.
    """
    # Convertimos a HSV (Mejor para separar color de brillo)
    hsv = cv2.cvtColor(np.array([[bgr_color]]), cv2.COLOR_BGR2HSV)[0][0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])

    # --- FILTRO 1: ACHROMÁTICOS (Sin color) ---
    # Si la saturación es muy baja, solo puede ser Negro, Gris, Blanco o Plateado
    if s < 40:  # Umbral de gris
        if v < 80: return "negro", 0
        if v > 180: return "blanco", 9  # O plateado si está al final
        return "gris", 8  # Posible plata

    # --- FILTRO 2: NEGRO/MARRÓN OSCURO ---
    # El negro a veces tiene ruido de color, pero su brillo es nulo
    if v < 60: return "negro", 0

    # --- FILTRO 3: COMPARACIÓN POR DISTANCIA (HUE) ---
    # Tabla de Hue ideal (aprox) para OpenCV (0-180)
    # Marron: 10, Rojo: 175/5, Naranja: 15, Amarillo: 30, Verde: 60, Azul: 100, Violeta: 150

    # Ajuste especial: El marrón y el rojo se parecen. Usamos brillo para desempatar.
    if (0 <= h < 10) or (170 <= h <= 180):
        if v < 150: return "marron", 1
        return "rojo", 2

    # Ajuste especial: Naranja vs Dorado vs Amarillo
    if 10 <= h < 35:
        if h < 18:
            return "naranja", 3  # Más rojizo
        else:
            # Amarillo vs. Dorado: El dorado es "sucio" (menos S, menos V)
            if s < 100 or v < 100: return "dorado", -1  # Tolerancia
            return "amarillo", 4

    if 35 <= h < 85: return "verde", 5
    if 85 <= h < 130: return "azul", 6
    if 130 <= h < 165: return "violeta", 7
    if 165 <= h < 170: return "violeta", 7

    return "desconocido", -1

def calculate_resistor_value(bands):
    if len(bands) < 3: return "Error: <3 bandas"

    # Lógica de giro por tolerancia
    if bands[0] in ["dorado", "plateado", "gris", "amarillo"] and bands[-1] not in ["dorado", "plateado"]:
        if bands[0] == "dorado" or bands[0] == "plateado":
            bands = bands[::-1]

    colors_map = {
        "negro": 0, "marron": 1, "rojo": 2, "naranja": 3, "amarillo": 4,
        "verde": 5, "azul": 6, "violeta": 7, "gris": 8, "blanco": 9,
        "dorado": -1, "plateado": -2
    }
    try:
        digit1 = colors_map.get(bands[0], 0)
        digit2 = colors_map.get(bands[1], 0)
        mult_color = bands[2]
        if mult_color == "dorado":
            multiplier = 0.1
        elif mult_color == "plateado":
            multiplier = 0.01
        else:
            multiplier = 10 ** colors_map.get(mult_color, 0)
        val = ((digit1 * 10) + digit2) * multiplier
        if val >= 1e6: return f"{val / 1e6:.2f} MΩ"
        if val >= 1e3: return f"{val / 1e3:.2f} kΩ"
        return f"{val:.2f} Ω"
    except:
        return "Error Cálculo"


# ==========================================
# 2. PROCESAMIENTO VISUAL (Con Debug)
# ==========================================
def process_resistor_image(img):
    """
    Devuelve el recorte final Y un diccionario con las imágenes intermedias
    para poder visualizarlas después.
    """
    debug_images = {}
    debug_images['1_original'] = img.copy()

    # --- PASO 1: MÁSCARA ---
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_beige = np.array([5, 30, 80])
    upper_beige = np.array([40, 180, 255])
    mask = cv2.inRange(hsv, lower_beige, upper_beige)
    debug_images['2_mask'] = mask.copy()

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None, 0, debug_images

    # --- PASO 2: ÁNGULO ---
    all_points = np.vstack(contours)
    rect = cv2.minAreaRect(all_points)
    (center), (w, h), angle = rect
    if w < h: angle += 90
    print(f"DEBUG: Ángulo detectado: {angle:.2f}°")

    # --- PASO 3: ROTACIÓN ---
    img_rotated = rotate_image(img, angle)
    debug_images['3_rotated'] = img_rotated.copy()

    # --- PASO 4: REFINAMIENTO Y CONVEX HULL ---
    hsv_rot = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2HSV)
    mask_rot = cv2.inRange(hsv_rot, lower_beige, upper_beige)
    kernel = np.ones((5, 5), np.uint8)
    mask_rot = cv2.morphologyEx(mask_rot, cv2.MORPH_CLOSE, kernel)  # Unir huecos

    contours_rot, _ = cv2.findContours(mask_rot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours_rot: return img_rotated, angle, debug_images

    all_points_rot = np.vstack(contours_rot)
    hull = cv2.convexHull(all_points_rot)

    # Dibujar el Hull sobre una imagen limpia para ver qué detectó
    hull_debug = img_rotated.copy()
    cv2.drawContours(hull_debug, [hull], -1, (0, 255, 0), 2)
    debug_images['4_hull'] = hull_debug

    x, y, w_rect, h_rect = cv2.boundingRect(hull)
    margin = 2
    final_crop = img_rotated[y + margin: y + h_rect - margin, x + margin: x + w_rect - margin]
    debug_images['5_crop'] = final_crop.copy()

    return final_crop, angle, debug_images


def find_bands_locations(crop_img):
    """
    V4: Escáner Diferencial.
    1. Calcula el color mediano de la imagen (el cuerpo beige).
    2. Calcula la 'Distancia Euclidiana' de cada columna respecto a ese beige.
    3. Cualquier cosa diferente al beige genera un pico.
    """
    if crop_img is None or crop_img.size == 0: return [], []

    h, w = crop_img.shape[:2]

    # 1. Obtenemos el "Color Base" (Mediana de la franja central)
    # Usamos la mediana porque ignora las bandas (que son minoría)
    y_start, y_end = int(h * 0.3), int(h * 0.7)
    strip = crop_center = crop_img[y_start:y_end, int(w * 0.1):int(w * 0.9)]  # Ignoramos bordes

    # Convertimos a LAB (Luminosidad, A, B) porque mide mejor la distancia de color que RGB/HSV
    strip_lab = cv2.cvtColor(strip, cv2.COLOR_BGR2LAB)

    # Calculamos la mediana de cada canal (este es el color "Beige Ideal" de ESTA resistencia)
    L_med = np.median(strip_lab[:, :, 0])
    A_med = np.median(strip_lab[:, :, 1])
    B_med = np.median(strip_lab[:, :, 2])
    body_color = np.array([L_med, A_med, B_med])

    # 2. Calculamos la diferencia de cada columna respecto al cuerpo
    diffs = []
    for x in range(strip_lab.shape[1]):
        col = strip_lab[:, x, :]  # Toda la columna vertical
        # Distancia Euclidiana promedio de esta columna vs. el color cuerpo
        dist = np.linalg.norm(col - body_color, axis=1)
        diffs.append(np.mean(dist))

    profile = np.array(diffs)

    # 3. Limpieza y Normalización
    # Suavizamos la señal para quitar ruido de grano
    profile = cv2.GaussianBlur(profile.reshape(1, -1), (5, 5), 0)[0]

    # Normalizamos 0-255
    if np.max(profile) - np.min(profile) == 0: return [], profile
    profile_norm = (profile - np.min(profile)) / (np.max(profile) - np.min(profile)) * 255

    # 4. Encontrar Picos (Bandas)
    # Prominence 20: Debe diferenciarse al menos un 10% del fondo
    peaks, _ = find_peaks(profile_norm, distance=w / 14, prominence=20)

    # Ajustar coordenadas (sumamos el margen izquierdo que recortamos al principio si aplica)
    # En este caso usamos w*0.1 arriba, así que ajustamos:
    peaks = peaks + int(w * 0.1)

    # Rellenamos el perfil para visualizarlo completo
    full_profile = np.pad(profile_norm, (int(w * 0.1), w - len(profile) - int(w * 0.1)), 'constant')

    return peaks, full_profile


def preprocess_enhance_image(img):
    """
    Aplica una cadena de mejoras para facilitar la detección de bandas:
    1. Filtro Bilateral: Quita ruido manteniendo bordes.
    2. CLAHE: Nivela la iluminación (quita sombras).
    3. Saturation Boost: Hace que los colores 'exploten' (útil para amarillo vs. beige).
    """
    if img is None: return img

    # 1. FILTRO BILATERAL (Denoising inteligente)
    # d=9: Diámetro del vecindario
    # sigmaColor=75: Cuán diferentes deben ser los colores para mezclarse
    # sigmaSpace=75: Cuán lejanos pueden estar los píxeles
    filtered = cv2.bilateralFilter(img, 9, 75, 75)

    # 2. CLAHE (Ecualización de Histograma Adaptativo) en canal Luminosidad
    # Pasamos a LAB (Luminosidad, A, B)
    lab = cv2.cvtColor(filtered, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Aplicamos CLAHE solo al canal L (Luz)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)

    # Unimos de nuevo
    limg = cv2.merge((cl, a, b))
    enhanced_light = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    # 3. SATURATION BOOST (Para separar Amarillo de Beige)
    # Pasamos a HSV
    hsv = cv2.cvtColor(enhanced_light, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Multiplicamos la saturación por 1.5 (o más)
    s = s.astype(np.float32) * 1.5
    s = np.clip(s, 0, 255).astype(np.uint8)  # Limitamos a 255

    # Unimos de nuevo
    final_hsv = cv2.merge((h, s, v))
    final_img = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)

    return final_img


# ==========================================
# 3. MAIN CON VISUALIZACIÓN DE PASOS
# ==========================================
def main():
    # CAMBIA ESTO POR LA IMAGEN QUE TE ESTÉ DANDO PROBLEMAS
    image_path = r'../images/resistenciaRot.jpg'

    original_img = cv2.imread(image_path)
    if original_img is None:
        print("Error: No se encontró la imagen.")
        return

    # ---------------------------------------------------------
    # PASO 1: GEOMETRÍA (Recorte y Enderezado)
    # ---------------------------------------------------------
    print("1. Procesando imagen (Recorte y Geometría)...")
    crop_img, angle, debug_imgs = process_resistor_image(original_img)

    if crop_img is None or crop_img.size == 0:
        print("Error: Falló el recorte de la resistencia.")
        return

    # ---------------------------------------------------------
    # PASO 2: MEJORA DE IMAGEN (Para el Clasificador)
    # ---------------------------------------------------------
    print("2. Generando imagen realzada (para clasificación)...")
    enhanced_img = preprocess_enhance_image(crop_img)
    debug_imgs['6_enhanced'] = enhanced_img

    # ---------------------------------------------------------
    # PASO 3: ESCANER DE BANDAS (Usando Imagen NATURAL)
    # ---------------------------------------------------------
    print("3. Escaneando bandas (Diferencial respecto al cuerpo)...")

    # ¡OJO! Aquí usamos 'crop_img' (natural), NO la enhanced.
    # El escáner V4 necesita el color beige real para calcular diferencias.
    x_peaks, profile = find_bands_locations(crop_img)

    detected_names = []
    h_crop, w_crop = crop_img.shape[:2]

    # ---------------------------------------------------------
    # PASO 4: CLASIFICACIÓN DE COLORES
    # ---------------------------------------------------------
    for i, x in enumerate(x_peaks):
        # ROI estrecho para no pillar bordes difusos
        roi_width = int(w_crop * 0.04)
        x1, x2 = max(0, int(x - roi_width)), min(w_crop, int(x + roi_width))

        # ¡TRUCO! Detectamos DÓNDE están las bandas usando la imagen Natural,
        # pero LEEMOS EL COLOR usando la imagen Realzada (Enhanced).
        roi_enhanced = enhanced_img[int(h_crop * 0.25):int(h_crop * 0.75), x1:x2]

        # Extraemos color promedio
        color_bgr = get_dominant_color_kmeans(roi_enhanced)

        # Usamos el clasificador KNN (Más robusto)
        # Si no tienes esta función, cambia a 'classify_color_hsv'
        visual_name, _ = classify_color_knn(color_bgr)

        # Lógica de Contexto (Bordes)
        final_name = visual_name
        if i == len(x_peaks) - 1:  # Última banda
            if visual_name == "amarillo": final_name = "dorado"
            if visual_name in ["blanco", "gris"]: final_name = "plateado"

        detected_names.append(final_name)

        # Dibujamos marcas verdes en la imagen final
        cv2.circle(crop_img, (int(x), int(h_crop / 2)), 5, (0, 255, 0), -1)

    # Cálculo Final
    result_text = calculate_resistor_value(detected_names)
    print(f"RESULTADO FINAL: {result_text} (Bandas: {detected_names})")

    # =============================================
    # VISUALIZACIÓN COMPLETA
    # =============================================
    plt.figure(figsize=(16, 8))

    # 1. Original
    plt.subplot(2, 4, 1)
    plt.imshow(cv2.cvtColor(debug_imgs['1_original'], cv2.COLOR_BGR2RGB))
    plt.title("1. Entrada Original")
    plt.axis('off')

    # 2. Máscara Detección
    plt.subplot(2, 4, 2)
    plt.imshow(debug_imgs['2_mask'], cmap='gray')
    plt.title("2. Detección Cuerpo")
    plt.axis('off')

    # 3. Rotada
    plt.subplot(2, 4, 3)
    if '3_rotated' in debug_imgs:
        plt.imshow(cv2.cvtColor(debug_imgs['3_rotated'], cv2.COLOR_BGR2RGB))
        plt.title(f"3. Rotada ({angle:.1f}°)")
    plt.axis('off')

    # 4. Geometría (Hull)
    plt.subplot(2, 4, 4)
    if '4_hull' in debug_imgs:
        plt.imshow(cv2.cvtColor(debug_imgs['4_hull'], cv2.COLOR_BGR2RGB))
        plt.title("4. Recorte Hull")
    plt.axis('off')

    # 5. Gráfica del Escáner (Abajo Izquierda)
    ax_graph = plt.subplot2grid((2, 4), (1, 0), colspan=2)
    ax_graph.plot(profile, color='k', label='Distancia al Beige')
    ax_graph.plot(x_peaks, profile[x_peaks], "rx", label='Picos Detectados')
    ax_graph.set_title("5. Escáner Diferencial (Picos = No Beige)")
    ax_graph.legend()

    # 6. Imagen Mejorada (Abajo Centro)
    ax_enh = plt.subplot2grid((2, 4), (1, 2))
    ax_enh.imshow(cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2RGB))
    ax_enh.set_title("6. Visión para Color\n(Saturada)")
    ax_enh.axis('off')

    # 7. Resultado Final (Abajo Derecha)
    ax_res = plt.subplot2grid((2, 4), (1, 3))
    ax_res.imshow(cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB))
    ax_res.set_title(f"7. RESULTADO:\n{result_text}\n{detected_names}",
                     fontsize=11, color='blue', fontweight='bold')
    ax_res.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()