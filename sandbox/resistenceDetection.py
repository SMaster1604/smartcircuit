import cv2
import matplotlib.pyplot as plt
import numpy as np


# ==========================================
# 1. K-MEANS SELECTIVO (Antibrillo)
# ==========================================
def get_dominant_color_kmeans(roi):
    """
    Busca 2 clusters y se queda con el más oscuro para evitar reflejos metálicos.
    """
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


# ==========================================
# 2. CLASIFICACIÓN HSV (Ajuste Dorado/Marrón)
# ==========================================
def classify_color_hsv(bgr_color):
    hsv_pixel = cv2.cvtColor(np.array([[bgr_color]]), cv2.COLOR_BGR2HSV)[0][0]
    h, s, v = int(hsv_pixel[0]), int(hsv_pixel[1]), int(hsv_pixel[2])

    # --- Debugging ---
    # Descomenta para ver los valores exactos si falla
    # print(f"H:{h} S:{s} V:{v} (Color BGR: {bgr_color})")

    # 1. Zona Muy Oscura (Negro puro)
    if v < 80:
        if s < 60:
            return "negro", 0  # Negro mate
        else:
            return "marron", 1  # Negro rojizo -> Marrón

    # 2. Zona Desaturada (Grises/Blancos)
    if s < 30:
        if v > 180: return "blanco", 9
        return "gris", 8  # Plata

    # 3. Zona Cromática (Colores)

    # ROJOS (Hue rodeando 0 y 180)
    if (0 <= h < 10) or (170 <= h <= 179):
        if s > 100 and v > 100: return "rojo", 2
        return "marron", 1  # Rojo oscuro o apagado es marrón

    # --- ZONA CRÍTICA: MARRÓN vs NARANJA vs DORADO (Hue 10-35) ---
    elif 10 <= h < 35:
        # EL AJUSTE CLAVE:
        # El marrón debe ser OSCURO (V bajo). El dorado es brillante (V alto).
        # Bajamos el umbral de brillo para que sea marrón.

        # Si es el rango más rojizo del naranja (10-20)
        if h < 20:
            if v < 130: return "marron", 1
            return "naranja", 3
        # Si es el rango más amarillento (20-35, donde suele caer el dorado)
        else:
            # Aquí el marrón es muy raro, suele ser dorado o amarillo.
            # Si es muy brillante es amarillo, si es medio es "posible dorado"
            if v < 120 and s > 100: return "marron", 1  # Caso raro de marrón amarillento
            return "amarillo", 4  # El dorado caerá aquí visualmente

    # RESTO DE COLORES
    elif 35 <= h < 85:
        return "verde", 5
    elif 85 <= h < 130:
        return "azul", 6
    elif 130 <= h < 165:
        return "violeta", 7
    elif 165 <= h < 170:
        return "violeta", 7

    return "desconocido", -1


# ==========================================
# 3. LÓGICA Y CÁLCULO
# ==========================================
def calculate_resistor_value(bands):
    if len(bands) < 3: return "Error"

    # Detectar si está al revés por la primera banda
    # Si empieza por metales, gris (plata mal detectada) o amarillo (dorado mal detectado)
    if bands[0] in ["dorado", "plateado", "gris", "amarillo"]:
        # Doble chequeo: si es amarillo, la última banda NO debe ser tolerancia estándar
        # Esto evita girar una resistencia que empiece por amarillo real (ej: 47k)
        if bands[0] == "amarillo" and bands[-1] not in ["dorado", "plateado"]:
            pass  # No girar, es un amarillo real al principio
        else:
            print(">> Lógica: Posible resistencia invertida. Girando...")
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
        elif mult_color in ["plateado", "gris"]:
            multiplier = 0.01
        else:
            exponent = colors_map.get(mult_color, 0)
            multiplier = 10 ** exponent

        val = ((digit1 * 10) + digit2) * multiplier

        if val >= 1000000: return f"{val / 1000000:.2f} MΩ"
        if val >= 1000: return f"{val / 1000:.2f} kΩ"
        return f"{val:.2f} Ω"
    except:
        return "Error"


# ==========================================
# 4. MAIN VISUAL
# ==========================================
def main():
    image_path = r'../images/prueba_resistencia.png'
    x_peaks = [350, 420, 520, 620]

    img = cv2.imread(image_path)
    if img is None:
        print("Creando dummy... (Simulando tu caso difícil)")
        img = np.zeros((100, 800, 3), dtype=np.uint8)
        # CASO REAL DIFICIL (Al revés): Dorado, Naranja, Negro, Marrón
        # Dorado: Naranja brillante metálico (BGR: 50, 180, 220)
        cv2.rectangle(img, (340, 0), (360, 100), (50, 180, 220), -1)
        # Naranja: Naranja estándar (BGR: 0, 165, 255)
        cv2.rectangle(img, (410, 0), (430, 100), (0, 165, 255), -1)
        # Negro: Negro con algo de brillo (BGR: 40, 40, 40)
        cv2.rectangle(img, (510, 0), (530, 100), (40, 40, 40), -1)
        # Marrón: Rojo oscuro apagado (BGR: 30, 40, 100)
        cv2.rectangle(img, (610, 0), (630, 100), (30, 40, 100), -1)

    img_display = img.copy()
    detected_names_visual = []  # Nombres visuales (lo que dice HSV)
    detected_names_final = []  # Nombres corregidos por contexto

    fig = plt.figure(figsize=(14, 8))
    ax_main = plt.subplot2grid((2, 4), (0, 0), colspan=4)
    axes_details = [plt.subplot2grid((2, 4), (1, i)) for i in range(4)]

    for i, x in enumerate(x_peaks):
        h_img, w_img, _ = img.shape
        y_margin = int(h_img * 0.25)
        roi = img[y_margin: h_img - y_margin, max(0, x - 12): min(w_img, x + 12)]

        # 1. Obtener color (K-means oscuro)
        color_bgr = get_dominant_color_kmeans(roi)
        # 2. Clasificar visualmente (HSV estricto)
        visual_name, _ = classify_color_hsv(color_bgr)

        detected_names_visual.append(visual_name)

        # 3. CORRECCIÓN DE CONTEXTO (El Cerebro)
        final_name = visual_name
        is_edge_band = (i == 0 or i == len(x_peaks) - 1)

        if is_edge_band:
            # Si en los extremos vemos amarillo, naranja o un marrón "dudoso"...
            # Es casi seguro que es la banda DORADA de tolerancia.
            if visual_name in ["amarillo", "naranja"]:
                final_name = "dorado"
            # Si vemos gris o blanco en extremos, es plata.
            elif visual_name in ["gris", "blanco"]:
                final_name = "plateado"

        detected_names_final.append(final_name)

        # --- Visualización ---
        # Usamos el nombre FINAL corregido para mostrarlo
        cv2.circle(img_display, (x, int(h_img / 2)), 25, (int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2])), -1)
        cv2.circle(img_display, (x, int(h_img / 2)), 27, (255, 255, 255), 2)
        cv2.putText(img_display, final_name, (x - 25, int(h_img / 2) - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 2)

        swatch = np.zeros((50, 50, 3), dtype=np.uint8)
        swatch[:] = color_bgr
        ax = axes_details[i]
        ax.imshow(cv2.cvtColor(swatch, cv2.COLOR_BGR2RGB))
        # Mostramos qué detectó el ojo (HSV) vs qué decidió el cerebro (Final)
        ax.set_title(f"HSV: {visual_name.upper()}\nFinal: {final_name.upper()}", fontsize=9)
        ax.axis('off')

        ins = ax.inset_axes([0.35, 0.35, 0.3, 0.3])
        ins.imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        ins.axis('off')

    # Cálculo final usando la lista corregida
    final_result_text = calculate_resistor_value(detected_names_final)

    img_display_rgb = cv2.cvtColor(img_display, cv2.COLOR_BGR2RGB)
    ax_main.imshow(img_display_rgb)
    ax_main.set_title(f"Bandas Detectadas: {detected_names_final}\nResultado: {final_result_text}",
                      fontsize=16, color='blue', fontweight='bold')
    ax_main.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
