import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from sklearn.neighbors import KNeighborsClassifier
from typing import List, Tuple

# Asegúrate de que esta ruta coincida con tu estructura
from components.Resistor import Resistor


class VisionSystem:
    def __init__(self):
        # 1. Inicializar y Entrenar el KNN al arrancar
        self.knn = KNeighborsClassifier(n_neighbors=3)
        self._train_knn()

        # 2. Mapas de valores (Claves son strings puros)
        self.COLOR_TO_DIGIT = {
            "negro": 0, "marron": 1, "rojo": 2, "naranja": 3, "amarillo": 4,
            "verde": 5, "azul": 6, "violeta": 7, "gris": 8, "blanco": 9
        }
        self.MULTIPLIER_MAP = {
            "negro": 1, "marron": 10, "rojo": 100, "naranja": 1_000,
            "amarillo": 10_000, "verde": 100_000, "azul": 1_000_000,
            "violeta": 10_000_000, "gris": 0.01, "dorado": 0.1, "plateado": 0.01
        }
        self.TOLERANCE_MAP = {
            "marron": 1.0, "rojo": 2.0, "verde": 0.5, "azul": 0.25,
            "violeta": 0.1, "gris": 0.05, "dorado": 5.0, "plateado": 10.0
        }

    def _train_knn(self):
        """Entrena el modelo con muestras de color reales (BGR)."""
        training_data = {
            "negro": [[20, 20, 20], [40, 40, 40], [10, 10, 10], [60, 60, 60]],
            "marron": [[30, 40, 70], [40, 60, 100], [50, 70, 120], [20, 30, 60]],
            "rojo": [[40, 40, 180], [60, 60, 220], [30, 30, 150], [80, 80, 200]],
            "naranja": [[20, 100, 230], [50, 130, 240], [0, 80, 200]],
            "amarillo": [[80, 220, 220], [100, 240, 240], [50, 200, 200]],
            "verde": [[60, 160, 60], [80, 200, 80], [40, 120, 40]],
            "azul": [[180, 80, 40], [220, 100, 60], [150, 50, 20]],
            "violeta": [[120, 40, 90], [140, 50, 100], [100, 30, 80]],
            "gris": [[128, 128, 128], [150, 150, 150], [100, 100, 100]],
            "blanco": [[230, 230, 230], [255, 255, 255], [200, 200, 200]],
            "dorado": [[30, 120, 160], [40, 140, 180], [20, 100, 140]],
            "plateado": [[180, 180, 180], [160, 160, 160]]
        }
        X, y = [], []
        for label, colors in training_data.items():
            for color in colors:
                X.append(color)
                # Forzamos string aquí también por seguridad
                y.append(str(label))
        self.knn.fit(X, y)

    # ==========================================
    # METODO PRINCIPAL
    # ==========================================
    def process_image(self, image_path: str, debug_mode: bool = False) -> Resistor:
        original_img = cv2.imread(image_path)
        if original_img is None:
            raise FileNotFoundError(f"No se pudo cargar la imagen: {image_path}")

        # 1. Preprocesamiento, Mejora y Recorte Geométrico
        try:
            crop_img, debug_imgs = self._extract_resistor_image(original_img)
        except ValueError as e:
            raise ValueError(f"Error en geometría: {e}")

        if crop_img is None or crop_img.shape[1] < 10:
            raise ValueError("No se pudo detectar una resistencia clara.")

        # 2. Detección de Bandas (Con filtro anti-ruido y ordenamiento)
        peaks, profile = self._find_bands_locations(crop_img)
        if len(peaks) < 3:
            raise ValueError(f"Se detectaron muy pocas bandas ({len(peaks)}).")

        # 3. Clasificación de Color (KNN + Heurísticas)
        detected_colors = []
        h_crop, w_crop = crop_img.shape[:2]
        out_img = crop_img.copy() if debug_mode else None

        for x in peaks:
            # ROI de 6px alrededor del pico
            x_start = max(0, int(x - 3))
            x_end = min(w_crop, int(x + 3))
            roi = crop_img[int(h_crop * 0.25):int(h_crop * 0.75), x_start:x_end]

            # Obtener color dominante
            color_bgr = self._get_dominant_color_kmeans(roi)

            # PREDICCIÓN KNN (AQUÍ ESTÁ LA SOLUCIÓN DEL NP.STR_)
            prediction = self.knn.predict([color_bgr])[0]
            label = str(prediction)  # <--- CASTING A STRING PYTHON PURO

            # CORRECCIONES EXPERTAS (Fixes comunes)
            label = self._disambiguate_silver_gold(color_bgr, label)
            label = self._disambiguate_brown_violet(color_bgr, label)
            label = self._disambiguate_yellow_gold(color_bgr, label)

            detected_colors.append(label)

        # 4. Cálculo final
        final_colors = self._correct_impossible_colors(detected_colors)
        ohms, tolerance = self._calculate_resistor_values(final_colors)

        # 5. Debug
        if debug_mode:
            self._show_debug_plot(out_img, profile, peaks, ohms, tolerance, final_colors)

        return Resistor(
            id=-1,
            value=ohms,
            tolerance=tolerance,
            colors=final_colors
        )

    # ==========================================
    # LÓGICA DE PROCESAMIENTO DE IMAGEN
    # ==========================================
    def _extract_resistor_image(self, img):
        debug_imgs = {}

        # A. Balance de Blancos y Gamma
        img_wb = self._apply_white_balance(img)
        img_corr = self._adjust_gamma(img_wb, gamma=1.2)
        debug_imgs['corrected'] = img_corr

        # B. Máscara HSV
        hsv = cv2.cvtColor(img_corr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 10, 50]), np.array([180, 255, 255]))
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return None, debug_imgs

        c = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(c)
        (center), (w, h), angle = rect

        # C. Forzar horizontalidad
        if w < h:
            angle += 90
            w, h = h, w

        img_rotated = self._rotate_image(img_corr, angle)
        mask_rotated = self._rotate_image(mask, angle)

        # D. Recorte fino
        final_crop = self._crop_leads_by_thickness(img_rotated, mask_rotated)

        return final_crop, debug_imgs

    def _find_bands_locations(self, crop_img):
        if crop_img is None: return [], []
        h, w = crop_img.shape[:2]

        strip = crop_img[int(h * 0.3):int(h * 0.7), :]
        strip_lab = cv2.cvtColor(strip, cv2.COLOR_BGR2LAB)
        body_color = np.median(strip_lab.reshape(-1, 3), axis=0)

        diffs = []
        for x in range(strip_lab.shape[1]):
            col = strip_lab[:, x, :]
            dist = np.linalg.norm(col - body_color, axis=1)
            diffs.append(np.mean(dist))

        profile = np.array(diffs)
        profile = cv2.GaussianBlur(profile.reshape(1, -1), (9, 9), 0)[0]

        mi, ma = np.min(profile), np.max(profile)
        if ma - mi > 0:
            profile_norm = (profile - mi) / (ma - mi) * 255
        else:
            profile_norm = profile

        peaks, properties = find_peaks(profile_norm, distance=w / 15, prominence=15)

        # --- FILTRO ANTI-RUIDO ---
        if len(peaks) > 4:
            prominences = properties["prominences"]
            top_indices = np.argsort(prominences)[-4:]
            peaks = np.sort(peaks[top_indices])
        else:
            peaks = np.sort(peaks)  # Asegurar orden Izq->Der

        return peaks, profile_norm

    # ==========================================
    # CÁLCULOS Y CORRECCIONES
    # ==========================================
    def _calculate_resistor_values(self, bands: List[str]) -> Tuple[float, float]:
        if len(bands) < 3: return 0.0, 0.0

        try:
            # Tolerancia por defecto
            tolerance = 20.0

            # Copia de trabajo para no modificar la original
            working_bands = list(bands)

            # Lógica estándar de 4 bandas
            # La última suele ser tolerancia si está en el mapa de tolerancias
            if len(working_bands) >= 4:
                if working_bands[-1] in self.TOLERANCE_MAP:
                    tolerance = self.TOLERANCE_MAP.get(working_bands[-1], 20.0)
                    working_bands.pop()  # Quitamos la banda de tolerancia

            # Si después de quitar la tolerancia nos quedan menos de 2 bandas, algo va mal
            if len(working_bands) < 2: return 0.0, 0.0

            # Extracción de valores (Usando .get con default 0 y 1.0)
            digit1 = self.COLOR_TO_DIGIT.get(working_bands[0], 0)
            digit2 = self.COLOR_TO_DIGIT.get(working_bands[1], 0)

            # Si queda una tercera banda, es el multiplicador
            multiplier = 1.0
            if len(working_bands) >= 3:
                mult_color = working_bands[2]
                multiplier = self.MULTIPLIER_MAP.get(mult_color, 1.0)

            value_ohms = ((digit1 * 10) + digit2) * multiplier
            return float(value_ohms), float(tolerance)

        except Exception as e:
            print(f"Error cálculo: {e}")
            return 0.0, 0.0

    def _correct_impossible_colors(self, bands: List[str]) -> List[str]:
        if not bands: return bands
        # Si empieza por metal, girar
        if bands[0] in ["dorado", "plateado"] and bands[-1] not in ["dorado", "plateado"]:
            return bands[::-1]
        # Si empieza por dorado (error común), girar
        if bands[0] == "dorado":
            if len(bands) > 1 and bands[1] not in ["dorado", "plateado"]:
                return bands[::-1]
            bands[0] = "amarillo"  # Fix heurístico
        return bands

    # ==========================================
    # HEURÍSTICAS DE COLOR (FIXES)
    # ==========================================
    def _disambiguate_silver_gold(self, bgr, label):
        if label not in ["plateado", "gris", "blanco"]: return label
        hsv = cv2.cvtColor(np.array([[bgr]], dtype=np.uint8), cv2.COLOR_BGR2HSV)[0][0]
        if hsv[1] > 40: return "dorado"
        return label

    def _disambiguate_brown_violet(self, bgr, label):
        if label not in ["marron", "violeta", "negro"]: return label
        hsv = cv2.cvtColor(np.array([[bgr]], dtype=np.uint8), cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = hsv
        if v < 50:  # Muy oscuro
            b, g, r = bgr
            if int(b) > int(g) + 10: return "violeta"
            return "negro" if label == "negro" else "marron"
        return label

    def _disambiguate_yellow_gold(self, bgr, label):
        if label != "amarillo": return label
        b, g, r = bgr
        pixel = np.array([[bgr]], dtype=np.uint8)
        h, s, v = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0][0]
        if v < 180: return "dorado"
        if int(r) - int(g) > 40: return "dorado"
        return "amarillo"

    def _get_dominant_color_kmeans(self, roi):
        if roi.size == 0: return np.array([0, 0, 0], dtype=np.uint8)
        h = roi.shape[0]
        center_roi = roi[int(h * 0.35):int(h * 0.65), :]
        if center_roi.size == 0: center_roi = roi

        data = center_roi.reshape((-1, 3)).astype(np.float32)
        dominant = np.median(data, axis=0).astype(np.uint8)
        return dominant

    # ==========================================
    # UTILIDADES
    # ==========================================
    def _apply_white_balance(self, img):
        result = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        avg_a = np.average(result[:, :, 1])
        avg_b = np.average(result[:, :, 2])
        result[:, :, 1] = result[:, :, 1] - ((avg_a - 128) * (result[:, :, 0] / 255.0) * 1.1)
        result[:, :, 2] = result[:, :, 2] - ((avg_b - 128) * (result[:, :, 0] / 255.0) * 1.1)
        return cv2.cvtColor(result, cv2.COLOR_LAB2BGR)

    def _adjust_gamma(self, image, gamma=1.0):
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(image, table)

    def _rotate_image(self, image, angle):
        image_center = tuple(np.array(image.shape[1::-1]) / 2)
        rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
        abs_cos = abs(rot_mat[0, 0])
        abs_sin = abs(rot_mat[0, 1])
        bound_w = int(image.shape[0] * abs_sin + image.shape[1] * abs_cos)
        bound_h = int(image.shape[0] * abs_cos + image.shape[1] * abs_sin)
        rot_mat[0, 2] += bound_w / 2 - image_center[0]
        rot_mat[1, 2] += bound_h / 2 - image_center[1]
        return cv2.warpAffine(image, rot_mat, (bound_w, bound_h), flags=cv2.INTER_LINEAR)

    def _crop_leads_by_thickness(self, img_rot, mask_rot):
        h, w = mask_rot.shape
        vertical_profile = np.sum(mask_rot, axis=0) / 255
        max_height = np.max(vertical_profile)
        threshold = max_height * 0.50

        indices = np.where(vertical_profile > threshold)[0]
        if len(indices) == 0: return img_rot

        x_start, x_end = indices[0], indices[-1]
        shrink_px = int((x_end - x_start) * 0.05)
        x_start = min(w, x_start + shrink_px)
        x_end = max(0, x_end - shrink_px)

        contours, _ = cv2.findContours(mask_rot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        y, h_rect = 0, h
        if contours:
            c = max(contours, key=cv2.contourArea)
            _, y_r, _, h_r = cv2.boundingRect(c)
            y, h_rect = y_r, h_r

        if x_end <= x_start: return img_rot
        return img_rot[y:y + h_rect, x_start:x_end]

    def _show_debug_plot(self, out_img, profile, peaks, ohms, tolerance, colors):
        plt.figure(figsize=(10, 8))
        plt.subplot(2, 1, 1)
        plt.imshow(cv2.cvtColor(out_img, cv2.COLOR_BGR2RGB))
        plt.title(f"Val: {ohms} Ohms ±{tolerance}% | Colores: {colors}")
        plt.axis("off")
        plt.subplot(2, 1, 2)
        plt.plot(profile)
        plt.plot(peaks, profile[peaks], "x", color='red')
        plt.title("Perfil de color y Picos detectados")
        plt.tight_layout()
        plt.show()