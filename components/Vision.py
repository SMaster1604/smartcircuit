import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from typing import List, Tuple, Optional
from models import Resistor  # Asegúrate de que models.py existe en la raíz


class VisionSystem:
    def __init__(self):
        # Mapeos de colores a valores numéricos
        self.COLOR_MAP = {
            "negro": 0, "marron": 1, "rojo": 2, "naranja": 3, "amarillo": 4,
            "verde": 5, "azul": 6, "violeta": 7, "gris": 8, "blanco": 9
        }
        self.MULTIPLIER_MAP = {
            "negro": 1, "marron": 10, "rojo": 100, "naranja": 1_000,
            "amarillo": 10_000, "verde": 100_000, "azul": 1_000_000,
            "violeta": 10_000_000, "gris": 0.01, "gold": 0.1, "dorado": 0.1,
            "silver": 0.01, "plateado": 0.01
        }
        self.TOLERANCE_MAP = {
            "marron": 1, "rojo": 2, "verde": 0.5, "azul": 0.25,
            "violeta": 0.1, "gris": 0.05, "dorado": 5, "plateado": 10
        }

    def process_image(self, image_path: str, debug_mode: bool = False) -> Resistor:
        """
        Método Principal: Recibe ruta de imagen, devuelve Objeto Resistor.
        Lanza Exception si falla la detección.
        """
        original_img = cv2.imread(image_path)
        if original_img is None:
            raise FileNotFoundError(f"No se pudo cargar la imagen en: {image_path}")

        # 1. Geometría y Recorte
        crop_img, angle, debug_imgs = self._extract_resistor_image(original_img)

        # Validación: Si crop_img es None o está vacío
        if crop_img is None or crop_img.size == 0:
            raise ValueError("No se detectó ninguna resistencia clara en la imagen.")

        # 2. Mejora de imagen para lectura de color
        enhanced_img = self._preprocess_enhance_image(crop_img)
        debug_imgs['enhanced'] = enhanced_img

        # 3. Escaneo de Bandas (Usando imagen natural crop_img para leer diferencias de beige)
        x_peaks, profile = self._find_bands_locations(crop_img)

        if len(x_peaks) < 3:
            raise ValueError(f"Se detectaron muy pocas bandas ({len(x_peaks)}). Se requieren al menos 3.")

        # 4. Clasificación de Color
        detected_colors = []
        h_crop, w_crop = crop_img.shape[:2]

        for i, x in enumerate(x_peaks):
            roi_width = int(w_crop * 0.04)
            x1, x2 = max(0, int(x - roi_width)), min(w_crop, int(x + roi_width))

            # Leemos el color de la imagen REALZADA (enhanced)
            roi_enhanced = enhanced_img[int(h_crop * 0.25):int(h_crop * 0.75), x1:x2]
            color_bgr = self._get_dominant_color_kmeans(roi_enhanced)

            # Clasificamos
            color_name, _ = self._classify_color_knn(color_bgr)

            # Lógica contexto (última banda suele ser tolerancia)
            if i == len(x_peaks) - 1:
                if color_name == "amarillo": color_name = "dorado"
                if color_name in ["blanco", "gris"]: color_name = "plateado"

            detected_colors.append(color_name)

        # 5. Calcular Valores Numéricos
        ohms, tolerance = self._calculate_values(detected_colors)

        # 6. Debug Opcional (Muestra gráficas si se pide)
        if debug_mode:
            self._show_debug_plot(original_img, crop_img, enhanced_img, profile, x_peaks, detected_colors, ohms)

        # 7. Retornar Objeto Resistor (ID temporal -1)
        return Resistor(
            id=-1,
            value=ohms,
            tolerance=tolerance,
            colors=detected_colors
        )

    # ==========================================
    # MÉTODOS INTERNOS (Lógica de Visión)
    # ==========================================

    def _calculate_values(self, bands: List[str]) -> Tuple[float, float]:
        if len(bands) < 3: return 0.0, 0.0

        # Invertir si empieza por dorado/plateado (lectura al revés)
        if bands[0] in ["dorado", "plateado"] and bands[-1] not in ["dorado", "plateado"]:
            bands = bands[::-1]

        try:
            digit1 = self.COLOR_MAP.get(bands[0], 0)
            digit2 = self.COLOR_MAP.get(bands[1], 0)
            multiplier_color = bands[2]
            tolerance_color = bands[3] if len(bands) > 3 else "dorado"  # Default 5%

            multiplier = self.MULTIPLIER_MAP.get(multiplier_color, 1)
            tolerance = self.TOLERANCE_MAP.get(tolerance_color, 20)  # Default 20%

            val = ((digit1 * 10) + digit2) * multiplier
            return float(val), float(tolerance)
        except Exception:
            return 0.0, 0.0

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

    def _get_dominant_color_kmeans(self, roi):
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

    def _classify_color_knn(self, bgr_color):
        hsv = cv2.cvtColor(np.array([[bgr_color]]), cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])

        if s < 40:
            if v < 80: return "negro", 0
            if v > 180: return "blanco", 9
            return "gris", 8
        if v < 60: return "negro", 0

        if (0 <= h < 10) or (170 <= h <= 180):
            if v < 150: return "marron", 1
            return "rojo", 2
        if 10 <= h < 35:
            if h < 18:
                return "naranja", 3
            else:
                if s < 100 or v < 100: return "dorado", -1
                return "amarillo", 4
        if 35 <= h < 85: return "verde", 5
        if 85 <= h < 130: return "azul", 6
        if 130 <= h < 165: return "violeta", 7
        if 165 <= h < 170: return "violeta", 7
        return "desconocido", -1

    def _extract_resistor_image(self, img):
        debug_images = {}
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_beige = np.array([5, 30, 80])
        upper_beige = np.array([40, 180, 255])
        mask = cv2.inRange(hsv, lower_beige, upper_beige)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return None, 0, {}

        all_points = np.vstack(contours)
        rect = cv2.minAreaRect(all_points)
        (center), (w, h), angle = rect
        if w < h: angle += 90

        img_rotated = self._rotate_image(img, angle)

        # Hull sobre rotada
        hsv_rot = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2HSV)
        mask_rot = cv2.inRange(hsv_rot, lower_beige, upper_beige)
        kernel = np.ones((5, 5), np.uint8)
        mask_rot = cv2.morphologyEx(mask_rot, cv2.MORPH_CLOSE, kernel)

        contours_rot, _ = cv2.findContours(mask_rot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours_rot: return img_rotated, angle, {}

        all_points_rot = np.vstack(contours_rot)
        hull = cv2.convexHull(all_points_rot)
        x, y, w_rect, h_rect = cv2.boundingRect(hull)
        margin = 2
        final_crop = img_rotated[y + margin: y + h_rect - margin, x + margin: x + w_rect - margin]

        return final_crop, angle, debug_images

    def _find_bands_locations(self, crop_img):
        if crop_img is None or crop_img.size == 0: return [], []
        h, w = crop_img.shape[:2]
        y_start, y_end = int(h * 0.3), int(h * 0.7)
        strip = crop_img[y_start:y_end, int(w * 0.1):int(w * 0.9)]

        strip_lab = cv2.cvtColor(strip, cv2.COLOR_BGR2LAB)
        L_med = np.median(strip_lab[:, :, 0])
        A_med = np.median(strip_lab[:, :, 1])
        B_med = np.median(strip_lab[:, :, 2])
        body_color = np.array([L_med, A_med, B_med])

        diffs = []
        for x in range(strip_lab.shape[1]):
            col = strip_lab[:, x, :]
            dist = np.linalg.norm(col - body_color, axis=1)
            diffs.append(np.mean(dist))

        profile = np.array(diffs)
        profile = cv2.GaussianBlur(profile.reshape(1, -1), (5, 5), 0)[0]

        if np.max(profile) - np.min(profile) == 0: return [], profile
        profile_norm = (profile - np.min(profile)) / (np.max(profile) - np.min(profile)) * 255

        peaks, _ = find_peaks(profile_norm, distance=w / 14, prominence=20)
        peaks = peaks + int(w * 0.1)  # Ajuste offset
        return peaks, profile_norm

    def _preprocess_enhance_image(self, img):
        filtered = cv2.bilateralFilter(img, 9, 75, 75)
        lab = cv2.cvtColor(filtered, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        enhanced_light = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        hsv = cv2.cvtColor(enhanced_light, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        s = s.astype(np.float32) * 1.5
        s = np.clip(s, 0, 255).astype(np.uint8)
        final_hsv = cv2.merge((h, s, v))
        return cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)

    def _show_debug_plot(self, original, crop, enhanced, profile, peaks, colors, ohms):
        plt.figure(figsize=(12, 6))

        # 1. Original
        plt.subplot(2, 2, 1)
        plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        plt.title("Original")
        plt.axis('off')

        # 2. Enhanced (Color)
        plt.subplot(2, 2, 2)
        plt.imshow(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))
        plt.title("Enhanced (Color)")
        plt.axis('off')

        # 3. Escáner
        ax_graph = plt.subplot(2, 2, 3)
        ax_graph.plot(profile, color='k')
        ax_graph.plot(peaks, profile[peaks], "rx")
        ax_graph.set_title("Picos Detectados")

        # 4. Resultado Final
        plt.subplot(2, 2, 4)
        plt.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        plt.title(f"Resultado: {ohms} Ohms\n{colors}", color='blue', fontweight='bold')
        plt.axis('off')

        plt.tight_layout()
        plt.show()