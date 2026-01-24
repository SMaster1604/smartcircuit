import cv2
import numpy as np
from components.Resistor import Resistor

class Vision:

    # --------------------------
    # Rotación segura
    # --------------------------
    def rotate_image(self, image, angle):
        image_center = tuple(np.array(image.shape[1::-1]) / 2)
        rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)

        abs_cos = abs(rot_mat[0, 0])
        abs_sin = abs(rot_mat[0, 1])

        bound_w = int(image.shape[0] * abs_sin + image.shape[1] * abs_cos)
        bound_h = int(image.shape[0] * abs_cos + image.shape[1] * abs_sin)

        rot_mat[0, 2] += bound_w / 2 - image_center[0]
        rot_mat[1, 2] += bound_h / 2 - image_center[1]

        return cv2.warpAffine(image, rot_mat, (bound_w, bound_h), flags=cv2.INTER_LINEAR)

    # --------------------------
    # Recorte y alineado
    # --------------------------
    def crop_straighten_convex(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: {image_path}")
            return None

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_beige = np.array([5, 30, 80])
        upper_beige = np.array([40, 180, 255])
        mask_orientation = cv2.inRange(hsv, lower_beige, upper_beige)

        contours, _ = cv2.findContours(mask_orientation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print("No se detectó resistencia.")
            return None

        all_points = np.vstack(contours)
        rect_rotated = cv2.minAreaRect(all_points)
        (center), (w, h), angle = rect_rotated

        if w < h:
            angle += 90

        img_rotated = self.rotate_image(img, angle)

        hsv_rot = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2HSV)
        mask_rot = cv2.inRange(hsv_rot, lower_beige, upper_beige)
        kernel = np.ones((5, 5), np.uint8)
        mask_rot = cv2.morphologyEx(mask_rot, cv2.MORPH_OPEN, kernel)

        contours_rot, _ = cv2.findContours(mask_rot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours_rot:
            all_points_rot = np.vstack(contours_rot)
            hull = cv2.convexHull(all_points_rot)
            mask_final = np.zeros_like(mask_rot)
            cv2.drawContours(mask_final, [hull], 0, 255, -1)
            mask_final = cv2.erode(mask_final, kernel, iterations=1)
            result_masked = cv2.bitwise_and(img_rotated, img_rotated, mask=mask_final)
            x, y, w_rect, h_rect = cv2.boundingRect(hull)
            final_crop = result_masked[y:y + h_rect, x:x + w_rect]
        else:
            final_crop = img_rotated

        return final_crop

    # --------------------------
    # Color dominante
    # --------------------------
    def get_dominant_color_kmeans(self, roi):
        if roi.size == 0:
            return np.array([0, 0, 0], dtype=np.uint8)

        data = roi.reshape((-1, 3))
        data = np.float32(data)

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)

        try:
            k = 2
            _, _, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
            brightness = [np.sum(c) for c in centers]
            darker_index = np.argmin(brightness)
            return np.uint8(centers[darker_index])
        except:
            return np.mean(data, axis=0).astype(np.uint8)

    # --------------------------
    # Clasificación HSV
    # --------------------------
    def classify_color_hsv(self, bgr_color):
        hsv_pixel = cv2.cvtColor(np.array([[bgr_color]]), cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = int(hsv_pixel[0]), int(hsv_pixel[1]), int(hsv_pixel[2])

        if v < 80:
            if s < 60: return "negro", 0
            else: return "marron", 1

        if s < 30:
            if v > 180: return "blanco", 9
            return "gris", 8

        if (0 <= h < 10) or (170 <= h <= 179):
            if s > 100 and v > 100: return "rojo", 2
            return "marron", 1
        elif 10 <= h < 35:
            if h < 20:
                if v < 130: return "marron", 1
                return "naranja", 3
            else:
                if v < 120 and s > 100: return "marron", 1
                return "amarillo", 4
        elif 35 <= h < 85: return "verde", 5
        elif 85 <= h < 130: return "azul", 6
        elif 130 <= h < 170: return "violeta", 7

        return "desconocido", -1

    # --------------------------
    # Cálculo de valor (CORREGIDO)
    # --------------------------
    def calculate_resistor_value(self, bands):
        if len(bands) < 3:
            return "Error"

        # Reorientación si empieza con tolerancia
        if bands[0] in ["dorado", "plateado"]:
            bands = bands[::-1]

        colors_map = {
            "negro": 0, "marron": 1, "rojo": 2, "naranja": 3,
            "amarillo": 4, "verde": 5, "azul": 6, "violeta": 7,
            "gris": 8, "blanco": 9
        }

        # ❌ dorado/plateado NO pueden ser dígitos
        if bands[0] in ["dorado", "plateado"] or bands[1] in ["dorado", "plateado"]:
            return "Error"

        try:
            digit1 = colors_map[bands[0]]
            digit2 = colors_map[bands[1]]
            mult_color = bands[2]

            if mult_color == "dorado":
                multiplier = 0.1
            elif mult_color == "plateado":
                multiplier = 0.01
            else:
                multiplier = 10 ** colors_map.get(mult_color, 0)

            val = ((digit1 * 10) + digit2) * multiplier

            if val <= 0:
                return "Error"

            if val >= 1e6: return f"{val / 1e6:.2f} MΩ"
            if val >= 1e3: return f"{val / 1e3:.2f} kΩ"
            return f"{val:.2f} Ω"

        except:
            return "Error"

    # --------------------------
    # Detección final
    # --------------------------
    def detect_resistor(self, img, x_peaks):
        detected_names_final = []
        h_img, w_img, _ = img.shape
        y_margin = int(h_img * 0.25)

        for i, x in enumerate(x_peaks):
            roi = img[y_margin: h_img - y_margin, max(0, x - 12): min(w_img, x + 12)]
            color_bgr = self.get_dominant_color_kmeans(roi)
            visual_name, _ = self.classify_color_hsv(color_bgr)

            final_name = visual_name

            is_edge_band = (i == 0 or i == len(x_peaks) - 1)
            if is_edge_band:
                if visual_name in ["amarillo", "naranja"]:
                    final_name = "dorado"
                elif visual_name in ["gris", "blanco"]:
                    final_name = "plateado"

            detected_names_final.append(final_name)

        resistor_obj = Resistor(
            valor=self.calculate_resistor_value(detected_names_final),
            bandas=detected_names_final
        )

        return resistor_obj
