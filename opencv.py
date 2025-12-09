import cv2
import numpy as np
import math

# --- Sabitler ---
MIN_CONTOUR_AREA = 1000

def empty(a):
    pass

def classify_shape_advanced(contour, mask_full):
    """Geliştirilmiş şekil algılama - Özellikle üçgen için optimize edilmiş"""
    peri = cv2.arcLength(contour, True)
    if peri == 0:
        return "Unknown"

    area = cv2.contourArea(contour)
    if area <= 0:
        return "Unknown"

    # Kompaktlık kontrolü
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area == 0:
        return "Unknown"
    
    solidity = float(area) / hull_area
    if solidity < 0.70:  # Daha dengeli eşik
        return "Unknown"

    # ================================
    # 1) ÜÇGEN TESPİTİ - ÇOK KATMANLI
    # ================================
    
    # Metod 1: Çoklu epsilon ile approxPolyDP
    for eps_factor in [0.015, 0.02, 0.025, 0.03, 0.035, 0.04]:
        approx = cv2.approxPolyDP(contour, eps_factor * peri, True)
        if len(approx) == 3:
            approx_area = cv2.contourArea(approx)
            if approx_area > 0:
                ratio = approx_area / area
                if 0.80 < ratio < 1.20:  # Alan oranı kontrolü
                    pts = approx.reshape(-1, 2)
                    side1 = np.linalg.norm(pts[0] - pts[1])
                    side2 = np.linalg.norm(pts[1] - pts[2])
                    side3 = np.linalg.norm(pts[2] - pts[0])
                    
                    sides = sorted([side1, side2, side3])
                    if sides[0] > 0 and sides[2] / sides[0] < 4.0:
                        return "Triangle"

    # Metod 2: Köşe sayısı kontrolü (4-6 köşe arasında üçgen olabilir)
    approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
    vertices = len(approx)
    
    # ÖNCELİKLE 4 KÖŞE KONTROLÜ - DÖRTGEN OLMALI
    if vertices == 4:
        # Bu durumda dörtgen kontrolüne git, üçgen olarak işaretleme
        pass
    # Üçgen için alternatif kontrol - SADECE 3 veya 5 köşe
    elif vertices == 3 or vertices == 5:
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 0
        
        # Üçgen özellikleri: genelde dik veya geniş açılı
        if 0.6 < aspect_ratio < 1.7:
            # Çevre/Alan oranı kontrolü - üçgen için karakteristik
            compactness = (peri * peri) / (4 * math.pi * area) if area > 0 else 0
            if 1.2 < compactness < 2.5:  # Üçgen için tipik aralık
                return "Triangle"

    # ================================
    # 2) DÖRTGEN TESPİTİ - ÖNCELİKLİ
    # ================================
    if vertices == 4:
        x, y, w, h = cv2.boundingRect(approx)
        ar = float(w) / h if h > 0 else 0

        def angle_cos(p0, p1, p2):
            d1 = p0 - p1
            d2 = p2 - p1
            norm_prod = np.linalg.norm(d1) * np.linalg.norm(d2)
            if norm_prod < 1e-8:
                return 1.0
            cosang = np.dot(d1, d2) / norm_prod
            return abs(cosang)

        pts = approx.reshape(-1, 2)
        max_cos = max([angle_cos(pts[i], pts[(i+1)%4], pts[(i+2)%4]) for i in range(4)])

        # ÇOK SIKI DİK AÇI KONTROLÜ
        if max_cos < 0.20:  # Daha sıkı (cos(78°) ≈ 0.20)
            if 0.85 <= ar <= 1.15:
                return "Square"
            else:
                return "Rectangle"
        # Eğer açılar dik değilse ama 4 köşe varsa - üçgen değil!
        elif max_cos < 0.35:  # Yaklaşık dik
            return "Rectangle"

    # ================================
    # 3) DAİRE TESPİTİ
    # ================================
    circularity = 4 * math.pi * area / (peri * peri + 1e-8)
    (x_c, y_c), radius = cv2.minEnclosingCircle(contour)
    circle_area = math.pi * (radius ** 2) if radius > 0 else 1.0
    area_ratio = area / circle_area

    if circularity > 0.78 and 0.70 < area_ratio < 1.20:
        return "Circle"

    return "Unknown"


def process_color(frame, mask, color_name, min_area=MIN_CONTOUR_AREA):
    """Renk bazlı şekil işleme"""
    # Morfolojik işlemler
    kernel_open = np.ones((3, 3), np.uint8)
    kernel_close = np.ones((5, 5), np.uint8)
    
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    
    # Gaussian blur - gürültü azaltma
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detected_count = 0
    
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        
        # Solidity kontrolü
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue
        solidity = cv2.contourArea(contour) / hull_area
        
        if solidity < 0.65:
            continue
        
        M = cv2.moments(contour)
        if M["m00"] == 0:
            continue
            
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
        
        shape_en = classify_shape_advanced(contour, mask)
        
        shape_tr = {
            "Triangle": "Ucgen",
            "Square": "Kare",
            "Circle": "Daire",
            "Rectangle": "Dikdortgen"
        }.get(shape_en, "Bilinmiyor")
        
        if shape_tr == "Bilinmiyor":
            continue

        detected_count += 1

        color_bgr = {
            "Kirmizi": (0, 0, 255),
            "Yesil": (0, 255, 0),
            "Mavi": (255, 0, 0)
        }.get(color_name, (0, 255, 0))
        
        cv2.drawContours(frame, [contour], -1, color_bgr, 3)
        
        text = f"{color_name} {shape_tr}"
        cv2.putText(frame, text, (cX - 50, cY - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_bgr, 2)
    
    return mask, detected_count


def create_trackbars(window_name, h_init_min, h_init_max, s_init_min=40, v_init_min=40):
    """Trackbar oluşturma"""
    cv2.namedWindow(window_name)
    cv2.resizeWindow(window_name, 640, 280)
    
    cv2.createTrackbar("Hue Min", window_name, h_init_min, 179, empty)
    cv2.createTrackbar("Hue Max", window_name, h_init_max, 179, empty)
    cv2.createTrackbar("Sat Min", window_name, s_init_min, 255, empty)
    cv2.createTrackbar("Sat Max", window_name, 255, 255, empty)
    cv2.createTrackbar("Val Min", window_name, v_init_min, 255, empty)
    cv2.createTrackbar("Val Max", window_name, 255, 255, empty)
    cv2.createTrackbar("Min Alan", window_name, MIN_CONTOUR_AREA, 5000, empty)

def get_trackbar_values(window_name):
    """Trackbar değerlerini okuma"""
    h_min = cv2.getTrackbarPos("Hue Min", window_name)
    h_max = cv2.getTrackbarPos("Hue Max", window_name)
    s_min = cv2.getTrackbarPos("Sat Min", window_name)
    s_max = cv2.getTrackbarPos("Sat Max", window_name)
    v_min = cv2.getTrackbarPos("Val Min", window_name)
    v_max = cv2.getTrackbarPos("Val Max", window_name)
    min_area = cv2.getTrackbarPos("Min Alan", window_name)
    
    return np.array([h_min, s_min, v_min]), np.array([h_max, s_max, v_max]), min_area


def main():
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Hata: Kamera açılamadı.")
        return

    # Kamera ayarları
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)

    ret, frame = cap.read()
    if not ret:
        print("Kamera boyutları alınamadı.")
        return
        
    H, W, _ = frame.shape
    
    # ROI
    ROI_WIDTH = min(640, W)
    ROI_HEIGHT = min(480, H)
    start_x = (W - ROI_WIDTH) // 2
    end_x = start_x + ROI_WIDTH
    start_y = (H - ROI_HEIGHT) // 2
    end_y = start_y + ROI_HEIGHT

    # Trackbar'lar - OPTIMIZE EDİLMİŞ DEĞERLER
    # KIRMIZI: İki aralık kullanacağız (0-10 ve 170-179)
    create_trackbars("Ayarlar: KIRMIZI", 0, 10, s_init_min=80, v_init_min=80)
    cv2.namedWindow("KIRMIZI Maske", cv2.WINDOW_AUTOSIZE)
    
    # YEŞİL: GENİŞ ARALIK (Turkuaz/Cyan + Yeşil + Açık Yeşil)
    create_trackbars("Ayarlar: YESIL", 35, 85, s_init_min=30, v_init_min=40)
    cv2.namedWindow("YESIL Maske", cv2.WINDOW_AUTOSIZE)
    
    # MAVİ: Daha dar aralık
    create_trackbars("Ayarlar: MAVI", 100, 130, s_init_min=70, v_init_min=70)
    cv2.namedWindow("MAVI Maske", cv2.WINDOW_AUTOSIZE)

    print("=" * 70)
    print("OPTİMİZE EDİLMİŞ RENK VE ŞEKİL TESPİTİ")
    print("=" * 70)
    print("YENİ ÖZELLİKLER:")
    print("✓ Kırmızı: Çift aralık (0-10 ve 170-179) + Yüksek doygunluk (80+)")
    print("✓ Yeşil: GENİŞ ARALIK (35-85) Turkuaz/Cyan/Yeşil - Düşük doygunluk (30+)")
    print("✓ Mavi: Dar aralık (100-130) + Yüksek doygunluk (70+)")
    print("✓ Üçgen tespiti çok katmanlı algoritma ile güçlendirildi")
    print("✓ Gaussian blur ile gürültü azaltıldı")
    print("-" * 70)
    print("ÖNERİLER:")
    print("• AÇIK YEŞİL/TURKUAZ: Hue 35-85, Sat Min 20-40 arası")
    print("• KOYU YEŞİL: Hue 45-75, Sat Min 60-80 arası")
    print("• Net, parlak ve düz renkli şekiller kullanın")
    print("• İyi ışıklandırma önemli")
    print("-" * 70)
    print("Çıkış için 'q' tuşuna basın")
    print("=" * 70)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        roi_frame = frame[start_y:end_y, start_x:end_x].copy()
        hsv_roi = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2HSV)
        
        # Trackbar değerleri
        lower_red, upper_red, min_area_red = get_trackbar_values("Ayarlar: KIRMIZI")
        lower_green, upper_green, min_area_green = get_trackbar_values("Ayarlar: YESIL")
        lower_blue, upper_blue, min_area_blue = get_trackbar_values("Ayarlar: MAVI")
        
        # KIRMIZI - ÇİFT ARALIK (HSV'de kırmızı 0 ve 180 civarında)
        # Birinci aralık: 0-10
        mask_red1 = cv2.inRange(hsv_roi, lower_red, upper_red)
        # İkinci aralık: 170-179 (aynı S ve V değerleri)
        lower_red2 = np.array([170, lower_red[1], lower_red[2]])
        upper_red2 = np.array([179, upper_red[1], upper_red[2]])
        mask_red2 = cv2.inRange(hsv_roi, lower_red2, upper_red2)
        mask_red = cv2.bitwise_or(mask_red1, mask_red2)
        cv2.imshow("KIRMIZI Maske", mask_red)

        # YEŞİL
        mask_green = cv2.inRange(hsv_roi, lower_green, upper_green)
        cv2.imshow("YESIL Maske", mask_green)
        
        # MAVİ
        mask_blue = cv2.inRange(hsv_roi, lower_blue, upper_blue)
        cv2.imshow("MAVI Maske", mask_blue)
        
        # Renk işlemleri
        _, count_red = process_color(roi_frame, mask_red, "Kirmizi", min_area=min_area_red)
        _, count_green = process_color(roi_frame, mask_green, "Yesil", min_area=min_area_green)
        _, count_blue = process_color(roi_frame, mask_blue, "Mavi", min_area=min_area_blue)
        
        frame[start_y:end_y, start_x:end_x] = roi_frame
        
        # ROI çerçevesi
        cv2.rectangle(frame, (start_x, start_y), (end_x, end_y), (255, 255, 0), 2)
        
        # Bilgi gösterimi
        total = count_red + count_green + count_blue
        info = f"Tespit: {total} sekil (K:{count_red} Y:{count_green} M:{count_blue})"
        cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        cv2.imshow("Sekil Tespiti (Cikis: q)", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()