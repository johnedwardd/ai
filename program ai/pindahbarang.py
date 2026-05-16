import cv2
import mediapipe as mp
import math

# --- Inisialisasi MediaPipe ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# --- Sihir Matematika: Kelas Kubus 3D ---
class Kubus3D:
    def __init__(self, ukuran, x_tengah, y_tengah):
        self.ukuran = ukuran
        self.cx = x_tengah 
        self.cy = y_tengah 
        self.sudut_x = 0
        self.sudut_y = 0
        
        self.titik_dasar = [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
        ]
        
        self.garis = [
            (0,1), (1,2), (2,3), (3,0), 
            (4,5), (5,6), (6,7), (7,4), 
            (0,4), (1,5), (2,6), (3,7)  
        ]

    def gambar(self, img, putaran_x, putaran_y):
        self.sudut_x = putaran_x
        self.sudut_y = putaran_y
        titik_2d = []

        for titik in self.titik_dasar:
            x, y, z = titik[0], titik[1], titik[2]

            y_baru = y * math.cos(self.sudut_x) - z * math.sin(self.sudut_x)
            z_baru = y * math.sin(self.sudut_x) + z * math.cos(self.sudut_x)
            y, z = y_baru, z_baru

            x_baru = x * math.cos(self.sudut_y) + z * math.sin(self.sudut_y)
            z_baru = -x * math.sin(self.sudut_y) + z * math.cos(self.sudut_y)
            x, z = x_baru, z_baru

            px = int(x * self.ukuran + self.cx)
            py = int(y * self.ukuran + self.cy)
            titik_2d.append((px, py))

        for titik1, titik2 in self.garis:
            cv2.line(img, titik_2d[titik1], titik_2d[titik2], (0, 255, 255), 3)
            
        for px, py in titik_2d:
            cv2.circle(img, (px, py), 5, (0, 0, 255), cv2.FILLED)

# --- Persiapan Layar & Variabel ---
cap = cv2.VideoCapture(0)
lebar_layar, tinggi_layar = 1280, 720
cap.set(3, lebar_layar)
cap.set(4, tinggi_layar)

aktif_kubus = {"Left": None, "Right": None}
rotasi_kubus = {"Left": [0, 0], "Right": [0, 0]}

posisi_lahir = {
    "Left": (lebar_layar // 4, tinggi_layar // 2),
    "Right": (3 * lebar_layar // 4, tinggi_layar // 2)
}

print("== KONTROL MULTI-HOLOGRAM INTERAKTIF ==")
print("1. Pose 'Peace' = Munculkan Kubus")
print("2. 'Cubit' TEPAT DI KUBUS = Pindahkan/Geser Kubus")
print("3. 'Cubit'  DI LUAR KUBUS = Putar Kubus")
print("4. Mengepal = Hapus Kubus")

while True:
    success, img = cap.read()
    if not success: break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks, hand_info in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = hand_info.classification[0].label 
            h, w, c = img.shape
            lmList = []
            
            for id, lm in enumerate(hand_landmarks.landmark):
                lmList.append([id, int(lm.x * w), int(lm.y * h)])

            jari_naik = []
            ujung_jari = [8, 12, 16, 20]
            for ujung in ujung_jari:
                if lmList[ujung][2] < lmList[ujung - 2][2]: 
                    jari_naik.append(1)
                else:
                    jari_naik.append(0)

            # --- GESTUR 1: Munculkan Kubus ---
            if jari_naik == [1, 1, 0, 0]:
                if aktif_kubus[label] is None:
                    px, py = posisi_lahir[label]
                    aktif_kubus[label] = Kubus3D(ukuran=100, x_tengah=px, y_tengah=py)
                    rotasi_kubus[label] = [0, 0]

            # --- GESTUR 2: Hapus Kubus ---
            elif jari_naik == [1, 1, 1, 1]:
                if aktif_kubus[label] is not None:
                    aktif_kubus[label] = None

            # --- GESTUR 3: PUTAR atau PINDAHKAN KUBUS (Logika Baru) ---
            jarak_cubit = math.hypot(lmList[8][1] - lmList[4][1], lmList[8][2] - lmList[4][2])
            
            if jarak_cubit < 40 and aktif_kubus[label] is not None:
                kubus_obj = aktif_kubus[label]
                jari_x, jari_y = lmList[8][1], lmList[8][2]
                warna_sihir = (255, 0, 255) if label == "Left" else (255, 255, 0)
                
                # Menghitung jarak dari jari yang mencubit ke titik tengah kubus
                jarak_ke_kubus = math.hypot(jari_x - kubus_obj.cx, jari_y - kubus_obj.cy)
                
                # JIKA JARAKNYA DEKAT (Mencubit tepat di kubus) -> DRAG & DROP
                # Toleransi area sentuh kita set sedikit lebih besar dari ukuran kubusnya (ukuran + 20)
                if jarak_ke_kubus < (kubus_obj.ukuran + 20):
                    kubus_obj.cx = jari_x
                    kubus_obj.cy = jari_y
                    
                    # Ubah warna indikator jadi Hijau terang untuk penanda sedang menggenggam
                    cv2.circle(img, (jari_x, jari_y), 15, (0, 255, 0), cv2.FILLED)
                    cv2.putText(img, "MEMINDAHKAN KUBUS!", (jari_x - 50, jari_y - 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # JIKA JARAKNYA JAUH (Mencubit udara kosong) -> PUTAR KUBUS
                else:
                    cv2.circle(img, (jari_x, jari_y), 10, warna_sihir, cv2.FILLED)
                    cv2.line(img, (jari_x, jari_y), (kubus_obj.cx, kubus_obj.cy), warna_sihir, 2)
                    
                    rot_y = (jari_x - lebar_layar//2) / 100 
                    rot_x = (jari_y - tinggi_layar//2) / 100
                    rotasi_kubus[label] = [rot_x, rot_y]
                    
                    cv2.putText(img, "MEMUTAR KUBUS...", (jari_x - 50, jari_y - 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, warna_sihir, 2)

    # --- GAMBAR SEMUA KUBUS ---
    for label, kubus_obj in aktif_kubus.items():
        if kubus_obj is not None:
            rot_x, rot_y = rotasi_kubus[label]
            kubus_obj.gambar(img, rot_x, rot_y)

    cv2.imshow("Mata AI - Multi Hologram", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()