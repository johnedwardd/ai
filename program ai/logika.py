import cv2
import mediapipe as mp
import time

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2, 
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
p_time = 0

print("Aplikasi Deteksi Jari Naik. Tekan 'q' untuk keluar.")

while True:
    success, img = cap.read()
    if not success:
        break

    # Balik gambar agar seperti cermin
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks, hand_info in zip(results.multi_hand_landmarks, results.multi_handedness):
            
            # Tentukan apakah ini tangan kiri atau kanan
            label_inggris = hand_info.classification[0].label
            label_tangan = "Kiri" if label_inggris == "Left" else "Kanan"

            # Gambar titik-titik kerangka dasar tangan
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            h, w, c = img.shape
            
            # 1. Simpan SEMUA koordinat ke dalam sebuah List agar gampang dicek logikanya
            lmList = []
            for id, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy]) # Format: [ID, Sumbu_X, Sumbu_Y]

            if len(lmList) != 0:
                
                # --- LOGIKA 1: CEK JEMPOL ---
                # Jempol kanan terbuka jika Titik 4 lebih ke Kiri (X lebih kecil) dari Titik 3
                # Jempol kiri terbuka jika Titik 4 lebih ke Kanan (X lebih besar) dari Titik 3
                if label_tangan == "Kanan":
                    jempol_naik = lmList[4][1] < lmList[3][1]
                else:
                    jempol_naik = lmList[4][1] > lmList[3][1]

                # Jika kondisinya True (Naik), baru tampilkan teks
                if jempol_naik:
                    cv2.circle(img, (lmList[4][1], lmList[4][2]), 10, (0, 255, 255), cv2.FILLED)
                    cv2.putText(img, f"Jempol {label_tangan}", (lmList[4][1] - 20, lmList[4][2] - 20), 
                                cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 255, 0), 2)

                # --- LOGIKA 2: CEK 4 JARI LAINNYA ---
                jari_lain = {
                    8: "Telunjuk",
                    12: "Tengah",
                    16: "Manis",
                    20: "Kelingking"
                }

                # Kita looping untuk ke-4 jari tersebut
                for id_ujung, nama in jari_lain.items():
                    # Logika: Jari naik jika titik Y ujung jari (id_ujung) lebih KECIL (lebih atas) 
                    # dibandingkan titik Y dua sendi di bawahnya (id_ujung - 2)
                    if lmList[id_ujung][2] < lmList[id_ujung - 2][2]:
                        # Cuma dijalankan kalau jari terdeteksi sedang NAIK
                        cv2.circle(img, (lmList[id_ujung][1], lmList[id_ujung][2]), 10, (0, 255, 255), cv2.FILLED)
                        cv2.putText(img, f"{nama} {label_tangan}", (lmList[id_ujung][1] - 20, lmList[id_ujung][2] - 20), 
                                    cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 255, 0), 2)

    c_time = time.time()
    fps = 1 / (c_time - p_time) if (c_time - p_time) > 0 else 0
    p_time = c_time
    cv2.putText(img, f'FPS: {int(fps)}', (10, 30), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

    cv2.imshow(" Deteksi Jari Naik", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()