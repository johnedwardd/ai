"""
Face Analyzer AI - Deteksi Usia, Ekspresi & Mood
Menggunakan DeepFace + OpenCV + Threading untuk FPS tinggi
"""

import cv2
import numpy as np
import time
import threading
from deepface import DeepFace

# Mapping ekspresi ke mood/keadaan hati
EMOTION_TO_MOOD = {
    "happy": {
        "mood": "Bahagia 😊",
        "description": "Kamu sedang dalam suasana hati yang baik!",
        "color": (0, 255, 100),
        "emoji": "😊"
    },
    "sad": {
        "mood": "Sedih 😢",
        "description": "Sepertinya kamu sedang tidak baik-baik saja.",
        "color": (255, 100, 0),
        "emoji": "😢"
    },
    "angry": {
        "mood": "Marah 😠",
        "description": "Coba tarik napas dalam-dalam ya!",
        "color": (0, 0, 255),
        "emoji": "😠"
    },
    "fear": {
        "mood": "Takut 😨",
        "description": "Tenang, semuanya akan baik-baik saja.",
        "color": (128, 0, 128),
        "emoji": "😨"
    },
    "surprise": {
        "mood": "Kaget 😲",
        "description": "Ada sesuatu yang mengejutkan nih!",
        "color": (0, 165, 255),
        "emoji": "😲"
    },
    "disgust": {
        "mood": "Jijik 🤢",
        "description": "Sepertinya ada yang tidak kamu sukai.",
        "color": (0, 128, 0),
        "emoji": "🤢"
    },
    "neutral": {
        "mood": "Netral 😐",
        "description": "Kamu dalam keadaan tenang dan biasa saja.",
        "color": (128, 128, 128),
        "emoji": "😐"
    }
}

def estimate_age_category(age):
    """Kategorikan usia"""
    if age < 13:
        return "Anak-anak"
    elif age < 18:
        return "Remaja"
    elif age < 25:
        return "Dewasa Muda"
    elif age < 40:
        return "Dewasa"
    elif age < 60:
        return "Paruh Baya"
    else:
        return "Lansia"

def draw_analysis_overlay(frame, face_data, x, y, w, h):
    """Gambar overlay analisis di atas frame"""
    
    dominant_emotion = face_data.get("dominant_emotion", "neutral")
    mood_info = EMOTION_TO_MOOD.get(dominant_emotion, EMOTION_TO_MOOD["neutral"])
    age = int(face_data.get("age", 0))
    gender = face_data.get("dominant_gender", "Unknown")
    emotions = face_data.get("emotion", {})
    
    color = mood_info["color"]
    
    # Kotak wajah
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    
    # Background semi-transparan untuk teks
    overlay = frame.copy()
    panel_x = max(0, x - 10)
    panel_y = max(0, y - 130)
    panel_w = max(300, w + 20)
    panel_h = 125
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # Teks informasi
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_x = panel_x + 8
    text_y = panel_y + 22
    line_height = 24
    
    # Usia & Kategori
    age_cat = estimate_age_category(age)
    cv2.putText(frame, f"Usia: {age} thn ({age_cat})", (text_x, text_y), font, 0.55, (255, 255, 255), 1)
    text_y += line_height
    
    # Gender
    gender_id = "Pria" if gender == "Man" else "Wanita"
    cv2.putText(frame, f"Gender: {gender_id}", (text_x, text_y), font, 0.55, (200, 200, 200), 1)
    text_y += line_height
    
    # Ekspresi dominan
    cv2.putText(frame, f"Ekspresi: {dominant_emotion.capitalize()}", (text_x, text_y), font, 0.55, color, 1)
    text_y += line_height
    
    # Mood
    cv2.putText(frame, f"Mood: {mood_info['mood']}", (text_x, text_y), font, 0.55, color, 2)
    text_y += line_height
    
    # Confidence bar untuk emosi teratas
    if emotions:
        top_emotions = sorted(emotions.items(), key=lambda x: x[1], reverse=True)[:3]
        bar_x = text_x
        bar_y = text_y + 5
        
        for i, (emo, score) in enumerate(top_emotions):
            bar_len = int(score * 1.5)
            emo_color = EMOTION_TO_MOOD.get(emo, {}).get("color", (200, 200, 200))
            cv2.rectangle(frame, (bar_x, bar_y + i*18), (bar_x + bar_len, bar_y + i*18 + 12), emo_color, -1)
            cv2.putText(frame, f"{emo[:4]}: {score:.0f}%", (bar_x + bar_len + 5, bar_y + i*18 + 10), 
                       font, 0.35, (255, 255, 255), 1)
    
    return frame

# State global untuk threading
analysis_results = []
analysis_lock = threading.Lock()
latest_frame_for_analysis = None
frame_lock = threading.Lock()
analyzing = False

def analysis_worker():
    """Thread terpisah khusus untuk analisis DeepFace — tidak blokir kamera"""
    global analysis_results, latest_frame_for_analysis, analyzing

    while True:
        # Ambil frame terbaru
        with frame_lock:
            if latest_frame_for_analysis is None:
                time.sleep(0.01)
                continue
            frame_copy = latest_frame_for_analysis.copy()
            latest_frame_for_analysis = None

        analyzing = True
        try:
            # Kecilkan resolusi khusus untuk analisis → jauh lebih cepat
            small = cv2.resize(frame_copy, (320, 240))
            results = DeepFace.analyze(
                small,
                actions=["age", "gender", "emotion"],
                enforce_detection=False,
                detector_backend="opencv",   # backend paling ringan
                silent=True
            )
            if not isinstance(results, list):
                results = [results]

            # Scale balik koordinat region ke resolusi asli
            scale_x = frame_copy.shape[1] / 320
            scale_y = frame_copy.shape[0] / 240
            for r in results:
                reg = r.get("region", {})
                reg["x"] = int(reg.get("x", 0) * scale_x)
                reg["y"] = int(reg.get("y", 0) * scale_y)
                reg["w"] = int(reg.get("w", 0) * scale_x)
                reg["h"] = int(reg.get("h", 0) * scale_y)

            with analysis_lock:
                analysis_results = results
        except Exception:
            with analysis_lock:
                analysis_results = []
        finally:
            analyzing = False


def run_face_analyzer():
    """Jalankan analisis wajah real-time dengan threading"""
    global latest_frame_for_analysis

    print("=" * 50)
    print("  FACE ANALYZER AI - Deteksi Wajah Real-Time")
    print("=" * 50)
    print("Menyalakan kamera...")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Tidak bisa membuka kamera!")
        return

    # Resolusi sedang — cukup tajam, tidak terlalu berat
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # Kurangi buffer lag

    print("Kamera berhasil dibuka!")
    print("Tekan 'Q' untuk keluar | 'S' untuk screenshot")
    print("-" * 50)

    # Jalankan thread analisis di background
    t = threading.Thread(target=analysis_worker, daemon=True)
    t.start()

    frame_count = 0
    fps_start = time.time()
    fps = 0
    last_send_time = 0
    send_interval = 0.3   # Kirim frame baru ke thread tiap 0.3 detik

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_count += 1

        # Hitung FPS murni dari kamera (tidak terpengaruh analisis)
        if frame_count % 20 == 0:
            fps = 20 / (time.time() - fps_start)
            fps_start = time.time()

        now = time.time()

        # Kirim frame ke thread analisis hanya jika thread idle
        if not analyzing and (now - last_send_time) >= send_interval:
            with frame_lock:
                latest_frame_for_analysis = frame.copy()
            last_send_time = now

        # Ambil hasil analisis terbaru (non-blocking)
        with analysis_lock:
            current_results = list(analysis_results)

        display_frame = frame.copy()

        for face_data in current_results:
            try:
                region = face_data.get("region", {})
                x, y, w, h = region.get("x",0), region.get("y",0), region.get("w",0), region.get("h",0)
                if w > 0 and h > 0:
                    display_frame = draw_analysis_overlay(display_frame, face_data, x, y, w, h)
            except Exception:
                pass

        # Info bar atas
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, 0), (500, 35), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, display_frame, 0.5, 0, display_frame)
        status = "Menganalisis" if analyzing else "Siap"
        cv2.putText(display_frame,
                    f"FPS: {fps:.0f} | Wajah: {len(current_results)} | {status} | [Q] Keluar [S] Screenshot",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.imshow("Face Analyzer AI", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q')):
            print("\nKeluar...")
            break
        elif key in (ord('s'), ord('S')):
            fname = f"screenshot_{int(time.time())}.jpg"
            cv2.imwrite(fname, display_frame)
            print(f"Screenshot disimpan: {fname}")

    cap.release()
    cv2.destroyAllWindows()
    print("Selesai!")

def analyze_image(image_path):
    """Analisis gambar statis"""
    print(f"\nMenganalisis gambar: {image_path}")
    
    try:
        img = cv2.imread(image_path)
        if img is None:
            print(f"ERROR: Tidak bisa membaca gambar {image_path}")
            return None
        
        results = DeepFace.analyze(
            img,
            actions=["age", "gender", "emotion"],
            enforce_detection=True
        )
        
        if not isinstance(results, list):
            results = [results]
        
        print(f"\nDitemukan {len(results)} wajah:\n")
        
        for i, face in enumerate(results):
            print(f"--- Wajah #{i+1} ---")
            age = int(face.get("age", 0))
            gender = face.get("dominant_gender", "Unknown")
            emotion = face.get("dominant_emotion", "neutral")
            mood_info = EMOTION_TO_MOOD.get(emotion, EMOTION_TO_MOOD["neutral"])
            
            print(f"  Usia      : {age} tahun ({estimate_age_category(age)})")
            print(f"  Gender    : {'Pria' if gender == 'Man' else 'Wanita'}")
            print(f"  Ekspresi  : {emotion.capitalize()}")
            print(f"  Mood      : {mood_info['mood']}")
            print(f"  Keterangan: {mood_info['description']}")
            
            emotions = face.get("emotion", {})
            if emotions:
                print(f"\n  Detail Ekspresi:")
                for emo, score in sorted(emotions.items(), key=lambda x: x[1], reverse=True):
                    bar = "█" * int(score / 5)
                    print(f"    {emo:10s}: {bar:20s} {score:.1f}%")
            print()
        
        return results
        
    except Exception as e:
        print(f"ERROR saat analisis: {e}")
        return None

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Mode analisis gambar
        analyze_image(sys.argv[1])
    else:
        # Mode kamera real-time
        run_face_analyzer()
