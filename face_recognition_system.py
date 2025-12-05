"""
Système de reconnaissance faciale avancé avec détection et apprentissage en temps réel.

Pré-requis (à installer avec pip):
- face_recognition
- opencv-python
- numpy

Fonctionnalités :
- Sélection de la caméra (interne ou Wi-Fi RTSP/HTTP)
- Chargement automatique des visages connus du dossier 'faces/'
- Détection et reconnaissance faciale en temps réel
- Sauvegarde des visages inconnus et apprentissage immédiat
- Affichage avec annotations (nom ou "INCONNU")
- Quitter avec 'q'
"""

import cv2
import numpy as np
import face_recognition
import os
import time
from datetime import datetime

# ======= Paramètres utilisateur =======
MODE = "internal"    # "internal" ou "wifi"
CAMERA_URL = "rtsp://192.168.1.10:554/stream"  # Utilisé si MODE == "wifi"

FACES_DIR = "faces"  # Dossier contenant les visages connus
UNKNOWN_PREFIX = "unknown_"  # Préfixe pour les visages inconnus
FRAME_RESIZE_FACTOR = 0.33   # Réduit la taille de l’image pour accélérer le traitement (0.33 = 1/3)

# ======= Fonctions utilitaires =======
def load_known_faces(faces_dir):
    """Charge les encodings de tous les visages du dossier faces/"""
    known_encodings = []
    known_names = []
    for filename in os.listdir(faces_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            path = os.path.join(faces_dir, filename)
            name = os.path.splitext(filename)[0]
            img = face_recognition.load_image_file(path)
            encodings = face_recognition.face_encodings(img)
            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(name)
    return known_encodings, known_names

def save_unknown_face(image, faces_dir, prefix="unknown_"):
    """Sauvegarde l’image du visage inconnu avec un nom unique."""
    now = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{prefix}{now}.jpg"
    path = os.path.join(faces_dir, filename)
    cv2.imwrite(path, image)
    return path, filename

def add_face_encoding(path, name, known_encodings, known_names):
    """Ajoute le nouvel encodage du visage inconnu à la base."""
    img = face_recognition.load_image_file(path)
    encodings = face_recognition.face_encodings(img)
    if encodings:
        known_encodings.append(encodings[0])
        known_names.append(name)
        return True
    return False

def get_video_capture(mode, camera_url):
    """Initialise le flux vidéo selon le mode."""
    if mode == "internal":
        return cv2.VideoCapture(0)
    elif mode == "wifi":
        return cv2.VideoCapture(camera_url)
    else:
        raise ValueError("MODE invalide. Utilisez 'internal' ou 'wifi'.")

# ======= Initialisation =======
if not os.path.exists(FACES_DIR):
    os.makedirs(FACES_DIR)

print("[INFO] Chargement des visages connus...")
known_face_encodings, known_face_names = load_known_faces(FACES_DIR)
print(f"[INFO] {len(known_face_names)} visages connus chargés.")

video_capture = get_video_capture(MODE, CAMERA_URL)

print("[INFO] Démarrage du flux vidéo...")
unknown_faces_added = set()  # Pour éviter d'ajouter plusieurs fois le même inconnu au même instant

# ======= Boucle principale =======
while True:
    ret, frame = video_capture.read()
    if not ret:
        print("[WARNING] Impossible de lire la frame, fin du flux ?")
        break

    # Réduire l’image pour accélérer
    small_frame = cv2.resize(frame, (0, 0), fx=FRAME_RESIZE_FACTOR, fy=FRAME_RESIZE_FACTOR)
    rgb_small_frame = small_frame[:, :, ::-1]  # cv2 BGR → face_recognition RGB

    # Détection des visages et encodages
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    face_names = []
    for encoding in face_encodings:
        matches = face_recognition.compare_faces(known_face_encodings, encoding)
        name = "INCONNU"
        face_distances = face_recognition.face_distance(known_face_encodings, encoding)
        if matches:
            best_match_index = np.argmin(face_distances) if face_distances.size > 0 else None
            if best_match_index is not None and matches[best_match_index]:
                name = known_face_names[best_match_index]

        face_names.append(name)

    # Annoter la vidéo
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        # Remettre à l’échelle → coordonnées originales
        top = int(top / FRAME_RESIZE_FACTOR)
        right = int(right / FRAME_RESIZE_FACTOR)
        bottom = int(bottom / FRAME_RESIZE_FACTOR)
        left = int(left / FRAME_RESIZE_FACTOR)

        # Rectangle autour du visage
        color = (0, 255, 0) if name != "INCONNU" else (0, 0, 255)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        # Afficher le nom
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
        cv2.putText(frame, name, (left + 6, bottom - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Si visage inconnu, sauvegarde et ajout à la base
        if name == "INCONNU":
            # Extraire le visage en taille réelle à partir de la frame
            face_img = frame[top:bottom, left:right]
            # Évite d'ajouter deux fois le même visage à la même frame
            encoding_hash = hash(encoding.tostring())
            if encoding_hash not in unknown_faces_added:
                saved_path, saved_name = save_unknown_face(face_img, FACES_DIR, UNKNOWN_PREFIX)
                # Ajouter à la base en temps réel pour reconnaissance instantanée
                add_ok = add_face_encoding(saved_path, saved_name, known_face_encodings, known_face_names)
                if add_ok:
                    print(f"[INFO] Nouveau visage inconnu sauvegardé et ajouté : {saved_path}")
                    unknown_faces_added.add(encoding_hash)
                else:
                    print(f"[WARNING] Sauvegarde impossible pour {saved_path}")

    # Afficher la frame annotée
    cv2.imshow('Reconnaissance Faciale', frame)

    # Quitter par 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("[INFO] Fin du programme. Fermeture...")
        break

# Nettoyage
video_capture.release()
cv2.destroyAllWindows()
