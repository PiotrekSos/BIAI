import tkinter as tk
from tkinter import filedialog, Label, Button
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
import re
import cv2
import joblib

# Załaduj model CNN i scaler
try:
    model = tf.keras.models.load_model("best_reg2_model.h5", compile=False)
    scaler = joblib.load("scaler.pkl")
except FileNotFoundError as e:
    print(f"File not found: {e}. Make sure the model (best_reg2_model.h5) and scaler (scaler.pkl) are saved.")
    exit()
except Exception as e:
    print(f"Error loading model or scaler: {e}")
    exit()


# Funkcja do parsowania nazwy pliku
def parse_filename(filename):
    pattern = r'([\w.]+)_(s|r)_(\d+)_([\w.]+)\.\w+'
    match = re.match(pattern, filename)
    if match:
        id_, view, weight, sex = match.groups()
        try:
            return float(weight)
        except ValueError:
            print(f"Error converting weight in file: {filename}")
            return None
    print(f"Invalid filename: {filename}")
    return None


# Funkcja do wykrywania kartki i obliczania wymiarów krowy
def detect_card_and_measure(image_path):
    try:
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_area = 0
        card_box = None
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > max_area:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                if 0.5 < aspect_ratio < 1.5 and area > 1000:
                    max_area = area
                    card_box = (x, y, w, h)

        if card_box is None:
            print(f"No card detected in image: {image_path}")
            return None, None, None

        x_cow, y_cow, w_cow, h_cow = cv2.boundingRect(contours[0])
        width_ratio = w_cow / card_box[2]
        height_ratio = h_cow / card_box[3]
        return width_ratio, height_ratio, img
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None, None, None


# Funkcja do predykcji wagi
def predict_weight(image_path):
    try:
        # Wykryj kartkę i oblicz proporcje
        width_ratio, height_ratio, img = detect_card_and_measure(image_path)
        if width_ratio is None or height_ratio is None:
            return None

        # Przygotuj obraz do predykcji
        img = cv2.resize(img, (150, 150))
        img_array = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Przygotuj tensory dla proporcji
        width_ratio_array = np.array([[width_ratio]])
        height_ratio_array = np.array([[height_ratio]])

        # Predykcja
        pred_weight = model.predict({
            'image_input': img_array,
            'width_ratio_input': width_ratio_array,
            'height_ratio_input': height_ratio_array
        })[0][0]

        # Odwróć normalizację
        pred_weight = scaler.inverse_transform([[pred_weight]])[0][0]
        return pred_weight
    except Exception as e:
        print(f"Error predicting for image {image_path}: {e}")
        return None


# Funkcja obsługująca wybór obrazu
def open_image():
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png")])
    if not file_path:
        return

    # Wyświetl obraz
    try:
        img = Image.open(file_path).resize((256, 256))
        img_tk = ImageTk.PhotoImage(img)
        panel.config(image=img_tk)
        panel.image = img_tk
    except Exception as e:
        result_label.config(text=f"Error loading image: {e}")
        return

    # Predykcja
    pred_weight = predict_weight(file_path)
    if pred_weight is None:
        result_label.config(text="Prediction error")
        return

    # Pobierz rzeczywistą wagę z nazwy pliku
    filename = file_path.split("/")[-1]
    true_weight = parse_filename(filename)
    if true_weight is not None:
        error = abs(pred_weight - true_weight) / true_weight * 100
        result = f"Predicted weight: {pred_weight:.2f} kg\nActual weight: {true_weight:.2f} kg\nError: {error:.2f}%"
    else:
        result = f"Predicted weight: {pred_weight:.2f} kg\nNo actual weight available"
    result_label.config(text=result)


# GUI
root = tk.Tk()
root.title("Cattle weight prediction")
root.geometry("500x400")

panel = Label(root)
panel.pack()

btn = Button(root, text="Select Image", command=open_image)
btn.pack()

result_label = Label(root, text="", font=("Arial", 14))
result_label.pack()

root.mainloop()