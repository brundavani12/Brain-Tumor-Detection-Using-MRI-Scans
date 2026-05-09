import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import tensorflow as tf

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model("model.h5")

classes = ["Glioma", "Meningioma", "Pituitary", "No Tumor"]
IMG_SIZE = 128

# =========================
# PREDICT FUNCTION
# =========================
def predict_image(path):
    img = cv2.imread(path)

    if img is None:
        return "Invalid Image", 0

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    return classes[class_index], confidence

# =========================
# UPLOAD FUNCTION
# =========================
def upload_image():
    file_path = filedialog.askopenfilename()

    if file_path:
        # Display image
        img = Image.open(file_path)
        img = img.resize((250, 250))
        img = ImageTk.PhotoImage(img)

        panel.config(image=img)
        panel.image = img

        # Prediction
        result, conf = predict_image(file_path)

        result_label.config(
            text=f"Prediction: {result}\nConfidence: {conf*100:.2f}%",
            fg="green" if result != "No Tumor" else "blue"
        )

# =========================
# GUI DESIGN
# =========================
root = tk.Tk()
root.title("Brain Tumor Detection")
root.geometry("450x600")
root.configure(bg="#f0f4f7")

# Title
title = tk.Label(
    root,
    text="Brain Tumor Detection",
    font=("Arial", 18, "bold"),
    bg="#f0f4f7",
    fg="#333"
)
title.pack(pady=15)

# Upload Button
btn = tk.Button(
    root,
    text="Upload MRI Image",
    command=upload_image,
    font=("Arial", 12),
    bg="#4CAF50",
    fg="white",
    padx=10,
    pady=5
)
btn.pack(pady=10)

# Image Panel
panel = tk.Label(root, bg="#f0f4f7")
panel.pack(pady=20)

# Result Label
result_label = tk.Label(
    root,
    text="Prediction will appear here",
    font=("Arial", 14),
    bg="#f0f4f7",
    fg="#555"
)
result_label.pack(pady=20)

# Footer
footer = tk.Label(
    root,
    text="AI Based Brain Tumor Detection",
    font=("Arial", 10),
    bg="#f0f4f7",
    fg="#888"
)
footer.pack(side="bottom", pady=10)

root.mainloop()