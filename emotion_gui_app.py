import os
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image, ImageTk

from emotion_engine import (
    CLASS_LABELS,
    apply_dip_filter,
    decode_softmax,
    extract_face_roi,
    preprocess_face_array,
)

# Load trained model and use canonical alphabetical Keras label order
model = tf.keras.models.load_model("emotion_model.h5")
os.makedirs("saved_predictions", exist_ok=True)


def preprocess_image(path: str, equalize_hist: bool = False):
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        raise ValueError(f"Could not read image file: {path}")
    return preprocess_face_array(img_bgr, size=48, equalize_hist=equalize_hist)


def predict_emotion():
    file_path = filedialog.askopenfilename(title="Select Facial Image")
    if not file_path:
        return

    try:
        img_array, processed_u8 = preprocess_image(
            file_path, equalize_hist=bool(equalize_var.get())
        )
    except ValueError as exc:
        messagebox.showerror("Image Read Error", str(exc))
        return

    preds = model.predict(img_array, verbose=0)[0]
    top3 = decode_softmax(preds, top_k=3)
    result_text.set("\n".join(f"{label}: {pct:.2f}%" for label, pct in top3))

    # Save clean uint8 [0..255] image directly (fixes legacy * 255 modulo-256 negative overflow)
    predicted_label = top3[0][0]
    save_path = os.path.join("saved_predictions", f"{predicted_label}_{os.path.basename(file_path)}")
    cv2.imwrite(save_path, processed_u8)

    plt.figure(figsize=(6, 4))
    plt.bar(CLASS_LABELS, preds, color="#38BDF8")
    plt.title("Emotion Prediction (Alphabetical Keras Order)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("prediction_chart.png")
    plt.close()

    img_display = Image.open(file_path).resize((150, 150))
    photo = ImageTk.PhotoImage(img_display)
    image_label.config(image=photo)
    image_label.image = photo


def apply_filter_gui(filter_type: str):
    file_path = filedialog.askopenfilename(title="Select Image for Filtering")
    if not file_path:
        return

    img = cv2.imread(file_path)
    if img is None:
        messagebox.showerror("Image Read Error", f"Could not load image: {file_path}")
        return

    filtered = apply_dip_filter(img, filter_type)
    resized = cv2.resize(filtered, (300, 300), interpolation=cv2.INTER_NEAREST)
    cv2.imshow(f"{filter_type.capitalize()} Filter", resized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def webcam_emotion_detection():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Camera Error", "No accessible webcam was found on index 0.")
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            roi, (x, y, w, h) = extract_face_roi(frame)
            input_face, _ = preprocess_face_array(
                roi, size=48, equalize_hist=bool(equalize_var.get())
            )
            preds = model.predict(input_face, verbose=0)[0]
            label, confidence = decode_softmax(preds, top_k=1)[0]

            cv2.rectangle(frame, (x, y), (x + w, y + h), (56, 189, 248), 2)
            cv2.putText(
                frame,
                f"{label}: {confidence:.1f}%",
                (x, max(28, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (56, 189, 248),
                2,
            )
            cv2.imshow("Webcam Emotion Detection (Press Q to exit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    root = tk.Tk()
    root.title("FER-2013 Emotion Recognition Studio")
    root.geometry("460x720")
    root.configure(bg="#080D1A")

    equalize_var = tk.BooleanVar(value=False)

    tk.Label(
        root,
        text="Facial Emotion Recognition (48x48)",
        font=("Helvetica", 15, "bold"),
        bg="#080D1A",
        fg="#F1F5F9",
    ).pack(pady=15)

    tk.Checkbutton(
        root,
        text="Apply Histogram Equalization (opt-in)",
        variable=equalize_var,
        bg="#080D1A",
        fg="#94A3B8",
        selectcolor="#10192D",
    ).pack(pady=4)

    tk.Button(
        root,
        text="Upload Image & Predict",
        command=predict_emotion,
        bg="#38BDF8",
        fg="#080D1A",
        font=("Arial", 11, "bold"),
        width=34,
    ).pack(pady=10)

    tk.Label(
        root,
        text="DIP Image Filters",
        font=("Arial", 11, "bold"),
        bg="#080D1A",
        fg="#E2E8F0",
    ).pack(pady=(16, 4))

    tk.Button(root, text="Apply Gaussian Blur", command=lambda: apply_filter_gui("blur"), width=30).pack(pady=2)
    tk.Button(root, text="Apply Sharpen Kernel", command=lambda: apply_filter_gui("sharpen"), width=30).pack(pady=2)
    tk.Button(root, text="Apply Canny Edges", command=lambda: apply_filter_gui("edge"), width=30).pack(pady=2)

    tk.Label(
        root,
        text="Uploaded Image Preview",
        font=("Arial", 10),
        bg="#080D1A",
        fg="#94A3B8",
    ).pack(pady=(20, 4))
    image_label = tk.Label(root, bg="#10192D", width=150, height=150)
    image_label.pack(pady=4)

    tk.Label(
        root,
        text="Top 3 Predicted Emotions",
        font=("Arial", 10),
        bg="#080D1A",
        fg="#94A3B8",
    ).pack(pady=(16, 4))
    result_text = tk.StringVar()
    tk.Label(root, textvariable=result_text, font=("Consolas", 12), bg="#080D1A", fg="#38BDF8").pack()

    tk.Button(
        root,
        text="Start Webcam Emotion Detection",
        command=webcam_emotion_detection,
        width=34,
        bg="#6366F1",
        fg="#FFFFFF",
    ).pack(pady=16)

    tk.Label(
        root,
        text="Ahsan Khizar · FER-2013 Vision Lab",
        font=("Arial", 9),
        bg="#080D1A",
        fg="#64748B",
    ).pack(side="bottom", pady=10)

    root.mainloop()
