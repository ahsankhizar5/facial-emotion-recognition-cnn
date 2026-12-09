# Facial Emotion Recognition CNN (FER-2013 Vision Lab)

**Live Interactive Lab:** [ahsankhizar5.github.io/facial-emotion-recognition-cnn](https://ahsankhizar5.github.io/facial-emotion-recognition-cnn/)

![FER-2013 Vision Lab Preview](docs/vision-hero.png)

I built this 48x48 grayscale CNN in TensorFlow and Keras for a Digital Image Processing project on the FER-2013 dataset (35,887 faces across 7 emotions). When I came back to audit my desktop GUI and saved outputs, I didn't expect four real computer vision bugs hiding inside 123 lines of Tkinter code.

I didn't want to sweep those bugs under the rug. I've kept the original `train_emotion_model.py` and `emotion_model.h5` (10.1 MB) right where they belong, moved every preprocessing, filtering, ROI cropping, and softmax decoding step into `emotion_engine.py`, fixed `emotion_gui_app.py`, and built the interactive browser lab above so you can inspect each stage yourself.

## Four Real Computer Vision Bugs I Found and Fixed

1. **Alphabetical Label-Order Scramble (`4=Neutral`, `5=Sad`, `6=Surprise`)**
   Keras `flow_from_directory` maps folder names alphabetically (`angry, disgust, fear, happy, neutral, sad, surprise`). I'd hardcoded `['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']` inside `emotion_gui_app.py`, so Neutral, Sad, and Surprise predictions weren't even mapped to the right labels. Now `emotion_engine.py` locks `CLASS_LABELS` to alphabetical order and checks it against `data/train/`.
2. **Uint8 Photo-Negative Overflow (`processed_img * 255`)**
   `cv2.resize` already returns `uint8` pixels in `[0, 255]`. Writing `processed_img * 255` wrapped values modulo 256 (`x * 255 = -x mod 256`), so every saved portrait in `saved_predictions/` turned into an inverted photo negative. I fixed the app to save clean 8-bit arrays directly.
3. **Train vs Inference Contrast Drift**
   `train_emotion_model.py` rescales raw grayscale crops by `1/255` without histogram equalization, yet my upload handler ran `cv2.equalizeHist` while webcam mode didn't. Now `preprocess_face_array()` defaults to `equalize_hist=False` and exposes equalization as an opt-in GUI checkbox.
4. **Full-Room Webcam Squashing & Null Guards**
   Webcam mode used to squash the entire room frame down to 48x48 without cropping a face first, and it didn't guard `cap.isOpened()` or `cv2.imread(...) is None`. I added `extract_face_roi()` to detect frontal faces when a Haar cascade is present and fall back safely to a centered square crop.

## Dataset Split & 839,047-Parameter Breakdown

The bundled `data/` tree holds **28,709 training faces** and **7,178 validation faces** (`35,887` total) at `48x48` grayscale:

| Keras Index | Emotion | Train Count | Validation Count | Balanced Weight |
| :---: | :--- | :---: | :---: | :---: |
| `0` | `angry` | 3,995 | 958 | `1.0266` |
| `1` | `disgust` | 436 | 111 | `9.4066` |
| `2` | `fear` | 4,097 | 1,024 | `1.0010` |
| `3` | `happy` | 7,215 | 1,774 | `0.5684` |
| `4` | `neutral` | 4,965 | 1,233 | `0.8260` |
| `5` | `sad` | 4,830 | 1,247 | `0.8491` |
| `6` | `surprise` | 3,171 | 831 | `1.2934` |

Count the exact layers in `train_emotion_model.py` and you'll find **839,047 trainable parameters**: `Conv2D(32)` takes 320, `Conv2D(64)` takes 18,496, `Dense(128)` after `Flatten(6400)` takes **819,328 (97.65%)**, and the 7-way softmax head takes 903. Pair that Dense bottleneck with the 16.5x Happy-to-Disgust skew, and you'll see right away why inverse-frequency class weights matter.

## Run Headless Tests (No GPU Required)

You don't need TensorFlow installed just to verify preprocessing, DIP filters, ROI cropping, class weights, and alphabetical label decoding. I've also added `pytest.ini` so pytest skips scanning the 35,887 images under `data/` and finishes in under two seconds:

```bash
git clone https://github.com/ahsankhizar5/facial-emotion-recognition-cnn.git
cd facial-emotion-recognition-cnn
pip install numpy opencv-python-headless pytest
pytest -v
```

If you'd like to launch the updated Tkinter desktop GUI or retrain the Keras model locally, install the full stack:

```bash
pip install -r requirements.txt
python emotion_gui_app.py
```

## Project Layout

```text
facial-emotion-recognition-cnn/
├── emotion_engine.py          # Tested preprocessing, DIP filters, ROI crop, and Keras label decoder
├── emotion_gui_app.py         # Updated Tkinter desktop GUI importing emotion_engine.py
├── train_emotion_model.py     # Original 2-block TensorFlow/Keras CNN training script
├── emotion_model.h5           # Trained 839,047-parameter Keras checkpoint (10.1 MB)
├── tests/
│   └── test_emotion_engine.py # 6 headless OpenCV + NumPy pytest checks
├── docs/
│   ├── index.html             # Live 48x48 Canvas Vision & Label-Order Lab (GitHub Pages)
│   └── samples/               # 7 real FER-2013 48x48 validation faces + negative bug sample
├── data/                      # FER-2013 train/ (28,709) and validation/ (7,178) grayscale folders
├── pytest.ini
├── requirements.txt
└── README.md
```

## License & Author

MIT Licensed. Built by [Ahsan Khizar](https://ahsankhizar.me) ([LinkedIn](https://www.linkedin.com/in/ahsankhizar5/) · [GitHub](https://github.com/ahsankhizar5)).
