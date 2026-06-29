<div align="center">

# 🤖 AI Handwritten Digit Recognition

### *A Deep Learning & Computer Vision project built with PyTorch*

<p>

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
<img src="https://img.shields.io/badge/CNN-Deep%20Learning-success?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Computer%20Vision-MNIST-blueviolet?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Accuracy-99.21%25-brightgreen?style=for-the-badge"/>
<img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge"/>

</p>

*A Convolutional Neural Network (CNN) trained on the MNIST dataset that recognizes handwritten digits through an interactive desktop application built with Pygame.*

</div>

---

# 📸 Project Demo

|           Interactive Drawing Application           |                    Model Predictions                   |
| :-------------------------------------------------: | :----------------------------------------------------: |
| <img src="assets/handwritten_demo.png" width="450"> | <img src="assets/prediction_examples.png" width="450"> |

---

# 📖 About

This project was built to explore the fundamentals of **Deep Learning**, **Computer Vision**, and **PyTorch** by developing a complete handwritten digit recognition pipeline.

The journey began with a **Feedforward Neural Network (FNN)** achieving **97.51%** accuracy. To improve image recognition performance, the architecture was redesigned using a **Convolutional Neural Network (CNN)**, increasing the test accuracy to **99.21%** while significantly improving handwritten digit recognition.

Users can draw their own digits using an interactive **Pygame** application, where the model preprocesses the drawing and predicts the digit along with its confidence score.

---

# ✨ Features

* 🧠 Custom Convolutional Neural Network (CNN)
* ✍️ Interactive digit drawing interface
* 🎯 Real-time handwritten digit prediction
* 📈 Confidence score for every prediction
* 🖼 Automatic image preprocessing
* 📊 Model evaluation on the MNIST dataset
* 📂 Clean and modular project structure

---

# 📊 Results

| Model                            | Test Accuracy |
| :------------------------------- | ------------: |
| Feedforward Neural Network       |    **97.51%** |
| **Convolutional Neural Network** | **99.21%** 🚀 |

The CNN learns spatial features such as edges, curves, and shapes, making it significantly better suited for image recognition than a traditional Feedforward Neural Network.

---

# 🛠 Tech Stack

| Technology     | Usage                                 |
| -------------- | ------------------------------------- |
| 🐍 Python      | Programming Language                  |
| 🔥 PyTorch     | Deep Learning Framework               |
| 🖼 Torchvision | MNIST Dataset & Image Transformations |
| 🎮 Pygame      | Interactive GUI                       |
| 🖼 Pillow      | Image Processing                      |
| 📊 Matplotlib  | Prediction Visualization              |

---

# 📂 Project Structure

```text
ai-handwritten-digit-recognition
│
├── assets/
│   ├── handwritten_demo.png
│   └── prediction_examples.png
│
├── models/
│   └── digit_classifier.pth
│
├── src/
│   ├── draw.py
│   ├── evaluate.py
│   ├── model.py
│   ├── predict.py
│   ├── preprocess.py
│   └── train.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 🚀 Getting Started

### Clone the repository

```bash
git clone https://github.com/SanikaLobo/ai-handwritten-digit-recognition.git
```

### Navigate to the project

```bash
cd ai-handwritten-digit-recognition
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Launch the application

```bash
python3 src/draw.py
```

Draw a digit, press **S** to predict, and **C** to clear the canvas.

---

# 🎯 Future Improvements

* [ ] Add clickable **Predict** and **Clear** buttons
* [ ] Display predictions directly inside the application
* [ ] Improve preprocessing for more natural handwriting
* [ ] Build a Streamlit web application
* [ ] Deploy the project online

---

<div align="center">

### 👩‍💻 Author

**Sanika Lobo**

⭐ *If you enjoyed this project, consider starring the repository!*

</div>
