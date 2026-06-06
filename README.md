# 🧠 Neural Network from Scratch

A fully functional neural network built using **only NumPy** — no PyTorch, no TensorFlow, no magic.  
Trained to classify handwritten digits from the **MNIST dataset** with ~97% accuracy.

---

## 📌 Why This Project?

Most people use deep learning libraries without understanding what's happening underneath.  
This project peels back every layer — literally — so you can see:

- How **forward propagation** works mathematically
- How **backpropagation** computes gradients via the chain rule
- How **gradient descent** updates weights to minimize loss

---

## 🏗️ Architecture

```
Input (784)  →  Dense(128, ReLU)  →  Dense(64, ReLU)  →  Dense(10, Softmax)
```

- **Input**: 28×28 pixel images flattened to 784 features
- **Hidden layers**: Two dense layers with ReLU activation
- **Output**: 10 neurons (one per digit 0–9) with Softmax

---

## 📁 Project Structure

```
neural-net-from-scratch/
├── data/
│   ├── __init__.py
│   └── loader.py          # MNIST download & preprocessing
├── nn/
│   ├── __init__.py
│   ├── layers.py          # Dense layer (forward + backward)
│   ├── activations.py     # ReLU, Softmax
│   ├── loss.py            # Cross-entropy loss
│   ├── network.py         # Full network: train, predict
│   └── optimizer.py       # SGD optimizer
├── train.py               # Entry point: trains the model
├── evaluate.py            # Accuracy + confusion matrix plot
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/neural-net-from-scratch.git
cd neural-net-from-scratch
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
python train.py
```

### 4. Evaluate
```bash
python evaluate.py
```

---

## 📊 Results

| Metric        | Value     |
|---------------|-----------|
| Test Accuracy | ~97%      |
| Loss Function | Cross-Entropy |
| Optimizer     | SGD + Momentum |
| Epochs        | 20        |
| Batch Size    | 64        |

---

## 🧮 Key Concepts Implemented

- **Dense / Fully Connected Layer** — `W·x + b`
- **ReLU** — `max(0, x)` and its gradient
- **Softmax** — converts logits to probabilities
- **Cross-Entropy Loss** — measures prediction error
- **Backpropagation** — chain rule all the way down
- **Mini-batch SGD** — stochastic gradient descent with batches

---

## 📖 References

- [Nielsen — Neural Networks and Deep Learning (free book)](http://neuralnetworksanddeeplearning.com/)
- [CS231n — Backpropagation Notes](https://cs231n.github.io/optimization-2/)
- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/)

---

## 👤 Author

Built from scratch as a learning & portfolio project.  
Feel free to fork, star ⭐, or open issues!
