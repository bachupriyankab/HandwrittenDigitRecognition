# Handwritten Digit Recognition using CNN

## Overview
This project is a Machine Learning application that recognizes handwritten digits using a Convolutional Neural Network (CNN). Users can draw digits on a canvas, and the trained model predicts the digit in real time.

## Features
- Handwritten digit prediction
- Interactive drawing canvas
- Real-time prediction
- CNN-based deep learning model
- User-friendly interface

## Technologies Used
- Python
- TensorFlow
- NumPy
- OpenCV

## Dataset
The model is trained using the MNIST dataset, which contains thousands of handwritten digit images from 0–9.

## Project Structure

```text
HandwrittenDigitRecognition/
│
├── app.py
├── model.py
├── trained_model.h5
├── requirements.txt
├── README.md
```

## How to Run the Project

### Step 1: Understanding the Project Idea

  Develop this project from scratch

### Step 2: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 3: Run the Application

```bash
python app.py
```

## Working
1. Draw a digit on the canvas.
2. The image is processed and resized.
3. The CNN model predicts the digit.
4. Prediction is displayed on the screen.

## Future Improvements
- Improve prediction accuracy
- Add support for letters and symbols
- Deploy as a web application
- Add dark mode UI

## Author
Priyanka

## License
This project is for educational and learning purposes.