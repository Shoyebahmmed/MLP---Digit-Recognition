# MLP Neural Network - Digit Recognition (Deconstructed and Standard)

This repository contains a Jupyter Notebook demonstrating two approaches to Multi-Layer Perceptron (MLP) based digit recognition using the `load_digits` dataset from `sklearn`:

1.  **Standard `MLPClassifier`**: Utilizing `sklearn`'s pre-built MLP.
2.  **Deconstructed MLP**: Building an MLP from scratch using NumPy to understand the underlying mechanisms (forward pass, backpropagation, and gradient descent).

The notebook also includes performance evaluations for both models, such as accuracy, confusion matrices, and classification reports.

## 1. Standard `MLPClassifier` (Main Code)

This section showcases the straightforward application of `sklearn`'s `MLPClassifier` for digit recognition. It's a quick way to get a high-performing model with minimal code.

### Implementation Details:

*   **Dataset:** `load_digits` from `sklearn.datasets` (8x8 pixel images of handwritten digits, 0-9).
*   **Model:** `MLPClassifier` with one hidden layer of 64 neurons (`hidden_layer_sizes=(64,)`) and `max_iter=500`.
*   **Training:** The model is trained on `X_train` and `y_train`.
*   **Prediction:** Predictions are made on `X_test`.
*   **Evaluation:** Accuracy is calculated using `accuracy_score`.

### Key Results:

*   **Accuracy:** Achieved a high accuracy of approximately **0.9806**.
*   **Confusion Matrix:** Visualized to show the distribution of correct and incorrect predictions.
*   **Classification Report:** Provides detailed metrics including precision, recall, and f1-score for each digit class, showing excellent performance across the board.

## 2. Building a Simple Neural Network from Scratch (Deconstructed MLP)

This section breaks down the MLP into its fundamental components, implementing each step manually using NumPy. This provides a deeper insight into how neural networks function.

### Implementation Details:

*   **Activation Functions:** Custom `relu` and `softmax` functions are defined.
*   **Parameter Initialization:** Weights (`W1`, `W2`) and biases (`b1`, `b2`) are randomly initialized for a network with one hidden layer of 64 neurons.
*   **Forward Pass:** A `forward_pass` function computes the output probabilities given an input, weights, and biases.
*   **Loss Function:** `cross_entropy_loss` is implemented to quantify the difference between predicted and true labels.
*   **Backpropagation:** A `backward_pass` function calculates the gradients of the loss with respect to the weights and biases.
*   **Parameter Update:** An `update_parameters` function adjusts the weights and biases using gradient descent with a specified `learning_rate`.
*   **Training Loop:** The network is trained over `500` epochs, iteratively performing forward pass, calculating loss, backpropagation, and parameter updates.

### Key Results:

*   **Accuracy:** Achieved an accuracy of approximately **0.9528** after training.
*   **Loss Reduction:** The training loss decreased significantly over epochs, indicating successful learning.
*   **Confusion Matrix:** Visualized to analyze the deconstructed model's classification performance per digit.
*   **Classification Report:** Provides precision, recall, and f1-score for each digit class, demonstrating robust performance for a custom-built model.

## Performance Comparison

| Feature              | Standard `MLPClassifier` (sklearn) | Deconstructed MLP (NumPy) |
| :------------------- | :--------------------------------- | :------------------------ |
| **Accuracy**         | ~0.9806                            | ~0.9528                   |
| **Ease of Use**      | High (single function call)        | Low (manual implementation)|
| **Complexity**       | Low (abstracted)                   | High (explicit layers, activations, backprop) |
| **Optimization**     | Highly optimized C/C++ backend     | Pure Python/NumPy, basic gradient descent |
| **Insights Gained**  | Practical application              | Deep understanding of NN mechanics |

Both models successfully perform digit recognition. The `sklearn` `MLPClassifier` offers superior performance and convenience due to its highly optimized implementation and advanced features. However, building the MLP from scratch provides invaluable insights into the inner workings of neural networks, making it a powerful educational exercise.

## How to Use

1.  Clone this repository:
    ```bash
    git clone <repository_url>
    cd <repository_name>
    ```
2.  Open the Jupyter Notebook (e.g., `digit_recognition_mlp.ipynb`) in Google Colab or your local Jupyter environment.
3.  Run the cells sequentially to see the implementation and results for both the standard and deconstructed MLP models.

Feel free to explore and modify the code to experiment with different network architectures or hyperparameters!
