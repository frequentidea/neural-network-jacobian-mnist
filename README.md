# Neural Network Jacobian on MNIST

Which pixels make a neural network think a digit is a 7? This project trains a small network on MNIST and draws the answer on top of the image.

The network, its training and the Jacobian are written from scratch in NumPy.

![Heatmap of pixel sensitivity over a handwritten 7](heatmap.png)

**Red** pixels push the network towards "7" when they get brighter. **Blue** pixels push it away.

## How it works

1. A fully connected network (784 → 128 → 64 → 10, ReLU and softmax) is trained with mini-batch gradient descent.
2. For one test image, the gradient of each output probability is propagated back to the input pixels. This gives the Jacobian, a 10 × 784 matrix.
3. The row for class 7 is reshaped to 28 × 28 and drawn over the digit as a heatmap.

## Run it

```bash
pip install numpy matplotlib tensorflow
python nn.py
```

The first run downloads MNIST, trains for 10 epochs and saves the weights to `mnist_dnn.pkl`. Later runs load the saved weights. Delete that file to train again.

TensorFlow is only used to download the dataset.

To look at another digit, change `X_test[0]` (the image) and `J[7]` (the class) near the end of `nn.py`.

## Limits

- The heatmap explains one image at a time, not the network as a whole.
- It shows how sensitive the output is to small pixel changes, which isn't the same as how important each pixel is.
