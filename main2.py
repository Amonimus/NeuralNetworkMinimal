from typing import List

import mnist
import numpy as np

from activation import Relu, Sigmoid, Tanh
from loss import Loss
from network2 import Network


def test1():
	# XOR input and output data
	x_input: np.ndarray = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])  # 4 samples, 2 features
	y_train: np.ndarray = np.array([[0], [1], [1], [0]])  # 4 targets

	# Network architecture: 2 inputs -> 2 hidden -> 1 output
	net: Network = Network(2, Loss.bce)
	net.add_layer(2, Tanh)  # Hidden layer activation
	net.add_layer(1, Sigmoid)  # Output layer (sigmoid)
	net.test(x_input, y_train, 10000, 0.5)


def test2():
	x_input: np.ndarray = np.array([[0.05, 0.10]])
	y_train: np.ndarray = np.array([[0.03]])

	net: Network = Network(2, Loss.mse)
	net.add_layer(2, Tanh)
	net.add_layer(1, Sigmoid)
	net.test(x_input, y_train, 10000, 0.5)


def test3():
	x_input: np.ndarray = np.array([[0.05, 0.10, 0.15, 0.20]])
	y_train: np.ndarray = np.array([[0.05, 0.35]])

	net: Network = Network(4, Loss.mse)
	net.add_layer(5, Tanh)
	net.add_layer(5, Tanh)
	net.add_layer(2, Sigmoid)
	net.test(x_input, y_train, 10000, 0.5)


def split_arr(arr: np.ndarray, size: int) -> List[np.ndarray]:
	return np.split(arr, range(size, arr.shape[0], size), axis=0)


def test4():
	mnist.datasets_url = 'https://raw.githubusercontent.com/fgnt/mnist/master/'

	train_images: np.ndarray = mnist.train_images()
	train_labels: np.ndarray = mnist.train_labels()
	# test_images: np.ndarray = mnist.test_images()
	# test_labels: np.ndarray = mnist.test_labels()

	image_batches = split_arr(train_images, 10)
	label_batches = split_arr(train_labels, 10)
	for image_batch, label_batch in zip(image_batches, label_batches):
		# Flatten images from (60000, 28, 28) to (60000, 784) and normalize
		x_input = image_batch.reshape(image_batch.shape[0], -1) / 255.0

		# One-hot encode labels: (60000,) -> (60000, 10)
		y_train = np.zeros((label_batch.size, 10))
		y_train[np.arange(label_batch.size), label_batch] = 1

		net: Network = Network(784, Loss.bce)
		net.add_layer(784, Relu)
		net.add_layer(28, Tanh)
		net.add_layer(10, Sigmoid)

		net.test(x_input, y_train, 10000, 0.5)


def main():
	# Set random seed for reproducibility
	np.random.seed(42)
	# test1()
	# test2()
	# test3()
	test4()


if __name__ == '__main__':
	main()
