from typing import List

import mnist

from network import Network
from utils import Flat, Loss, Relu, Sigmoid


def test1():
	#TODO: This doesn't work
	print("# Test 1. XOR")
	x_inputs: List[List[List[float]]] = [[[0, 0]], [[0, 1]], [[1, 0]], [[1, 1]]]
	y_expects: List[List[List[float]]] = [[[0]], [[1]], [[1]], [[0]]]

	network: Network = Network([(Flat, 2), (Sigmoid, 2), (Flat, 1)], Loss.mse)

	for x_input, y_expect in zip(x_inputs, y_expects):
		x_input_flat: List[float] = [x for x_column in x_input for x in x_column]
		y_input_flat: List[float] = [y for y_column in y_expect for y in y_column]

		network.set(x_input_flat)
		print(f"Actual data: {y_input_flat}")
		print(f"Initial prediction: {network.predict()}")
		network.train(y_input_flat, 1, 1500)

	for x_input, y_expect in zip(x_inputs, y_expects):
		x_input_flat: List[float] = [x for x_column in x_input for x in x_column]
		y_input_flat: List[float] = [y for y_column in y_expect for y in y_column]
		network.set(x_input_flat)
		print(f"Actual data: {y_input_flat}")
		print(f"Final prediction: {network.predict()}")


def test2():
	print("# Test 2. 2 inputs, 1 outputs, no hidden layers")
	x_input: List[List[float]] = [[0.05, 0.10]]
	y_expect: List[List[float]] = [[0.03]]

	x_input_flat: List[float] = [x for x_column in x_input for x in x_column]
	x_size: int = len(x_input_flat)
	y_input_flat: List[float] = [y for y_column in y_expect for y in y_column]
	y_size: int = len(y_input_flat)

	network: Network = Network([(Flat, x_size), (Sigmoid, y_size)], Loss.mse)
	network.set(x_input_flat)
	print(f"Actual data: {y_input_flat}")
	print(f"Initial prediction: {network.predict()}")
	network.train(y_input_flat, 20, 15000)
	print(f"Final prediction: {network.predict()}")


def test3():
	print("# Test 3. 4 inputs, 2 outputs, 2 hidden layers")
	x_input: List[List[float]] = [[0.05, 0.10, 0.15, 0.20]]
	y_expect: List[List[float]] = [[0.05, 0.35]]

	x_input_flat: List[float] = [x for x_column in x_input for x in x_column]
	x_size: int = len(x_input_flat)
	y_input_flat: List[float] = [y for y_column in y_expect for y in y_column]
	y_size: int = len(y_input_flat)

	network: Network = Network([(Flat, x_size), (Sigmoid, 5), (Sigmoid, 5), (Sigmoid, y_size)], Loss.mse)
	network.set(x_input_flat)
	print(f"Actual data: {y_input_flat}")
	print(f"Initial prediction: {network.predict()}")
	network.train(y_input_flat, 20, 15000)
	print(f"Final prediction: {network.predict()}")


def test4():
	#TODO: This doesn't work
	print("# Test 4. MNIST")
	mnist.datasets_url = 'https://raw.githubusercontent.com/fgnt/mnist/master/'

	train_images: List[List[List[int]]] = mnist.train_images().tolist()
	train_labels: List[int] = mnist.train_labels().tolist()
	test_images: List[List[List[int]]] = mnist.test_images().tolist()
	test_labels: List[int] = mnist.test_labels().tolist()

	x_size: int = len(train_images[0]) * len(train_images[0][0])
	print(f"Image size: {x_size}")
	y_size: int = len(set(train_labels))
	print(f"Labels: {y_size}")

	network: Network = Network([(Flat, x_size), (Relu, 128), (Relu, 64), (Sigmoid, y_size)], Loss.bce)

	for image_data, image_label in zip(train_images, train_labels):
		x_input_flat: List[float] = [x for x_column in image_data for x in x_column]
		y_input_flat: List[float] = [1.0 if i == image_label else 0.0 for i in range(y_size)]
		network.set(x_input_flat)
		network.train(y_input_flat, 2, 500, True)

	for image_data, image_label in zip(test_images, test_labels):
		x_input_flat: List[float] = [x for x_column in image_data for x in x_column]
		y_input_flat: List[float] = [1.0 if i == image_label else 0.0 for i in range(y_size)]
		network.set(x_input_flat)
		print(f"Expected: {image_label}, Classofoed: {network.classify(network.predict())}")


def main():
	test1()
	# test2()
	# test3()
	# test4()


if __name__ == '__main__':
	main()
