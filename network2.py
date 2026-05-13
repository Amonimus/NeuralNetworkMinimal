from typing import List, Type, Callable

import mnist
import numpy as np

from activation import Relu, Activation, Sigmoid, Tanh
from loss import Loss


class Layer:
	def __init__(self, in_size: int, out_size: int, activation: Type[Activation]):
		# Initialize weights and biases with He initialization for ReLU compatibility
		if activation == Relu:
			scale = np.sqrt(2.0 / in_size)
		else:
			scale = 0.5

		# Initialize weights and biases randomly
		self.W: np.ndarray = np.random.randn(in_size, out_size) * scale  # weights
		self.b: np.ndarray = np.random.randn(1, out_size) * scale  # bias

		self.activation: Type[Activation] = activation

		# Storage
		self.x: np.ndarray | None = None  # previous layer output
		self.z: np.ndarray | None = None  # preactivation
		self.o: np.ndarray | None = None  # output
		self.dW: np.ndarray | None = None
		self.db: np.ndarray | None = None

	def forward(self, input_data: np.ndarray) -> np.ndarray:
		self.x = input_data  # Store input for backward pass
		self.z = np.dot(input_data, self.W) + self.b
		self.o = self.activation.straight(self.z)  # Hidden layer activation
		return self.o

	def backward(self, upstream_gradient, is_output: bool) -> np.ndarray:
		if is_output:
			dz = upstream_gradient
		else:
			local_gradient: np.ndarray = self.activation.derivative(self.z)
			dz = upstream_gradient * local_gradient

		# Compute gradients for parameters
		batch_size: int = self.x.shape[0]
		# Gradients for weights and bias
		self.dW = np.dot(self.x.T, dz) / batch_size
		self.db = np.sum(dz, axis=0, keepdims=True) / batch_size

		pass_gradient: np.ndarray = np.dot(dz, self.W.T)  # Gradient to pass to previous layer
		return pass_gradient

	def update(self, learning_rate: float) -> None:
		self.W -= learning_rate * self.dW
		self.b -= learning_rate * self.db


class Network:
	def __init__(self, input_size: int, loss_function: Callable):
		self.input_size: int = input_size
		self.layers: List[Layer] = []
		self.loss_history: List[np.floating] = []
		self.loss_function: Callable = loss_function

	def add_layer(self, layer_size: int, activation: Type[Activation]):
		if self.layers:
			input_size = self.last_layer.W.shape[1]
		else:
			input_size = self.input_size
		self.layers.append(Layer(input_size, layer_size, activation))

	@property
	def last_layer(self) -> Layer:
		"""Returns last layer"""
		return self.layers[-1]

	@property
	def y_pred(self) -> np.ndarray:
		return self.last_layer.o

	def forward(self, x_input: np.ndarray) -> np.ndarray:
		"""Forward pass"""
		current: np.ndarray = x_input
		for layer in self.layers:
			current = layer.forward(current)
		return current

	def backward(self, y_train: np.ndarray) -> None:
		"""Backward pass"""

		# Output layer: gradient starts from loss derivative
		upstream_gradient = self.y_pred - y_train  # Derivative of sigmoid + BCE combined
		upstream_gradient = self.last_layer.backward(upstream_gradient, True)

		# Skip output layer
		for i in range(len(self.layers) - 2, -1, -1):
			upstream_gradient = self.layers[i].backward(upstream_gradient, False)

	def train(self, x_input: np.ndarray, y_train: np.ndarray, epochs: int, learning_rate: float) -> None:
		loss_threshold: float = 1e-8
		# Training loop
		for epoch in range(epochs):
			self.forward(x_input)

			loss: np.floating = self.loss_function(y_train, self.y_pred)
			self.loss_history.append(loss)

			self.backward(y_train)

			# Update parameters
			for layer in reversed(self.layers):
				layer.update(learning_rate)

			if loss < loss_threshold:
				print(f"Epoch {epoch}, Loss: {loss:.6f}")
				break

			# Print loss every 1000 epochs
			if epoch % 1000 == 0:
				print(f"Epoch {epoch}, Loss: {loss:.6f}")

	def predict(self, x_input: np.ndarray) -> np.ndarray:
		return self.forward(x_input)

	def test(self, x_input: np.ndarray, y_train: np.ndarray, epochs: int, learning_rate: float) -> None:
		print("======")
		print(x_input.shape, y_train.shape)
		self.train(x_input, y_train, epochs, learning_rate)
		# Test the trained network
		print("Input -> Output (rounded)")
		predictions: np.ndarray = self.predict(x_input)
		for i, x in enumerate(x_input):
			prediction: float = predictions[i][0]
			print(f"{x} -> {prediction:.4f}")

