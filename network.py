"""network.py"""
import random
from typing import Callable, List, Tuple, Type, Union

from utils import Activation


class Neuron:
	"""The artificial neuron."""

	def __init__(self, activation: Type[Activation]):
		self.activation: Type[Activation] = activation
		self.x_inputs: List[Union[float, Neuron]] = []
		self.weights: List[float] = []
		self.bias: float = 0.0
		self.y_predicted: float = 0.0
		self.delta: float = 0.0

	def __str__(self) -> str:
		return f"Neuron({self.x_inputs})"

	def __repr__(self) -> str:
		return f"Neuron"

	@property
	def size(self) -> int:
		"""Returns Neuron's input width."""
		return len(self.x_inputs)

	@staticmethod
	def read_value(x: Union[float, 'Neuron']) -> float:
		"""Get's value from the input. If the input is another Neuron, gets its output."""
		if isinstance(x, Neuron):
			return x.y_predicted
		else:
			return x

	def set(self, x_inputs: List[Union[float, 'Neuron']]) -> None:
		"""Connects the array of inputs to the Neuron."""
		self.x_inputs = x_inputs
		self.reset()

	def reset(self) -> None:
		"""Randomizes Neuron's weights and biases"""
		self.weights = [random.uniform(-0.5, 0.5) for _ in range(self.size)]
		self.bias = random.uniform(-0.5, 0.5)

	def forward(self) -> None:
		"""Forward propagation"""
		assert len(self.x_inputs) == len(self.weights)
		value: float = self.bias
		for x, w in zip(self.x_inputs, self.weights):
			value += self.read_value(x) * w
		self.y_predicted = self.activation.straight(value)


class Layer:
	"""Iterable list of Neurons, assists in operating with them as a group."""

	def __init__(self, size: int, activation: Type[Activation]):
		self.activation: Type[Activation] = activation
		self.neurons: List[Neuron] = [Neuron(self.activation) for _ in range(size)]

	def __str__(self) -> str:
		return f"Layer({self.neurons})"

	def __repr__(self) -> str:
		return f"Layer"

	def __getitem__(self, idx: int) -> Neuron:
		"""Allows returning the Neuron at index with 'layer[idx]'."""
		assert 0 <= idx < self.size
		return self.neurons[idx]

	def __iter__(self):
		"""Allows iteration with 'for n in layer'."""
		for neuron in self.neurons:
			yield neuron

	@property
	def size(self) -> int:
		"""Returns the count of Neurons."""
		return len(self.neurons)

	@property
	def output(self) -> List[float]:
		"""Returns the output of all Neurons."""
		return [neuron.y_predicted for neuron in self]

	def set(self, x_inputs: List[Union[float, 'Neuron']]) -> None:
		"""Connects the array of inputs to all Neurons."""
		for neuron in self:
			neuron.set(x_inputs)

	def forward(self) -> None:
		"""Forward propagation"""
		for neuron in self:
			neuron.forward()


class Network:
	"""The Artificial Neural Network."""

	def __init__(self, layer_sizes: List[Tuple[Type[Activation], int]], loss: Callable):
		self.layers: List[Layer] = []
		self.loss: Callable = loss

		for layer_idx, layer_definition in enumerate(layer_sizes):
			layer: Layer = Layer(layer_definition[1], layer_definition[0])
			self.layers.append(layer)
			if layer_idx > 0:
				layer.set(self.layers[layer_idx - 1].neurons)

	@property
	def input_layer(self) -> Layer:
		"""Returns the first Layer"""
		return self.layers[0]

	@property
	def output_layer(self) -> Layer:
		"""Returns the last Layer"""
		return self.layers[-1]

	def set(self, x_input: List[float]) -> None:
		"""Connects the array of inputs to all Neurons at the Input layer in 1:1 correlation."""
		for x, neuron in zip(x_input, self.input_layer):
			neuron.set([x])

	def predict(self) -> List[float]:
		"""Performs calculation with the Neurons and returns the result."""
		for layer in self.layers:
			layer.forward()
		return self.output_layer.output

	@staticmethod
	def classify(array: list) -> int:
		"""Returns the index of the Neuron with the largest value."""
		return array.index(max(array))

	def train(
			self,
			y_expect: List[float],
			learning_rate: float,
			max_epochs: int,
			is_classification: bool = False
	) -> None:
		"""Dynamic network training"""

		error_threshold: float = 0.000000000001

		for epoch in range(max_epochs):
			result: List[float] = self.predict()
			output_error: float = self.loss(y_expect, result)

			if epoch % 100 == 0:
				print(f"Epoch {epoch}, Output: {[round(r, 4) for r in result]}, Expected: {[round(y, 4) for y in y_expect]} , Error: {output_error:.12f}")
				if is_classification:
					prediectd_label: int = self.classify(result)
					expected_label: int = self.classify(y_expect)
					print(f"Classified label: {prediectd_label}, Expected label: {expected_label}")

			if output_error < error_threshold:
				print(f"Stopping early at epoch {epoch}, final error: {output_error:.16f}")
				return

			if epoch < max_epochs:
				self.backward_pass(y_expect, learning_rate)
			else:
				print("Exhausted training epochs")

	def backward_pass(self, y_expect: List[float], learning_rate: float) -> None:
		"""Gradient Descent Backpropagation learning."""

		# Step 1: Calculate deltas for output layer
		for target_y, neuron in zip(y_expect, self.output_layer):
			# For output layer: δ = (y - ŷ) * σ'(z)
			#TODO: Only correct in specific cases?
			error: float = neuron.y_predicted - target_y
			neuron.delta = neuron.activation.derivative(neuron.y_predicted) * error

		# Step 2: Calculate deltas for other layers
		for layer_idx in range(len(self.layers) - 2, -1, -1):
			# Iterate backwards through hidden layers and input layer
			next_layer: Layer = self.layers[layer_idx + 1]
			for x_idx, neuron in enumerate(self.layers[layer_idx]):
				# For hidden layer: δⱼ = σ'(zⱼ) * Σ(δₖ * wₖⱼ)
				sum_delta_weights: float = 0.0
				for next_n in next_layer:
					sum_delta_weights += next_n.delta * next_n.weights[x_idx]
				neuron.delta = neuron.activation.derivative(neuron.y_predicted) * sum_delta_weights

		# Step 3: Update weights and biases for all layers
		for layer in self.layers:
			for neuron in layer:
				# Δw = -η * δ * x
				for x_i in range(neuron.size):
					neuron.weights[x_i] -= learning_rate * neuron.delta * neuron.read_value(neuron.x_inputs[x_i])
				# Δb = -η * δ
				neuron.bias -= learning_rate * neuron.delta
