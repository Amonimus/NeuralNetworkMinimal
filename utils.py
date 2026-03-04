"""utils.py"""
import math

from typing import List


class Activation:
	"""Abstract"""

	@staticmethod
	def straight(x: float) -> float:
		raise NotImplementedError

	@staticmethod
	def derivative(x: float) -> float:
		raise NotImplementedError


class Flat(Activation):
	"""Passes the input as-is."""

	@staticmethod
	def straight(x: float) -> float:
		return x

	@staticmethod
	def derivative(x: float) -> float:
		return 1


class Sigmoid(Activation):
	"""A curved function."""

	@staticmethod
	def straight(x: float) -> float:
		if x < 0:
			return 1 - 1/(1 + math.exp(x))
		else:
			return 1/(1 + math.exp(-x))

	@staticmethod
	def derivative(x: float) -> float:
		return x * (1 - x)


class Relu(Activation):
	"""Checks if the input is non-zero."""

	@staticmethod
	def straight(x: float) -> float:
		if x > 0:
			return x
		else:
			return 0

	@staticmethod
	def derivative(x: float) -> float:
		if x > 0:
			return 1
		else:
			return 0


class Softmax(Activation):
	"""Transforms the array into a probability distribution"""
	# Should only be used by the output layer as of whole instead of individual neurons.

	@staticmethod
	def straight(x: List[float]) -> List[float]:
		exponents: List[float] = []
		for element in x:
			exponents.append(math.exp(element))
		summ: float = sum(exponents)
		for i in range(len(exponents)):
			exponents[i] = exponents[i] / summ
		return exponents

	@staticmethod
	def derivative(softmax: List[float]) -> List[float]:
		d_softmax = [1 - v for v in softmax]
		product: List[float] = []
		for a, b in zip(softmax, d_softmax):
			product.append(a * b)
		return product


class SoftmaxWithCrossEntropy:
	"""Combines softmax with cross-entropy for numerical stability"""

	@staticmethod
	def forward(x: List[float]) -> List[float]:
		# Stable softmax
		max_x = max(x)
		exponents = [math.exp(xi - max_x) for xi in x]
		sum_exp = sum(exponents)
		return [e / sum_exp for e in exponents]

	@staticmethod
	def backward(y_true: List[float], y_pred: List[float]) -> List[float]:
		# Combined derivative of softmax + cross-entropy
		return [y_pred[i] - y_true[i] for i in range(len(y_pred))]

class Loss:
	@staticmethod
	def mse(expected_list: List[float], predicted_list: List[float]) -> float:
		"""Mean Squared Error. Large differences are penalized more strongly."""
		assert len(expected_list) == len(predicted_list)
		errors: float = 0.0
		for expected, predicted in zip(expected_list, predicted_list):
			errors += (expected - predicted) ** 2
		return errors / len(predicted_list)

	@staticmethod
	def mae(expected_list: List[float], predicted_list: List[float]) -> float:
		"""Mean Absolute Error. Provides average difference."""
		assert len(expected_list) == len(predicted_list)
		errors: float = 0.0
		for expected, predicted in zip(expected_list, predicted_list):
			errors += abs(expected - predicted)
		return errors / len(predicted_list)

	@staticmethod
	def bce(expected_list: List[float], predicted_list: List[float]) -> float:
		"""Categorical Cross-Entropy. Used for classification. Penalizes assigning low confidence to the correct class."""
		assert len(expected_list) == len(predicted_list)
		epsilon: float = 0.0000000001
		errors: float = 0.0
		for expected, predicted in zip(expected_list, predicted_list):
			if predicted <= 0:
				predicted = epsilon
			elif predicted >= 1:
				predicted = 1 - epsilon
			errors += expected * math.log(predicted)
		return -errors
