import numpy as np


class Activation:
	@staticmethod
	def straight(x: np.ndarray) -> np.ndarray:
		raise NotImplementedError

	@staticmethod
	def derivative(x: np.ndarray) -> np.ndarray:
		raise NotImplementedError


class Tanh(Activation):
	@staticmethod
	def straight(x: np.ndarray) -> np.ndarray:
		return np.tanh(x)

	@staticmethod
	def derivative(x: np.ndarray) -> np.ndarray:
		return 1 - (np.tanh(x) ** 2)


class Sigmoid(Activation):
	@staticmethod
	def straight(x: np.ndarray) -> np.ndarray:
		return 1 / (1 + np.exp(-x))

	@staticmethod
	def derivative(x: np.ndarray) -> np.ndarray:
		sig: np.ndarray = 1 / (1 + np.exp(-x))
		return sig * (1 - sig)


class Relu(Activation):
	@staticmethod
	def straight(x: np.ndarray) -> np.ndarray:
		return np.maximum(0, x)

	@staticmethod
	def derivative(x: np.ndarray) -> np.ndarray:
		return (x > 0).astype(float)


class Linear(Activation):
	@staticmethod
	def straight(x: np.ndarray) -> np.ndarray:
		return x

	@staticmethod
	def derivative(x: np.ndarray) -> np.ndarray:
		return np.ones_like(x)
