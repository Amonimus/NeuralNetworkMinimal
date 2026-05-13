import numpy as np


class Loss:
	@staticmethod
	def mse(y_expect: np.ndarray, y_pred: np.ndarray) -> np.floating:
		"""Mean Squared Error. Large differences are penalized more strongly."""
		return ((y_expect - y_pred) ** 2).mean(axis=0)[0]

	@staticmethod
	def bce(y_expect: np.ndarray, y_pred: np.ndarray) -> np.floating:
		"""Binary cross-entropy loss with numerical stability"""
		eps: float = 1e-8
		y_pred_clipped: np.ndarray = np.clip(y_pred, eps, 1 - eps)
		loss: np.floating = -np.mean(y_expect * np.log(y_pred_clipped) + (1 - y_expect) * np.log(1 - y_pred_clipped))
		return loss
