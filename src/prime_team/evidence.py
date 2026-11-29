"""Gaussian predictive evidence in the latent information coordinates."""

import numpy as np


def predictive_log_density(
    precision: np.ndarray, information: np.ndarray, posterior_precision: np.ndarray,
    whitened_features: np.ndarray, whitened_reading: np.ndarray, scales: np.ndarray,
) -> float:
    """Score y with covariance R + H P⁻¹ Hᵀ using only latent-sized factorizations."""
    center = np.linalg.solve(precision, information)
    residual = whitened_reading - whitened_features @ center
    adjustment = np.linalg.solve(posterior_precision, whitened_features.T @ residual)
    unexplained = residual - whitened_features @ adjustment
    quadratic = unexplained @ unexplained + adjustment @ precision @ adjustment
    logdet = (
        2 * np.log(scales).sum()
        + np.linalg.slogdet(posterior_precision)[1]
        - np.linalg.slogdet(precision)[1]
    )
    return float(-0.5 * (len(scales) * np.log(2 * np.pi) + logdet + quadratic))
