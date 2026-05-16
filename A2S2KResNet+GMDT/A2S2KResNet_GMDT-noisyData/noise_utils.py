import numpy as np


def add_gaussian_noise(data, mean=0, std=0.05, preserve_range=True):
    """
    Add Gaussian noise to data
    Args:
        data: input data
        mean: noise mean
        std: noise standard deviation (interpreted as percentage of range if preserve_range)
        preserve_range: whether to scale noise relative to data range
    """
    if preserve_range:
        data_range = np.ptp(data)  # peak-to-peak (max - min)
        if data_range < 1e-10:
            data_range = 1.0
        scaled_std = std * data_range  # std=0.05 表示5%的噪声
        noise = np.random.normal(mean, scaled_std, data.shape)
        noisy_data = data + noise
        noisy_data = np.clip(noisy_data, data.min(), data.max())
    else:
        noise = np.random.normal(mean, std, data.shape)
        noisy_data = data + noise

    return noisy_data