import numpy as np


class PopulationEncoder:

    def __init__(self, n_neurons):

        self.n_neurons = n_neurons

        self.centers = np.linspace(
            0,
            1,
            n_neurons
        )

    def encode(self, value):

        sigma = 0.13

        rates = np.exp(
            -(
                (value - self.centers) ** 2
            )
            / (2 * sigma ** 2)
        )

        # Probabilidad de spike
        spikes = (
            np.random.random(
                self.n_neurons
            )
            < rates * 0.45
        )

        return spikes.astype(float)