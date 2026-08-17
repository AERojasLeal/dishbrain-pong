import numpy as np


class PredictiveModel:

    def __init__(self):

        self.prediction = 0.5

        self.learning_rate = 0.03

    def update(self, observation):

        error = (
            observation
            - self.prediction
        )

        # Aproximación de free energy
        free_energy = error ** 2

        # Actualización predictiva
        self.prediction += (
            self.learning_rate
            * error
        )

        self.prediction = np.clip(
            self.prediction,
            0,
            1
        )

        return (
            self.prediction,
            error,
            free_energy
        )