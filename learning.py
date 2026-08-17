import numpy as np


class STDPLearning:

    def __init__(
        self,
        learning_rate=0.002
    ):

        self.lr = learning_rate

        self.pre_trace = None
        self.post_trace = None

    def initialize(self, n):

        self.pre_trace = np.zeros(n)
        self.post_trace = np.zeros(n)

    def update(
        self,
        weights,
        pre_spikes,
        post_spikes,
        modulation=1.0
    ):

        if self.pre_trace is None:
            self.initialize(len(pre_spikes))

        # Trazas temporales
        self.pre_trace *= 0.95
        self.post_trace *= 0.95

        self.pre_trace += pre_spikes
        self.post_trace += post_spikes

        # Potenciación
        potentiation = np.outer(
            post_spikes,
            self.pre_trace
        )

        # Depresión
        depression = np.outer(
            self.post_trace,
            pre_spikes
        )

        delta = (
            potentiation
            - 0.5 * depression
        )

        # Feedback modula aprendizaje
        weights += (
            self.lr
            * modulation
            * delta
        )

        # Evitar explosión de pesos
        np.clip(
            weights,
            -1.0,
            1.0,
            out=weights
        )

        return weights