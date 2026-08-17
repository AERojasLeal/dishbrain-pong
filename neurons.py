import numpy as np


class LIFNetwork:
    """
    Red de neuronas Leaky Integrate-and-Fire.
    """

    def __init__(
        self,
        n_input,
        n_hidden=120,
        n_output=3,
        seed=42
    ):

        rng = np.random.default_rng(seed)

        self.n_input = n_input
        self.n_hidden = n_hidden
        self.n_output = n_output

        # Potenciales de membrana
        self.v = np.zeros(n_hidden)
        self.v_out = np.zeros(n_output)

        # Pesos entrada -> hidden
        self.W_in = rng.normal(
            0,
            0.18,
            (n_hidden, n_input)
        )

        # Conexiones recurrentes
        self.W_rec = rng.normal(
            0,
            0.08,
            (n_hidden, n_hidden)
        )

        # Eliminar auto-conexiones
        np.fill_diagonal(self.W_rec, 0)

        # Hidden -> output
        self.W_out = rng.normal(
            0,
            0.20,
            (n_output, n_hidden)
        )

        self.spikes = np.zeros(n_hidden)
        self.prev_spikes = np.zeros(n_hidden)

        # Parámetros LIF
        self.tau = 20.0
        self.threshold = 1.0
        self.reset = 0.0

    def step(self, input_spikes):

        # Entrada
        input_current = self.W_in @ input_spikes

        # Recurrencia
        recurrent_current = (
            self.W_rec @ self.spikes
        )

        current = (
            input_current
            + recurrent_current
        )

        # Dinámica LIF
        self.v += (
            -self.v / self.tau
            + current
        )

        # Spikes
        self.spikes = (
            self.v >= self.threshold
        ).astype(float)

        # Reset
        self.v[
            self.spikes > 0
        ] = self.reset

        # Salida
        output_current = (
            self.W_out @ self.spikes
        )

        self.v_out += (
            -self.v_out / self.tau
            + output_current
        )

        output_spikes = (
            self.v_out >= self.threshold
        ).astype(float)

        self.v_out[
            output_spikes > 0
        ] = self.reset

        self.prev_spikes = self.spikes.copy()

        return self.spikes.copy(), output_spikes.copy()