import numpy as np


class Pong:

    def __init__(self):

        self.width = 1.0
        self.height = 1.0

        self.paddle_height = 0.20
        self.paddle_speed = 0.035

        self.reset()

    def reset(self):

        self.ball_x = 0.5
        self.ball_y = np.random.uniform(
            0.3,
            0.7
        )

        self.ball_vx = -0.018
        self.ball_vy = np.random.choice(
            [-0.015, 0.015]
        )

        self.paddle_y = 0.5

        self.last_result = 0

    def step(self, action):

        """
        action:
        0 = arriba
        1 = permanecer
        2 = abajo
        """

        old_x = self.ball_x

        # Movimiento paleta
        if action == 0:
            self.paddle_y -= self.paddle_speed

        elif action == 2:
            self.paddle_y += self.paddle_speed

        self.paddle_y = np.clip(
            self.paddle_y,
            self.paddle_height / 2,
            1 - self.paddle_height / 2
        )

        # Movimiento pelota
        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy

        # Pared derecha

        if self.ball_x >= 1:
            self.ball_x = 1
            self.ball_vx *= -1

        # Pared superior/inferior
        if self.ball_y <= 0:
            self.ball_y = 0
            self.ball_vy *= -1

        if self.ball_y >= 1:
            self.ball_y = 1
            self.ball_vy *= -1

        reward = 0.0
        done = False

        # Colisión con paleta
        if (
            old_x > 0.10
            and self.ball_x <= 0.10
        ):

            distance = abs(
                self.ball_y - self.paddle_y
            )

            if distance < self.paddle_height / 2:

                self.ball_x = 0.10
                self.ball_vx *= -1

                reward = 1.0
                self.last_result = 1

            else:

                reward = -1.0
                self.last_result = -1

                done = True

        return reward, done