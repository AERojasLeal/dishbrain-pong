import pygame
import numpy as np
import matplotlib.pyplot as plt

from environment import Pong
from encoding import PopulationEncoder
from neurons import LIFNetwork
from learning import STDPLearning
from inference import PredictiveModel


# =========================================================
# CONFIGURACIÓN
# =========================================================

WIDTH = 1000
HEIGHT = 700

FPS = 60

INPUT_NEURONS = 20
HIDDEN_NEURONS = 120
OUTPUT_NEURONS = 3


# =========================================================
# PYGAME
# =========================================================

pygame.init()

screen = pygame.display.set_mode(
    (WIDTH, HEIGHT)
)

pygame.display.set_caption(
    "DishBrain Simulator"
)

clock = pygame.time.Clock()


# =========================================================
# COMPONENTES
# =========================================================

env = Pong()

encoder = PopulationEncoder(
    INPUT_NEURONS
)

brain = LIFNetwork(
    n_input=INPUT_NEURONS,
    n_hidden=HIDDEN_NEURONS,
    n_output=OUTPUT_NEURONS
)

stdp = STDPLearning(
    learning_rate=0.001
)

predictive_model = PredictiveModel()


# =========================================================
# HISTORIAL
# =========================================================

free_energy_history = []

reward_history = []

spike_history = []

score = 0


# =========================================================
# DECODIFICADOR
# =========================================================

output_activity = np.zeros(
    OUTPUT_NEURONS
)


def decode_action():

    global output_activity

    # Pequeña memoria de actividad
    return int(
        np.argmax(output_activity)
    )


# =========================================================
# GRÁFICOS
# =========================================================

plt.ion()

fig, axes = plt.subplots(
    2,
    1,
    figsize=(7, 5)
)

ax_spikes = axes[0]
ax_energy = axes[1]

ax_spikes.set_title(
    "Actividad neuronal"
)

ax_energy.set_title(
    "Free energy / prediction error"
)

ax_energy.set_xlabel(
    "Tiempo"
)


# =========================================================
# FUNCIÓN DE VISUALIZACIÓN
# =========================================================

def update_plots():

    ax_spikes.clear()
    ax_energy.clear()

    ax_spikes.set_title(
        "Actividad neuronal"
    )

    ax_energy.set_title(
        "Free energy"
    )

    if spike_history:

        recent = spike_history[-100:]

        matrix = np.array(
            recent
        )

        ys, xs = np.where(
            matrix > 0
        )

        ax_spikes.scatter(
            xs,
            ys,
            s=3
        )

    if free_energy_history:

        ax_energy.plot(
            free_energy_history[-300:]
        )

    plt.tight_layout()

    plt.pause(0.001)


# =========================================================
# LOOP PRINCIPAL
# =========================================================

running = True

time_step = 0

while running:

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

    # -----------------------------------------------------
    # 1. OBSERVACIÓN
    # -----------------------------------------------------

    observation = env.ball_y

    # -----------------------------------------------------
    # 2. PREDICCIÓN / FREE ENERGY
    # -----------------------------------------------------

    (
        prediction,
        prediction_error,
        free_energy
    ) = predictive_model.update(
        observation
    )

    free_energy_history.append(
        free_energy
    )

    # -----------------------------------------------------
    # 3. CODIFICACIÓN SENSORIAL
    # -----------------------------------------------------

    input_spikes = encoder.encode(
        observation
    )

    # -----------------------------------------------------
    # 4. CEREBRO
    # -----------------------------------------------------

    hidden_spikes, output_spikes = (
        brain.step(
            input_spikes
        )
    )

    output_activity *= 0.90
    output_activity += output_spikes

    # -----------------------------------------------------
    # 5. DECODIFICACIÓN
    # -----------------------------------------------------

    action = decode_action()

    # -----------------------------------------------------
    # 6. MUNDO
    # -----------------------------------------------------

    reward, done = env.step(
        action
    )

    reward_history.append(
        reward
    )

    # -----------------------------------------------------
    # 7. PLASTICIDAD
    # -----------------------------------------------------

    if reward > 0:

        modulation = 1.0

    elif reward < 0:

        modulation = -1.0

    else:

        # El error predictivo también
        # puede modular el aprendizaje
        modulation = (
            -0.1
            * free_energy
        )

    # STDP recurrente
    brain.W_rec = stdp.update(
        brain.W_rec,
        brain.prev_spikes,
        hidden_spikes,
        modulation
    )

    # -----------------------------------------------------
    # 8. HISTORIAL SPIKES
    # -----------------------------------------------------

    spike_history.append(
        hidden_spikes.copy()
    )

    # -----------------------------------------------------
    # 9. REINICIO
    # -----------------------------------------------------

    if done:

        if reward < 0:
            score = max(
                0,
                score
            )

        env.reset()

    # -----------------------------------------------------
    # 10. DIBUJAR PONG
    # -----------------------------------------------------

    screen.fill(
        (10, 10, 20)
    )

    # Área del juego
    game_rect = pygame.Rect(
        50,
        50,
        600,
        600
    )

    pygame.draw.rect(
        screen,
        (30, 30, 45),
        game_rect
    )

    # Línea central
    pygame.draw.line(
        screen,
        (80, 80, 90),
        (350, 50),
        (350, 650),
        2
    )

    # Paleta
    paddle_x = 70

    paddle_y = int(
        50
        + env.paddle_y * 600
    )

    paddle_height = int(
        env.paddle_height * 600
    )

    pygame.draw.rect(
        screen,
        (50, 220, 120),
        (
            paddle_x,
            paddle_y - paddle_height // 2,
            15,
            paddle_height
        )
    )

    # Pelota
    ball_x = int(
        50
        + env.ball_x * 600
    )

    ball_y = int(
        50
        + env.ball_y * 600
    )

    pygame.draw.circle(
        screen,
        (240, 240, 240),
        (ball_x, ball_y),
        8
    )

    # Texto
    font = pygame.font.SysFont(
        "Arial",
        22
    )

    info = [
        f"Action: {action}",
        f"Prediction: {prediction:.3f}",
        f"Error: {prediction_error:.3f}",
        f"Free energy: {free_energy:.4f}",
        f"Reward: {reward:.1f}",
        f"Neural spikes: {int(hidden_spikes.sum())}"
    ]

    for i, text in enumerate(info):

        surface = font.render(
            text,
            True,
            (220, 220, 220)
        )

        screen.blit(
            surface,
            (700, 100 + i * 40)
        )

    pygame.display.flip()

    # -----------------------------------------------------
    # ACTUALIZAR GRÁFICOS
    # -----------------------------------------------------

    if time_step % 20 == 0:

        update_plots()

    time_step += 1

    clock.tick(FPS)


pygame.quit()

plt.ioff()

plt.show()