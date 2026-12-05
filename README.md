# Conducción Autónoma Táctica en Autopista con DQN y Double DQN

Trabajo práctico de la asignatura **Introducción a la Inteligencia Artificial** (3.º curso del Grado en Ciencia de Datos e IA — Universidad Miguel Hernández de Elche).

**Autor:** Iker Erades Pavía

---

## 1. Descripción del problema (MDP)

* **Entorno:** `highway-v0` (`highway-env` sobre `gymnasium`), 3 carriles, 15 vehículos y horizonte de 30 pasos.
* **Espacio de estados (S):** Observación cinemática continua (`Kinematics`) de los 5 vehículos más cercanos con 5 variables normalizadas por vehículo (`presence`, `x`, `y`, `vx`, `vy`), aplanada a un vector de **25 variables reales**.
* **Espacio de acciones (A):** 5 maniobras discretas (`LANE_LEFT`, `IDLE`, `LANE_RIGHT`, `FASTER`, `SLOWER`).
* **Factor de descuento:** $\gamma = 0.99$.
* **Fin de episodio:** Colisión (`terminated=True`, fallo) o alcanzar los 30 pasos sin chocar (`truncated=True`, éxito).

---

## 2. Métodos implementados desde cero en PyTorch

1. **Agente Aleatorio (*Baseline*):** selecciona acciones equiprobables al azar.
2. **DQN clásico (Mnih et al., 2015):** red neuronal MLP (`25 -> 128 -> 128 -> 5` con ReLU y salida lineal), memoria circular de repetición (*Replay Buffer*), red objetivo congelada cada $C$ pasos, política $\varepsilon$-greedy con decaimiento exponencial, pérdida de Huber (`SmoothL1Loss`), optimizador Adam y recorte de gradientes.
3. **Double DQN (van Hasselt, Guez y Silver, 2016):** mantiene intacta la arquitectura y desacopla en el objetivo TD la selección de acción (red principal) de su evaluación (red objetivo) para mitigar el sesgo de sobreestimación.

---

## 3. Demostración visual (mismo escenario de test, semilla 1000)

| Agente Aleatorio (Baseline) | Double DQN entrenado ($\varepsilon = 0$) |
| :---: | :---: |
| ![Agente Aleatorio](media/random_agent.gif) | ![Double DQN](media/ddqn_agent.gif) |

---

## 4. Resultados experimentales

### Tabla resumen final (3 semillas × 50 episodios de test voraz, $\varepsilon = 0$)

| Método | Retorno test (ε=0) | Tasa de éxito (%) | Tasa de colisión (%) | Duración media (pasos) | Eficiencia muestras | Tiempo entrenamiento | Hardware |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Agente Aleatorio (Baseline) | 9.25 ± 0.54 | 8.0 ± 3.3 | 92.0 ± 3.3 | 12.3 ± 0.7 | No alcanzado | 0.0 s (sin entreno) | CPU (x86_64) |
| DQN (Método 1) | 21.20 ± 0.12 | 100.0 ± 0.0 | 0.0 ± 0.0 | 30.0 ± 0.0 | 1500 ± 707 pasos | 227.7 ± 4.9 s | CPU (x86_64) |
| Double DQN (Método 2) | 21.06 ± 0.10 | 99.3 ± 0.9 | 0.7 ± 0.9 | 29.9 ± 0.2 | 1333 ± 624 pasos | 230.6 ± 6.4 s | CPU (x86_64) |

### Curvas de aprendizaje

![Curvas de aprendizaje](figures/fig1_learning_curves.png)

### Barrido de hiperparámetros ($\alpha$ y $C$)

![Barrido de hiperparámetros](figures/fig2_hyperparameter_sweep.png)

---

## 5. Estructura del repositorio y reproducibilidad

```text
├── config.yaml                  # Configuración completa del entorno e hiperparámetros
├── requirements.txt             # Dependencias con versiones fijadas
├── notebook_highway_dqn.ipynb   # Cuaderno completo paso a paso (Google Colab)
├── results/                     # Resultados en crudo (JSON y CSV) y tabla resumen
├── figures/                     # Gráficas generadas a 300 dpi
├── models/                      # Pesos entrenados (.pt) de todas las semillas
└── media/                       # GIFs de demostración de los agentes
```

### Cómo reproducir el proyecto

```bash
pip install -r requirements.txt
```

Abrir el cuaderno `.ipynb` en Google Colab o Jupyter y ejecutar todas las celdas en orden (las semillas de Python, NumPy, PyTorch y Gymnasium están fijadas para garantizar reproducibilidad).

---

## 6. Referencias

* Mnih, V. et al. (2015). *Human-level control through deep reinforcement learning*. Nature, 518, 529–533.
* van Hasselt, H., Guez, A., & Silver, D. (2016). *Deep Reinforcement Learning with Double Q-learning*. AAAI.
* Leurent, E. (2018). *An Environment for Autonomous Driving Decision-Making* (`highway-env`).
