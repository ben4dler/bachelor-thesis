from enum import Enum

class Hyperparameters(Enum):
        BATCH_SIZE = 1068
        GAMMA = 0.9
        WINDOW_LENGTH = 5
        N_EPOCHS = 25
        SUBJECTS_RANGE = range(1,22)
        LEARNING_RATE=0.001