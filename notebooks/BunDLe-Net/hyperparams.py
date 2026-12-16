from enum import Enum

class Hyperparameters(Enum):
        BATCH_SIZE = 1068
        GAMMA = 0.7
        WINDOW_LENGTH = 5
        N_EPOCHS = 25
        SUBJECTS_RANGE = range(1,15)
        LEARNING_RATE=0.001