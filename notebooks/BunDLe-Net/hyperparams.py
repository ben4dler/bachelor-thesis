from enum import Enum

class Hyperparameters(Enum):
        BATCH_SIZE = 1024
        GAMMA = 0.5
        WINDOW_LENGTH = 15
        N_EPOCHS = 15
        SUBJECTS_RANGE = range(1,6)
        LEARNING_RATE=0.005