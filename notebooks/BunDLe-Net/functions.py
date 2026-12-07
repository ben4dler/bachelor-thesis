import sys
sys.path.append(r"../")
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras import layers
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import KFold
from hyperparams import Hyperparameters


#################################################################
##### BunDLe Net --- Architecture and functions for training ####
#################################################################


class BunDLeNet(Model):
    """Behaviour and Dynamical Learning Network (BunDLeNet) model.

    This model represents the BunDLe Net's architecture for deep learning and is based on the commutativity
    diagrams. The resulting model is dynamically consistent (DC) and behaviourally consistent (BC) as per
    the notion described in the paper.

    Args:
        latent_dim (int): Dimension of the latent space.
    """

    def __init__(self, latent_dim):
        super(BunDLeNet, self).__init__()
        self.latent_dim = latent_dim
        reg = tf.keras.regularizers.l2(1e-2)
        self.tau = tf.keras.Sequential(
            [
                layers.Flatten(),
                layers.Dense(64, activation="linear", kernel_regularizer=reg),
                layers.Dropout(0.3),
                layers.Dense(16, activation="relu"),
                layers.Dropout(0.3),
                #layers.Dense(32, activation="relu", kernel_regularizer=reg),
                layers.Dense(latent_dim, activation="linear", kernel_regularizer=reg),
                layers.GaussianNoise(0.05),
            ]
        )
        self.T_Y = tf.keras.Sequential(
            [
                layers.Dense(latent_dim, activation="linear"),
            ]
        )
        self.predictor = tf.keras.Sequential([layers.Dense(5, activation="linear")])

    def call(self, X, training=False):
        # Upper arm of commutativity diagram
        Yt1_upper = self.tau(X[:, 1], training=training)
        Bt1_upper = self.predictor(Yt1_upper, training=training)

        # Lower arm of commutativity diagram
        Yt_lower = self.tau(X[:, 0], training=training)
        Yt1_lower = Yt_lower + self.T_Y(Yt_lower, training=training)

        return Yt1_upper, Yt1_lower, Bt1_upper


####################################################
#################### Evaluation ####################
####################################################

flat_partial = lambda x: x.reshape(x.shape[0], -1)


def r2_single(y_true, y_pred):
    mse = tf.keras.losses.MeanSquaredError()
    return 1 - mse(y_pred, y_true) / tf.math.reduce_variance(y_true)


def r2(Y_true, Y_pred):
    r2_list = []
    for i in range(Y_true.shape[-1]):
        R2 = r2_single(Y_true[:, i], Y_pred[:, i])
        r2_list.append(R2)
    r2_list = tf.stack(r2_list)
    return tf.math.reduce_mean(r2_list)


def hits_at_rank(rank, Y_test, Y_pred):
    nbrs = NearestNeighbors(n_neighbors=rank, algorithm="ball_tree").fit(Y_test)
    distances, indices = nbrs.kneighbors(Y_test)
    return np.mean(np.linalg.norm(Y_pred - Y_test, axis=1) < distances[:, -1])


def list_all_window_pairs(
    number_of_epochs, number_of_time_points, window_length
):

    number_of_start_points_per_epoch = number_of_time_points - window_length

    epoch_numbers = []
    start_time_points = []
    for epoch_number in range(number_of_epochs):
        for start_time_point in range(number_of_start_points_per_epoch):
            epoch_numbers.append(epoch_number)
            start_time_points.append(start_time_point)

    return np.array(epoch_numbers), np.array(start_time_points)

def build_window_features( eeg_data, window_length):
    """Rohfenster als Features für einen SlidingEstimator.

    Nimmt pro Startpunkt dasselbe Fenster, das tau sieht (das zweite Fenster
    aus build_training_batch: start + 1 ... start + window_length) und legt
    Kanäle und Zeit zu einem Feature-Vektor zusammen.

    Eingabe:  (Epochen, Kanäle, Zeitpunkte)
    Rückgabe: (Epochen, Kanäle * window_length, Zeitpunkte - window_length)
    Die letzte Achse hat damit genau so viele Positionen wie die tau-Werte,
    und Position p gehört zum Zeitpunkt times[window_length + p].
    """
    number_of_epochs, number_of_channels, number_of_time_points = eeg_data.shape
    number_of_start_points = number_of_time_points - window_length

    windows = []
    for start_time_point in range(number_of_start_points):
        second_window = eeg_data[
            :, :, start_time_point + 1 : start_time_point + window_length + 1
        ]
        windows.append(
            second_window.reshape(number_of_epochs, number_of_channels * window_length)
        )

    return np.stack(windows, axis=2)

def build_training_batch(
    eeg_data, labels, epoch_numbers, start_time_points, window_length
):

    window_pairs = []
    target_labels = []

    for epoch_number, start_time_point in zip(epoch_numbers, start_time_points):
        one_epoch = eeg_data[epoch_number].T  # Form (Zeitpunkte, Kanäle)

        first_window = one_epoch[
            start_time_point : start_time_point + window_length
        ]
        second_window = one_epoch[
            start_time_point + 1 : start_time_point + window_length + 1
        ]

        window_pairs.append(np.stack([first_window, second_window]))

        last_time_point_of_second_window = start_time_point + window_length
        target_labels.append(labels[epoch_number, last_time_point_of_second_window])

    return np.array(window_pairs, dtype=np.float32), np.array(target_labels)

def compute_tau_values_per_epoch(model, eeg_data, labels, epoch_numbers, start_time_points):
    """Wendet das fertig trainierte tau auf alle Fenster an.

    Rückgabe hat die Form (Anzahl EEG-Epochen, latente Dimension, Anzahl Fensterpositionen),
    also dieselbe Form, die der SlidingEstimator auch bei den Rohdaten erwartet.
    Das Modell wird dabei nicht verändert (kein Training).
    """
    tau_values = []
    number_of_windows = len(epoch_numbers)

    for batch_start in range(0, number_of_windows, Hyperparameters.BATCH_SIZE.value):
        batch_end = batch_start + Hyperparameters.BATCH_SIZE.value

        window_pairs, _ = build_training_batch(
            eeg_data,
            labels,
            epoch_numbers[batch_start:batch_end],
            start_time_points[batch_start:batch_end],
            Hyperparameters.WINDOW_LENGTH.value,
        )

        second_windows = window_pairs[:, 1]

        tau_of_batch = model.tau(second_windows, training=False)
        tau_values.append(tau_of_batch.numpy())

    tau_values = np.concatenate(tau_values, axis=0)

    number_of_eeg_epochs = len(np.unique(epoch_numbers))
    number_of_window_positions = number_of_windows // number_of_eeg_epochs
    tau_values = tau_values.reshape(number_of_eeg_epochs, number_of_window_positions, model.latent_dim)

    tau_values = tau_values.transpose(0, 2, 1)
    return tau_values


# def exclude_neurons(self, exclude_neurons):
#     """
#     Excludes specified neurons from the database.

#     Args:
#         exclude_neurons (list): List of neuron names to exclude.

#     Returns:
#         None

#     """
#     neuron_names = self.neuron_names
#     mask = np.zeros_like(self.neuron_names, dtype='bool')
#     for exclude_neuron in exclude_neurons:
#         mask = np.logical_or(mask, neuron_names==exclude_neuron)
#     mask = ~mask
#     self.neuron_traces = self.neuron_traces[mask]
#     #self.derivative_traces = self.derivative_traces[mask]
#     self.neuron_names = self.neuron_names[mask]

# def _only_identified_neurons(self):
#     mask = np.logical_not([x.isnumeric() for x in self.neuron_names])
#     self.neuron_traces = self.neuron_traces[mask]
#     #self.derivative_traces = self.derivative_traces[mask]
#     self.neuron_names = self.neuron_names[mask]

# def categorise_neurons(self):
#     self._only_identified_neurons()
#     neuron_list = mat73.loadmat('data/raw/Order279.mat')['Order279']
#     neuron_category = mat73.loadmat('data/raw/ClassIDs_279.mat')['ClassIDs_279']
#     category_dict = {neuron: int(category) for neuron, category in zip(neuron_list, neuron_category)}

#     mask = np.array([category_dict[neuron] for neuron in self.neuron_names])
#     mask_s = mask == 1
#     mask_i = mask == 2
#     mask_m = mask == 3

#     self.neuron_names_s = self.neuron_names[mask_s]
#     self.neuron_names_i = self.neuron_names[mask_i]
#     self.neuron_names_m = self.neuron_names[mask_m]

#     self.neuron_traces_s = self.neuron_traces[mask_s]
#     self.neuron_traces_i = self.neuron_traces[mask_i]
#     self.neuron_traces_m = self.neuron_traces[mask_m]

#     return mask

# flat_partial = lambda x: x.reshape(x.shape[0],-1)

############################################
####### Data preprocessing functions #######
############################################

# def bandpass(traces, f_l, f_h, sampling_freq):
#     """
#     Apply a bandpass filter to the input traces.

#     Parameters:
#         traces (np.ndarray): Input traces to be filtered.
#         f_l (float): Lower cutoff frequency in Hz.
#         f_h (float): Upper cutoff frequency in Hz.
#         sampling_freq (float): Sampling frequency in Hz.

#     Returns:
#         filtered (np.ndarray): Filtered traces.

#     """
#     cut_off_h = f_h*sampling_freq/2 ## in units of sampling_freq/2
#     cut_off_l= f_l*sampling_freq/2 ## in units of sampling_freq/2
#     #### Note: the input f_l and f_h are angular frequencies. Hence the argument sampling_freq in the function is redundant: since the signal.butter function takes angular frequencies if fs is None.

#     sos = signal.butter(4, [cut_off_l, cut_off_h], 'bandpass', fs=sampling_freq, output='sos')
#     ### filtering the traces forward and backwards
#     filtered = signal.sosfilt(sos, traces)
#     filtered = np.flip(filtered, axis=1)
#     filtered = signal.sosfilt(sos, filtered)
#     filtered = np.flip(filtered, axis=1)
#     return filtered

# def preprocess_data(X, fps):
#     """Preprocess the input data by applying bandpass filtering.

#     Args:
#         X: Input data.
#         fps (float): Frames per second.

#     Returns:
#         numpy.ndarray: Preprocessed data after bandpass filtering.
#     """
#     time = 1 / fps * np.arange(0, X.shape[0])
#     filtered = (X.T, f_l=1e-10, f_h=0.05, sampling_freq=fps).T

#     return time, filtered
