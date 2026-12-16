import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.decomposition import PCA
from functions import (
    BunDLeNet,
    build_training_batch,
    build_window_features,
    list_all_window_pairs
)
from bundle_trainer import BunDLeTrainer
from plot import (
    plot_loss,
    plot_latent_timeseries,
    plot_phase_space,
    plot_mean_trajectories,
    plot_recurrence,
    plotting_neuronal_behavioural,
)
from processed_data_storage import ProcessedDataStorage
from preprocess import Preprocessor
from hyperparams import Hyperparameters

state_names = [
    "keine Kategorie",
    "Gesicht",
    "Tier",
    "Ort",
    "Objekt",
    "Catch",
]

N_EPOCHS = Hyperparameters.N_EPOCHS.value
SUBJECTS_RANGE = Hyperparameters.SUBJECTS_RANGE.value
BATCH_SIZE = Hyperparameters.BATCH_SIZE.value
WINDOW_LENGTH = Hyperparameters.WINDOW_LENGTH.value
GAMMA = Hyperparameters.GAMMA.value
LEARNING_RATE = Hyperparameters.LEARNING_RATE.value
preprocessor = Preprocessor()
processed_data_storage = ProcessedDataStorage(preprocessor)


#processed_data_storage.preprocess_and_save_subjects_from_range(SUBJECTS_RANGE)
X_train, X_test, labels_train, labels_test, category_per_epoch_all_subs_train, category_per_epoch_all_subs_test = processed_data_storage.read_subjects_from_range(SUBJECTS_RANGE)

# Zufallswert (reines Raten) als Vergleichslinie.
# Das Ziel eines Fensterpaares ist das Label am Index start + WINDOW_LENGTH,
# also frühestens am Index WINDOW_LENGTH. Davor liegende Labels kommen als Ziel nie vor.
target_categories = np.unique(labels_train[:, WINDOW_LENGTH:])
number_of_target_categories = len(target_categories)

start_time_in_seconds = -0.2                      
sampling_rate_in_hertz = 100                
times = start_time_in_seconds + np.arange(X_train.shape[2]) / sampling_rate_in_hertz

plotting_neuronal_behavioural(
    X_train, labels_train, state_names=state_names, max_epochs=20
)
plt.close("all")

total_counts = 0
chance_loss = 0
chance_accuracy = 0

fold_scores = []
history_per_fold = []
all_losses = []

for fold in range(4):
    print(f"\n=== Fold {fold + 1}/4 ===")
    X_train, X_test, labels_train, labels_test, category_per_epoch_all_subs_train, category_per_epoch_all_subs_test = (
        processed_data_storage.read_subjects_from_range(SUBJECTS_RANGE, fold=fold)
    )

    # Uncomment to exclude label 0
    """
    post_onset = labels_train[0] != 0
    X_train = X_train[:, :, post_onset]
    X_test = X_test[:, :, post_onset]
    labels_train = labels_train[:, post_onset]
    labels_test = labels_test[:, post_onset]
    """

    targets = labels_test[:, WINDOW_LENGTH:]
    _, counts = np.unique(targets, return_counts=True)
    total_counts += counts

    epoch_numbers, start_time_points = list_all_window_pairs(
        X_train.shape[0], X_train.shape[2], WINDOW_LENGTH
    )

    model = BunDLeNet(3)
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
    random = np.random.default_rng(11 + fold)

    bundle_trainer = BunDLeTrainer(model, optimizer, preprocessor)
    history_per_epoch_per_fold, all_losses_per_fold = bundle_trainer.train_model(
        X_train,
        labels_train,
        X_test,
        labels_test,
        epoch_numbers,
        start_time_points,
        random,
        N_EPOCHS
    )
    history_per_fold.append(history_per_epoch_per_fold)
    all_losses.append(all_losses_per_fold)

min_epochs = min(len(h) for h in history_per_fold)    
probs = total_counts / total_counts.sum()
chance_loss = -np.sum(probs * np.log(probs))
chance_accuracy = np.max(probs)

mean_history = np.mean([h[:min_epochs] for h in history_per_fold], axis=0)
min_len = min(len(fold_losses) for fold_losses in all_losses)
mean_all_losses = np.mean([fold_losses[:min_len] for fold_losses in all_losses], axis=0)
plot_loss(mean_history, mean_all_losses, chance_loss, number_of_target_categories, chance_accuracy, GAMMA)

### Projecting into latent space
# tau wurde auf Fenstern der Form (WINDOW_LENGTH, Kanäle) trainiert, die innerhalb
# einer Epoche entlang der Zeitachse liegen (siehe Preprocessor.build_training_batch).
# Genauso projizieren wir hier: für jede Epoche jedes Fenster, das bei s beginnt.
# Ergebnis pro Epoche: (Anzahl Fenster, latent_dim), Label = Label am letzten Zeitpunkt des Fensters.
def project_epochs(model, eeg_data, window_length, epochs_per_batch=64):
    number_of_epochs, number_of_channels, number_of_time_points = eeg_data.shape
    number_of_windows = number_of_time_points - window_length + 1
    Y = np.empty((number_of_epochs, number_of_windows, model.latent_dim), dtype=np.float32)

    for start in range(0, number_of_epochs, epochs_per_batch):
        stop = min(start + epochs_per_batch, number_of_epochs)
        # (E, Kanäle, Zeit) -> (E, Kanäle, Fenster, Fensterlänge)
        windows = sliding_window_view(eeg_data[start:stop], window_length, axis=2)
        # -> (E, Fenster, Fensterlänge, Kanäle) -> (E*Fenster, Fensterlänge, Kanäle)
        windows = windows.transpose(0, 2, 3, 1).reshape(-1, window_length, number_of_channels)
        latent = model.tau(tf.convert_to_tensor(windows, dtype=tf.float32), training=False).numpy()
        Y[start:stop] = latent.reshape(stop - start, number_of_windows, model.latent_dim)
    return Y


window_length = WINDOW_LENGTH
Y_train = project_epochs(model, X_train, window_length)
Y_test = project_epochs(model, X_test, window_length)
B_train = labels_train[:, window_length - 1:].astype(int)
B_test = labels_test[:, window_length - 1:].astype(int)
print("Latent shape (Training):", Y_train.shape, "Labels:", B_train.shape)
print("Latent shape (Test):", Y_test.shape, "Labels:", B_test.shape)

algorithm = "BunDLeNet"
# ### Save the weights (Uncomment to save and load for for later use)
# model.save_weights('data/generated/BunDLeNet_model_worm_' + str(worm_num))
# np.savetxt('data/generated/saved_Y/Y0__' + algorithm + '_worm_' + str(worm_num), Y0_)
# np.savetxt('data/generated/saved_Y/B__' + algorithm + '_worm_' + str(worm_num), B_)
# Y0_ = np.loadtxt('data/generated/saved_Y/Y0__' + algorithm + '_worm_' + str(worm_num))
# B_ = np.loadtxt('data/generated/saved_Y/B__' + algorithm + '_worm_' + str(worm_num)).astype(int)

### Plotting latent space dynamics
plot_latent_timeseries(Y_train, B_train, state_names, max_epochs=20, title="Latenter Raum (Training)")
plot_phase_space(Y_train, B_train, state_names=state_names, max_epochs=200, title="Trajektorien (Training)")
plot_phase_space(Y_test, B_test, state_names=state_names, max_epochs=200, title="Trajektorien (Test)")
plot_mean_trajectories(Y_train, category_per_epoch_all_subs_train, state_names, title="Mittlere Trajektorie pro Kategorie (Training)")
plot_mean_trajectories(Y_test, category_per_epoch_all_subs_test, state_names, title="Mittlere Trajektorie pro Kategorie (Test)")
# rotating_plot(Y_train, B_train, filename='figures/rotation_' + algorithm + '.gif', state_names=state_names, legend=False)

### Performing PCA on the latent dimension (to check if there are redundant or correlated components)
pca = PCA()
Y_pca = pca.fit_transform(Y_train.reshape(-1, model.latent_dim)).reshape(Y_train.shape)
print("Erklärte Varianz der PCA-Komponenten:", np.round(pca.explained_variance_ratio_, 3))
plot_latent_timeseries(Y_pca, B_train, state_names, max_epochs=20, title="PCA des latenten Raums (Training)")

### Recurrence plot analysis of embedding
# Nur eine Stichprobe: pro Kategorie 10 Epochen, jeder 4. Zeitpunkt
# -> 4 * 10 * 27 = 1080 Zustände, Distanzmatrix ca. 9 MB statt (Epochen*Zeit)^2.

recurrence_train, category_recurrence_train, epsilon_train = plot_recurrence(
    Y_train, B_train, category_per_epoch_all_subs_train, state_names,
    epochs_per_category=10, time_step=4, recurrence_rate=0.1,
    title="Rekurrenzanalyse des latenten Raums (Training)",
)
recurrence_test, category_recurrence_test, epsilon_test = plot_recurrence(
    Y_test, B_test, category_per_epoch_all_subs_test, state_names,
    epochs_per_category=10, time_step=4, recurrence_rate=0.1,
    title="Rekurrenzanalyse des latenten Raums (Test)",
)

