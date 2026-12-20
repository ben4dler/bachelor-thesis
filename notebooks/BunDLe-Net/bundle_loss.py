import tensorflow as tf

def bccdcc_loss(yt1_upper, yt1_lower, bt1_upper, b_train_1, gamma):
    """Calculate the loss for the BunDLe Net

    Args:
        yt1_upper: Output from the upper arm of the BunDLe Net.
        yt1_lower: Output from the lower arm of the BunDLe Net.
        bt1_upper: Predicted output from the upper arm of the BunDLe Net.
        b_train_1: True output for training.
        gamma (float): Tunable weight for the DCC loss component.

    Returns:
        tuple: A tuple containing the DCC loss, behavior loss, and total loss.
    """
    mse = tf.keras.losses.MeanSquaredError()
    scce = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    DCC_loss = mse(yt1_upper, yt1_lower)
    behaviour_loss = scce(b_train_1, bt1_upper)
    total_loss = gamma * DCC_loss + (1 - gamma) * behaviour_loss
    return gamma * DCC_loss, (1 - gamma) * behaviour_loss, total_loss

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.covariance import LedoitWolf


def compute_crossnobis_over_time(Y, categories, n_splits=20, seed=42, use_shrinkage=False):
    """
    Berechnet die kreuzvalidierte Mahalanobis-Distanz (Crossnobis) pro Zeitpunkt.

    Parameter
    ---------
    Y : np.ndarray, Form (n_epochs, n_features, n_times)
        z. B. tau_test_values (E, 3, T) oder rohes EEG (E, 64, T).
    categories : np.ndarray, Form (n_epochs,)
        Kategorie-Labels pro Epoche (z. B. categories_test mit 4 Klassen).
    n_splits : int
        Anzahl zufälliger Split-Halves zur Varianzreduktion.
    use_shrinkage : bool
        Für 3D-tau reicht False; für 64-Kanal-Rohdaten True setzen (Ledoit-Wolf).

    Rückgabe
    --------
    mean_dist : np.ndarray, Form (n_times,)
        Mittlere paarweise Crossnobis-Distanz über alle Kategoriepaare pro Zeitpunkt.
    rdm : np.ndarray, Form (n_times, K, K)
        Vollständige symmetrische Distanzmatrix (RDM) pro Zeitpunkt.
    """
    classes = np.unique(categories)
    K = len(classes)
    n_epochs, n_features, n_times = Y.shape

    splitter = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.5, random_state=seed)
    splits = list(splitter.split(np.zeros(n_epochs), categories))

    rdm = np.zeros((n_times, K, K), dtype=np.float64)

    for idx_1, idx_2 in splits:
        cat_1 = categories[idx_1]
        cat_2 = categories[idx_2]

        for t in range(n_times):
            Y1 = Y[idx_1, :, t]
            Y2 = Y[idx_2, :, t]

            mu_1 = np.empty((K, n_features))
            mu_2 = np.empty((K, n_features))
            res_1 = np.empty_like(Y1)
            res_2 = np.empty_like(Y2)

            for k, c in enumerate(classes):
                m1 = cat_1 == c
                m2 = cat_2 == c
                mu_1[k] = Y1[m1].mean(axis=0)
                mu_2[k] = Y2[m2].mean(axis=0)
                res_1[m1] = Y1[m1] - mu_1[k]
                res_2[m2] = Y2[m2] - mu_2[k]

            # Gepoolte Within-Class-Kovarianz (zentriert pro Hälfte -> unabhängig von mu_1, mu_2)
            res = np.vstack([res_1, res_2])
            if use_shrinkage:
                Sigma = LedoitWolf(assume_centered=True).fit(res).covariance_
            else:
                Sigma = (res.T @ res) / (len(res) - 2 * K)

            Sigma_inv = np.linalg.pinv(Sigma)

            # Paarweise Crossnobis-Distanzen für alle 6 Kategoriepaare
            for i in range(K):
                for j in range(i + 1, K):
                    d1 = mu_1[i] - mu_1[j]
                    d2 = mu_2[i] - mu_2[j]
                    val = float(d1 @ Sigma_inv @ d2)
                    rdm[t, i, j] += val
                    rdm[t, j, i] += val

    rdm /= n_splits

    # Mittelwert über alle oberen Dreieckseinträge (6 Paare bei 4 Kategorien)
    triu_idx = np.triu_indices(K, k=1)
    mean_dist = np.array([rdm[t][triu_idx].mean() for t in range(n_times)])
    return mean_dist, rdm