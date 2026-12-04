import mne
from mne.decoding import UnsupervisedSpatialFilter
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
import autoreject
import numpy as np
from epoch_creator import get_categories, get_events, create_event_ids, create_epochs

# Filter - ICA - Epoch erstellen - Autoreject


class Preprocessor:

    def __init__(self, number_of_categories=None):
        self.NUMBER_OF_IMAGES_PER_CATEGORY = 16
        self.LABEL_BEFORE_IMAGE_ONSET = 0
        self.number_of_categories = number_of_categories

    # TODO: Implement PCA and compare before and after; check creations of epochs with official mne doc. https://mne.tools/stable/auto_examples/decoding/decoding_unsupervised_spatial_filter.html
    # CAR - Spatial filtering 
    # Normalize
    
    def run_pipeline(self, raw, use_filter=True, use_ica=False, use_autoreject=False):
        if use_filter:
            self.filter(raw)
        if use_ica:
            self.ica(raw)
        self.create_epochs(raw)
        if use_autoreject:
           self.autoreject()

    def filter(self, raw):
        raw.load_data()
        raw.notch_filter(freqs=50)
        print(f"Successfully filtered the data.")
        return raw


    def ica(self, raw, eog_channels=("Fp1", "Fp2")):
        raw.load_data()
        fit_raw = (
            raw
            if raw.info["highpass"] >= 1.0
            else raw.copy().filter(l_freq=1.0, h_freq=None)
        )
        ica = mne.preprocessing.ICA(n_components=20, random_state=11)
        ica.fit(fit_raw)
        if len(mne.pick_types(fit_raw.info, eog=True)) > 0:
            eog_indices, _ = ica.find_bads_eog(fit_raw)
        else:
            proxy_channels = [ch for ch in eog_channels if ch in fit_raw.ch_names]
            eog_indices, _ = ica.find_bads_eog(fit_raw, ch_name=proxy_channels)
        ica.exclude = sorted(set(eog_indices))
        ica.apply(raw)
        print(f"Successfully ran ICA on the data.")
        print(f"Successfully ran ICA on the data. Excluded EOG components: {ica.exclude}")
        return raw

    def create_epochs(self, raw):

        self.events_arr, self.event_dict = get_events(raw)

        self.categories = get_categories(self.number_of_categories)

        self.event_ids = create_event_ids(self.event_dict, self.categories)

        self.epochs = create_epochs(raw, self.events_arr, self.event_ids)
        self.epochs.resample(200)

    def autoreject(self):

        """ar = autoreject.AutoReject(n_interpolate=[1, 4], random_state=11,
                                n_jobs=-1, verbose=True)     
        ar.fit(epochs[fit_idx])
        epochs_ar, reject_log = ar.transform(epochs, return_log=True)"""

        reject = autoreject.get_rejection_threshold(self.epochs)

        self.epochs = self.epochs.drop_bad(reject=reject)

        print("Autoreject complete.")

    def split_train_test(self, epochs, labels, image_numbers):
        fold_ids = np.empty(len(epochs), dtype=np.int32)
        cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=11)

        for fold, (_, test_idx) in enumerate(cv.split(epochs, labels, groups=image_numbers)):
            fold_ids[test_idx] = fold
        print("CV done")
        return fold_ids

    def scale(self, X_train, X_test):
        scaler = mne.decoding.Scaler(scalings="mean")
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        print("Scaling successful")
        return X_train.astype(np.float32), X_test.astype(np.float32)

    def create_labels_for_epochs(self, epochs):

        self.image_numbers = epochs.events[:, 2]
        
        category_per_epoch = (
            self.image_numbers - 1
        ) // self.NUMBER_OF_IMAGES_PER_CATEGORY + 1
        
        number_of_epochs = len(epochs)
        number_of_time_points = len(epochs.times)
        labels = np.full(
            (number_of_epochs, number_of_time_points),
            self.LABEL_BEFORE_IMAGE_ONSET,
            dtype=int,
        )

        time_points_after_image_onset = epochs.times >= 0
        for epoch_number in range(number_of_epochs):
            labels[epoch_number, time_points_after_image_onset] = category_per_epoch[
                epoch_number
            ]

        return labels.astype(np.float32), category_per_epoch


