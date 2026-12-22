import numpy as np
import os
from pathlib import Path
from data_reader import DataReader


class ProcessedDataStorage:
    def __init__(self, preprocessor):
        self.PROJECT_ROOT = Path.cwd().resolve()
        while not (self.PROJECT_ROOT / "data" / "raw" / "ds005363-download").is_dir():
            if self.PROJECT_ROOT == self.PROJECT_ROOT.parent:
                raise FileNotFoundError("Projektverzeichnis nicht gefunden.")

            self.PROJECT_ROOT = self.PROJECT_ROOT.parent

        self.DATA_ROOT = self.PROJECT_ROOT / "data" / "raw" / "ds005363-download"
        self.DATA = self.PROJECT_ROOT / "data"
        self.DIRECTORY = self.DATA/"processed"
        os.makedirs(self.DIRECTORY, exist_ok=True)
        self.data_reader = DataReader()
        self.preprocessor = preprocessor
        
    def preprocess_and_save_young_subjects_from_range(self, subjects_range, use_filter=True, use_ica=False, use_autoreject=False):
        for sub in subjects_range:
            if sub > 21:
                break
            subject = sub + 100
            #if subject == 106:
            #    continue
            subject = str(subject)
            raw, _, _ = self.data_reader.read_data(
                subject=str(subject),
            )
        
            self.preprocessor.run_pipeline(raw, use_filter=use_filter,use_ica=use_ica, use_autoreject=use_autoreject)
            del raw            

            epochs = self.preprocessor.epochs
            X = epochs.get_data()
            labels, category_per_epoch = self.preprocessor.create_labels_for_epochs(epochs)
            image_numbers = self.preprocessor.image_numbers
            fold_ids = self.preprocessor.split_train_test(epochs, category_per_epoch, image_numbers)

            self.save_subject(subject, X.astype(np.float32), labels=labels, category_per_epoch=category_per_epoch, image_numbers=image_numbers, fold_ids = fold_ids)

    def preprocess_and_save_old_subjects_from_range(self, subjects_range, use_filter=True, use_ica=False, use_autoreject=False):
        for sub in subjects_range:
            subject = sub + 200
            if subject > 222:
                break
            subject = str(subject)
            raw, _, _ = self.data_reader.read_data(
                subject=str(subject),
            )
        
            self.preprocessor.run_pipeline(raw, use_filter=use_filter,use_ica=use_ica, use_autoreject=use_autoreject)
            del raw            

            epochs = self.preprocessor.epochs
            X = epochs.get_data()
            labels, category_per_epoch = self.preprocessor.create_labels_for_epochs(epochs)
            image_numbers = self.preprocessor.image_numbers
            fold_ids = self.preprocessor.split_train_test(epochs, category_per_epoch, image_numbers)

            self.save_subject(subject, X.astype(np.float32), labels=labels, category_per_epoch=category_per_epoch, image_numbers=image_numbers, fold_ids = fold_ids)


    def read_subjects_from_range(self, subjects_range, fold=0):
        X_train = []
        X_test = []
        labels_train = []
        labels_test = []
        category_per_epoch_all_subs_train = []
        category_per_epoch_all_subs_test = []

        for sub in subjects_range:
            subject = sub + 100
            if subject == 106: #Subject 106 doesnt work right now
                continue
            values = self.load_subject(subject)
            X = values[0]
            labels = values[1]
            categories = values[2]
            fold_ids = values[3]
            test_mask = fold_ids == fold
            train_mask = ~test_mask

            X_sub_train, X_sub_test = self.preprocessor.scale(X[train_mask], X[test_mask])

            X_train.append(X_sub_train)
            X_test.append(X_sub_test)
            labels_train.append(labels[train_mask])
            labels_test.append(labels[test_mask])
            category_per_epoch_all_subs_train.append(categories[train_mask])
            category_per_epoch_all_subs_test.append(categories[test_mask])

        X_train = np.concatenate(X_train, axis=0)
        X_test = np.concatenate(X_test, axis=0)
        labels_train = np.concatenate(labels_train, axis=0)
        labels_test = np.concatenate(labels_test, axis=0)
        category_per_epoch_all_subs_train = np.concatenate(category_per_epoch_all_subs_train, axis=0)
        category_per_epoch_all_subs_test = np.concatenate(category_per_epoch_all_subs_test, axis=0)
        
        return X_train, X_test, labels_train, labels_test, category_per_epoch_all_subs_train, category_per_epoch_all_subs_test

    def read_all_subjects(self, fold=0):
        X_train = []
        X_test = []
        labels_train = []
        labels_test = []
        category_per_epoch_all_subs_train = []
        category_per_epoch_all_subs_test = []

        subjects = [s for s in range(101,122) if s != 106] + list(range(201,223))
        for subject in subjects:
            if subject == 106:
                continue
            
            values = self.load_subject(subject)
            X = values[0]
            labels = values[1]
            categories = values[2]
            fold_ids = values[3]
            test_mask = fold_ids == fold
            train_mask = ~test_mask

            X_sub_train, X_sub_test = self.preprocessor.scale(X[train_mask], X[test_mask])

            X_train.append(X_sub_train)
            X_test.append(X_sub_test)
            labels_train.append(labels[train_mask])
            labels_test.append(labels[test_mask])
            category_per_epoch_all_subs_train.append(categories[train_mask])
            category_per_epoch_all_subs_test.append(categories[test_mask])

        X_train = np.concatenate(X_train, axis=0)
        X_test = np.concatenate(X_test, axis=0)
        labels_train = np.concatenate(labels_train, axis=0)
        labels_test = np.concatenate(labels_test, axis=0)
        category_per_epoch_all_subs_train = np.concatenate(category_per_epoch_all_subs_train, axis=0)
        category_per_epoch_all_subs_test = np.concatenate(category_per_epoch_all_subs_test, axis=0)
        return X_train, X_test, labels_train, labels_test, category_per_epoch_all_subs_train, category_per_epoch_all_subs_test

    def save_subject(self, subject, X, labels, category_per_epoch, image_numbers, fold_ids):
        subject = f"sub-{subject}"
        completeName = os.path.join(self.DIRECTORY, subject+".npz")

        np.savez(
            completeName,
            X=X.astype(np.float32),                 # (n_epochs, 64, t) – unscaled!
            labels=labels,                          # (n_epochs, t)
            category_per_epoch=category_per_epoch,  # (n_epochs,)
            image_numbers=image_numbers,            # (n_epochs,)
            fold_ids=fold_ids,                      # (n_epochs,)
        )

    def load_subject(self, subject): 

        filename = f"sub-{subject}"
        completeName = os.path.join(self.DIRECTORY, filename+".npz")

        data = np.load(completeName)
        X = data["X"]
        labels = data["labels"]
        categories = data["category_per_epoch"]
        fold_ids = data["fold_ids"]
        
        return X, labels, categories, fold_ids