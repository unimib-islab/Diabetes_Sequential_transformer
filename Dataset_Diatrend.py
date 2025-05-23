
import torch
from torch.utils.data import Dataset
import numpy as np

from imblearn.over_sampling import SMOTE
from collections import Counter
from imblearn.pipeline import Pipeline


class DiaTrend(Dataset):

    def __init__(self, path, features='cgm', in_len=24, pred_len=6, scaler=None, transforms=None, mode='train'):

        self.transforms = transforms
        self.in_len = in_len
        self.pred_len = pred_len

        print('--------------------------------------- Start ' + mode + ' loading ---------------------------------------')
        
        # load dataset
        all_data = np.load(path)

        # collect the features we want
        feat_idx = []        
        list_of_all_features = ['cgm', 'bolus iob', 'carb absoption curv', 'insulin carb ratio', 'basal iob', 'daytime']
        for i in np.arange(len(list_of_all_features)):
            if list_of_all_features[i] in features:
                feat_idx.append(i)

        if transforms and mode=='train':
            all_data = self.data_augmentation(all_data)

        self.data = all_data[:, :, feat_idx]
        self.time = all_data[:, :, -1] / 1440 # 1440 are the minutes in a day, 288 are the 5 minutes in a day

        # Normalization
        if scaler is not None:
            data_idx = 0
            for i in feat_idx:
                current_feature = features[i]
                current_scaler = scaler[current_feature]
                current_data = self.data[:,:,data_idx]
                current_data = np.expand_dims(current_data.reshape(-1), axis=1)

                self.data[:,:,data_idx] = current_scaler.transform(current_data).reshape(-1, in_len+pred_len)
                data_idx = data_idx + 1

        self.data = torch.tensor(self.data, dtype=torch.float)
        self.time = torch.unsqueeze(torch.tensor(self.time, dtype=torch.float), dim=-1)

        print('---------------------------------------- End ' + mode + ' loading ----------------------------------------')

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, index):
        
        features = self.data[index, :self.in_len]
        times = self.time[index, :self.in_len]
        targets = self.data[index, self.in_len:, 0] # only the glucose in position 0
        targets_time = self.time[index, self.in_len:]

        return features, times, targets, targets_time
    
    def compute_labels(self, dataset):
        """
        Three levels:
            hypo: 0, (glucose level < 70)
            normal: 1, (70 <= glucose level <= 250)
            hyper: 2 (glucose level > 250)
        """
        print("dataset shape is", dataset.shape)
        labels = np.zeros((len(dataset)))
        # compute the labels
        for i in range(len(dataset)):
            if np.sum(dataset[i, :, 0] < 70):
                labels[i] = 0
            elif np.sum(dataset[i, :, 0] > 250):
                labels[i] = 2
            else:
                labels[i] = 1

        return labels

    def data_augmentation(self, data):
        """
        Augment training data via SMOTE
        """
        labels = self.compute_labels(data)
        counter = Counter(labels)
        print("before augmentation, labels are", counter)

        if self.pred_len == 6:
            over = SMOTE(sampling_strategy={0:50000, 2:90000}) # For Diatrend # 50000, 90000 
        elif self.pred_len == 12:
            over = SMOTE(sampling_strategy={0:40000, 2:80000}) # For Diatrend # 50000, 90000 
        else:
            over = SMOTE(sampling_strategy={0:50000, 2:90000}) # For Diatrend # 50000, 90000 

        steps = [('o', over)]
        pipeline = Pipeline(steps=steps)
        total_num = data.shape[0]
        seq_len = data.shape[1]
        num_feature = data.shape[2]
        data = np.array(data).reshape(total_num, seq_len * num_feature)
        data_aug, labels_aug = pipeline.fit_resample(data, labels)
        counter = Counter(labels_aug)
        print("after augmentation, labels are", counter)
        data_aug = data_aug.reshape(data_aug.shape[0], seq_len, num_feature)

        return data_aug