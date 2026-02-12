
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchmetrics.regression import MeanSquaredError
from torchmetrics import MetricCollection, MeanAbsoluteError
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from  pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, RichProgressBar
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os

from sequential_transformer import Sequential_T as SeTr
from Dataset_Ohio import OhioT1DM as Ohio
from Dataset_Diatrend import DiaTrend
from utils import Weighted_mse_loss

import joblib
import numpy as np

from torchinfo import summary

import argparse


class SequentialT_Lightning(pl.LightningModule):

    def __init__(self, data_info, model_info, run_info):
        super().__init__()
        self.save_hyperparameters()

        self.data_info = data_info
        self.model_info = model_info
        self.run_info = run_info
        self.model = SeTr(n_modalities=model_info['n_modalities'],
                          in_len=self.data_info['in_len'],
                          pred_len=self.data_info['pred_len'],
                          TSE_layers=model_info['TSE_layers'],
                          TSF_layers=model_info['TSF_layers'],
                          d_model=model_info['d_model'],
                          n_head=model_info['n_head'],
                          d_hidden=model_info['d_hidden'],
                          reg_hidden=model_info['reg_hidden'],
                          dropout=model_info['dropout'],
                          device=model_info['device'],
                          fusion_mode=model_info['fusion_mode'])
        
        if self.data_info['dataset'].lower() == 'ohio':
            self.dataset = Ohio
        elif self.data_info['dataset'].lower() == 'diatrend':
            self.dataset = DiaTrend
        
        if data_info['scaler'] is not None:
            self.scaler = {}
            for features in data_info['features']:
                if self.data_info['dataset'].lower() == 'ohio':
                    scaler_name = './scalers/ohio_' + str(self.data_info['in_len'] + self.data_info['pred_len']) + '/scaler_' + data_info['scaler'] + '_' + features + '.pkl'
                    if self.data_info['pred_len'] == 6:
                        weights = torch.tensor([0.9668, 0.1125, 0.9207])
                    elif self.data_info['pred_len'] == 12:
                        weights = torch.tensor([0.9673, 0.1093, 0.9234])
                else:
                    scaler_name = './scalers/diatrend_' + str(self.data_info['in_len'] + self.data_info['pred_len']) + '/scaler_' + data_info['scaler'] + '_' + features + '.pkl'
                    if self.data_info['pred_len'] == 6:
                        weights = torch.tensor([0.9874, 0.1234, 0.8892])
                    elif self.data_info['pred_len'] == 12:
                        weights = torch.tensor([0.9877, 0.1219, 0.8904])

                weights = torch.tensor([3, 1, 2]) * weights
                # weights = torch.tensor([4, 1, 2]) * weights

                current_scaler = joblib.load(scaler_name)
                self.scaler[features] = current_scaler
        else:
            self.scaler = None
        
        # self.loss_function = nn.MSELoss()
        if data_info['scaler'] is not None:
            if self.data_info['dataset'].lower() == 'ohio':
                scaler_loss = self.scaler['glucose_level']
            else:
                scaler_loss = self.scaler['cgm']
        self.loss_function = Weighted_mse_loss(weights, model_info['device'], scaler=scaler_loss)

        # Metrics
        metrics = MetricCollection({'rmse': MeanSquaredError(squared=False),
                                    'mae': MeanAbsoluteError()})
        
        self.train_metrics = metrics.clone(prefix='train_metric/')
        self.val_metrics = metrics.clone(prefix='validation_metric/')
        self.test_metrics = metrics.clone(prefix='test_metric/')

        single_metrics = MetricCollection({'single_rmse': MeanSquaredError(squared=False, num_outputs=1)})

        self.test_single_rmse = []
        for i in np.arange(self.data_info['pred_len']):
            self.test_single_rmse.append(single_metrics.clone(prefix='test_metric/rmse_' + str(i) + '_').to(model_info['device']))

        self.test_tg = []
        self.test_hypo = []
        self.test_hyper = []

        self.val_tg = []
        self.val_hypo = []
        self.val_hyper = []

        self.train_tg = []
        self.train_hypo = []
        self.train_hyper = []

        self.cont = 0

        self.pred_numpy = np.zeros((1, self.data_info['pred_len']))
        self.label_numpy = np.zeros((1, self.data_info['pred_len']))

        self.checkpoint_configuration = 'dataset_info: ' + str(self.data_info) + '\n' + 'model_info: ' + str(self.model_info) + '\n' + 'run_info: ' + str(self.run_info) + '\n'

    def forward(self, features, time, label_time):
        return self.model(features, time, label_time)

    def training_step(self, batch, batch_idx):
        features, time, label, label_time = batch

        # time = torch.zeros(time.shape).to(time.device)
        # label_time = torch.zeros(label_time.shape).to(label_time.device)

        pred = self(features, time, label_time) # v2
        loss = self.loss_function(pred, label)

        pred = pred[:,-self.data_info['pred_len']:] # TODO useless

        pred_denorm, label_denorm = self.__denormalization__(pred, label)
        self.train_metrics.update(pred_denorm, label_denorm)

        self.log("train_loss/rmse/", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=self.run_info['batch_size'])

        self.train_tg.append(self.tg_cpu(torch.Tensor.numpy(pred_denorm, force=True),
                                        torch.Tensor.numpy(label_denorm, force=True), self.data_info['pred_len'])) #self.model_info['pred_len']))
        self.train_hyper.append(self.event_hyper(torch.Tensor.numpy(pred_denorm, force=True),
                                                torch.Tensor.numpy(label_denorm, force=True)))
        self.train_hypo.append(self.event_hypo(torch.Tensor.numpy(pred_denorm, force=True),
                                              torch.Tensor.numpy(label_denorm, force=True)))
        
        return loss

    def validation_step(self, batch, batch_idx):
        features, time, label, label_time = batch

        # time = torch.zeros(time.shape).to(time.device)
        # label_time = torch.zeros(label_time.shape).to(label_time.device)

        pred = self(features, time, label_time)
        loss = self.loss_function(pred, label)

        pred = pred[:,-self.data_info['pred_len']:] # useless

        pred_denorm, label_denorm = self.__denormalization__(pred, label)
        self.val_metrics.update(pred_denorm, label_denorm)

        self.log("validation_loss/rmse/", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=self.run_info['batch_size'])

        self.val_tg.append(self.tg_cpu(torch.Tensor.numpy(pred_denorm, force=True),
                                        torch.Tensor.numpy(label_denorm, force=True), self.data_info['pred_len'])) #self.model_info['pred_len']))
        self.val_hyper.append(self.event_hyper(torch.Tensor.numpy(pred_denorm, force=True),
                                                torch.Tensor.numpy(label_denorm, force=True)))
        self.val_hypo.append(self.event_hypo(torch.Tensor.numpy(pred_denorm, force=True),
                                              torch.Tensor.numpy(label_denorm, force=True)))

    def test_step(self, batch, batch_idx):
        features, time, label, label_time = batch

        # time = torch.zeros(time.shape).to(time.device)
        # label_time = torch.zeros(label_time.shape).to(label_time.device)
        
        pred = self(features, time, label_time)
        pred = pred[:,-self.data_info['pred_len']:]
        
        pred_denorm, label_denorm = self.__denormalization__(pred, label)
        self.test_metrics.update(pred_denorm, label_denorm)

        self.test_tg.append(self.tg_cpu(torch.Tensor.numpy(pred_denorm, force=True),
                                        torch.Tensor.numpy(label_denorm, force=True), self.data_info['pred_len'])) #self.model_info['pred_len']))
        self.test_hyper.append(self.event_hyper(torch.Tensor.numpy(pred_denorm, force=True),
                                                torch.Tensor.numpy(label_denorm, force=True)))
        self.test_hypo.append(self.event_hypo(torch.Tensor.numpy(pred_denorm, force=True),
                                              torch.Tensor.numpy(label_denorm, force=True)))

        for i in np.arange(len(self.test_single_rmse)):
            metric = self.test_single_rmse[i]
            metric.update(pred_denorm[:,i], label_denorm[:,i])

    def on_train_epoch_end(self):
        metric_eval = self.train_metrics.compute()
        self.log_dict(metric_eval)
        self.train_metrics.reset()

        tg = np.mean(np.array(self.train_tg))
        sen_h = np.sum(np.concatenate(self.train_hyper)) / len(np.concatenate(self.train_hyper))
        sen_l = np.sum(np.concatenate(self.train_hypo)) / len(np.concatenate(self.train_hypo))

        self.log("train_metric/tg/", tg)
        self.log("train_metric/sen_h/", sen_h)
        self.log("train_metric/sen_l/", sen_l)

        self.train_tg = []
        self.train_hypo = []
        self.train_hyper = []

    def on_validation_epoch_end(self):
        metric_eval = self.val_metrics.compute()
        self.log_dict(metric_eval)
        self.val_metrics.reset()

        tg = np.mean(np.array(self.val_tg))
        sen_h = np.sum(np.concatenate(self.val_hyper)) / len(np.concatenate(self.val_hyper))
        sen_l = np.sum(np.concatenate(self.val_hypo)) / len(np.concatenate(self.val_hypo))

        self.log("val_metric/tg/", tg)
        self.log("val_metric/sen_h/", sen_h)
        self.log("val_metric/sen_l/", sen_l)

        self.val_tg = []
        self.val_hypo = []
        self.val_hyper = []

    def on_test_epoch_end(self):
        metric_eval = self.test_metrics.compute()
        self.log_dict(metric_eval)
        self.test_metrics.reset()

        rmse_mean = metric_eval

        single_rmse_eval = []
        cont = 0
        for metric in self.test_single_rmse:
            metric_eval = metric.compute()
            self.log_dict(metric_eval)
            metric.reset()
            single_rmse_eval.append(metric_eval['test_metric/rmse_' + str(cont) +'_single_rmse'].detach().cpu())
            cont = cont + 1
        rmse_std = np.std(np.array(single_rmse_eval))

        tg = np.mean(np.array(self.test_tg))
        sen_h = np.sum(np.concatenate(self.test_hyper)) / len(np.concatenate(self.test_hyper))
        sen_l = np.sum(np.concatenate(self.test_hypo)) / len(np.concatenate(self.test_hypo))

        self.log("test_metric/tg/", tg)
        self.log("test_metric/sen_h/", sen_h)
        self.log("test_metric/sen_l/", sen_l)

        # save results and configuration
        results_string = self.checkpoint_configuration + '\n'
        results_string = results_string + 'mae: ' + str(rmse_mean['test_metric/mae']) + '\n'
        results_string = results_string + 'rmse: ' + str(rmse_mean['test_metric/rmse']) + '\n'
        results_string = results_string + 'std: ' + str(rmse_std) + '\n'
        results_string = results_string + 'tg: ' + str(tg) + '\n'
        results_string = results_string + 'sen_h: ' + str(sen_h) + '\n'
        results_string = results_string + 'sen_l: ' + str(sen_l) + '\n'

        # save results string
        path2save_results = os.path.join(self.logger.name, 'version_' + str(self.logger.version))
        if not(os.path.isdir(path2save_results)):
            os.makedirs(path2save_results)

        with open(os.path.join(path2save_results, 'results.txt'), "w") as text_file:
            text_file.write(results_string)


    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.run_info['learning_rate'])
        LR_scheduler = {"scheduler": ReduceLROnPlateau(optimizer, patience=15, factor=0.5),
                        "monitor": "validation_loss/rmse/",
                        'name': 'Learning_rate'}

        return ([optimizer], [LR_scheduler])

    def train_dataloader(self):
        train_dataset = self.dataset(self.data_info['dataset_root'] + '/train.npy',
                                     features=self.data_info['features'],
                                     in_len=self.data_info['in_len'],
                                     pred_len=self.data_info['pred_len'],
                                     scaler=self.scaler,
                                     transforms=self.data_info['transforms'],
                                     mode='train')
        
        train_loader = DataLoader(train_dataset, batch_size=self.run_info['batch_size'], shuffle=True, num_workers=6, drop_last=True)

        return train_loader

    def val_dataloader(self):
        val_dataset = self.dataset(self.data_info['dataset_root'] + '/val.npy',
                                   features=self.data_info['features'],
                                   in_len=self.data_info['in_len'],
                                   pred_len=self.data_info['pred_len'],
                                   scaler=self.scaler,
                                   transforms=self.data_info['transforms'],
                                   mode='validation')
        
        val_loader = DataLoader(val_dataset, batch_size=self.run_info['batch_size'], shuffle=False, num_workers=6, drop_last=False)

        return val_loader

    def test_dataloader(self):
        test_dataset = self.dataset(self.data_info['dataset_root'] +  '/test.npy',
                                    features=self.data_info['features'],
                                    in_len=self.data_info['in_len'],
                                    pred_len=self.data_info['pred_len'],
                                    scaler=self.scaler,
                                    transforms=self.data_info['transforms'],
                                    mode='test')
        
        test_loader = DataLoader(test_dataset, batch_size=self.run_info['batch_size'], shuffle=False, num_workers=6, drop_last=False)

        return test_loader
    

    def __denormalization__(self, pred, target):
        pred_denorm = pred.clone().detach()
        target_denorm = target.clone().detach()

        batch_sz, _ = pred.shape
        
        gl_scaler = self.scaler[self.data_info['features'][0]]
        pred_denorm = torch.tensor(gl_scaler.inverse_transform(pred.reshape(-1, 1).detach().cpu())).to(self.device).reshape(batch_sz, self.data_info['pred_len'])
        target_denorm = torch.tensor(gl_scaler.inverse_transform(target.reshape(-1,1).detach().cpu())).to(self.device).reshape(batch_sz, self.data_info['pred_len'])

        return pred_denorm, target_denorm
    
    def tg_cpu(self, output, target, horizon):
        tg = []
        for i in range(len(target)):
            min_error = np.inf
            best_k = 0
            for k in range(horizon):
                error = np.sum((output[i, k:] - target[i, :horizon-k])**2) / (horizon - k)
                if error < min_error:
                    min_error = error
                    best_k = k
            tg.append(horizon - best_k)

        return np.mean(np.array(tg)) * 5
    
    def event_hyper(self, output, target):
        # calculate how many hyper events there are
        eventpoints = (target > 250)
        # check whether the prediction results is also hyper
        pred_results = output[eventpoints]
        # if the prediction is also hyper, then set it to 1
        # otherwise, set it to 0
        pred_results = (pred_results > 250).astype(int)

        return pred_results

    def event_hypo(self, output, target):
        # calculate how many hypo events there are
        eventpoints = (target < 70)
        # check whether the prediction results is also hypo
        pred_results = output[eventpoints]
        # if the prediction is also hypo, then set it to 1
        # otherwise, set it to 0
        pred_results = (pred_results < 70).astype(int)

        return pred_results


if __name__ == "__main__":


    #%% Parameters of the data and the model
    # seeds = np.array([0,999,123,25])
    # seeds = np.array([42,0,999,123,25])
    # seeds = np.array([0,123,25])
    seeds = np.array([25])
    for seed in seeds:
        print(seed)
        # seed_everything(42, workers=True)
        seed_everything(seed, workers=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ====================================================================== Arguments Parser ====================================================================== #

        # Instantiate the parser
        parser = argparse.ArgumentParser(description='Optional app description')

        # Data info
        parser.add_argument('--dataset', type=str, help='Name of the dataset - "ohio" or "diatrend"', default='ohio')
        parser.add_argument('--features', nargs='+', help='List of features to use - for OhioT1DM: = ["glucose_level", "dose", "carbs", "gsr", "basal"], for DiaTrend: ["cgm", "bolus iob", "carb absoption curv", "insulin carb ratio", "basal iob"]', default=['glucose_level'])
        parser.add_argument('--dataset_root', type=str, help='Folder containing the dataset',  default='./Dataset/ohio_30/')
        parser.add_argument('--in_len', type=int, help='Lenght of the observed sequence', default=24)
        parser.add_argument('--pred_len', type=int, help='Lenght of the prediction', default=6)
        parser.add_argument('--scaler', type=str, help='Type of scaler - None, "minmax", or "standard"', default='minmax')
        parser.add_argument('--transforms', type=bool, help='Data augmentation', default=False)

        # Model
        parser.add_argument('--d_model', type=int, help='Embedding dimension of the model', default=64)
        parser.add_argument('--TSE_layers', type=int, help='Number of layers for the Sequence Time Encoder', default=1)
        parser.add_argument('--TSF_layers', type=int, help='Number of layers for the Sequence Time Forecaster', default=1)
        parser.add_argument('--n_head', type=int, help='Number of the heads of the transformer', default=2)
        parser.add_argument('--dropout', type=float, help='Dropout', default=0.2)
        parser.add_argument('--reg_hidden', type=list, help='Structure of the Regressor', default=[64, 32])
        parser.add_argument('--fusion_mode', type=str, help='Fusion modality = ["early", "middle"]', default="early")
        
        # Training
        parser.add_argument('--epochs', type=int, help='Number of eochs', default=2000)
        parser.add_argument('--learning_rate', type=float, help='Learning rate', default=0.0001)
        parser.add_argument('--test', type=bool, help='Train or test', default=False)
        parser.add_argument('--checkpoint', type=str, help='Checkpoint to test', default="")
        parser.add_argument('--batch_size', type=int, help='Batch size', default=1)

        # Model and training info

        args = parser.parse_args()

        dataset_info = {'dataset' : args.dataset,
                        'dataset_root' : args.dataset_root,
                        'features' : args.features,
                        'in_len' : args.in_len,
                        'pred_len' : args.pred_len,
                        'scaler' : args.scaler,
                        'transforms': args.transforms}
        
        model_info = {'n_modalities': len(args.features),
                    'TSE_layers': args.TSE_layers,
                    'TSF_layers': args.TSF_layers,
                    'd_model': args.d_model,
                    'n_head': args.n_head,
                    'd_hidden': args.d_model*2,
                    'dropout': args.dropout,
                    'reg_hidden': args.reg_hidden,
                    'device':device,
                    'fusion_mode':args.fusion_mode}
        
        run_info = {'test' : args.test,
                    'learning_rate' : args.learning_rate,
                    'epochs' : args.epochs,
                    'batch_size': args.batch_size,
                    'checkpoint' : args.checkpoint}

        test = run_info['test']
        checkpoint = run_info['checkpoint']

        # ============================================================================================================================================================== #
        
        #%% Training and Test

        plModel = SequentialT_Lightning(data_info = dataset_info,
                                        model_info = model_info,
                                        run_info = run_info)

        callbacks = [
                RichProgressBar(),
                ModelCheckpoint(monitor='validation_metric/rmse',
                                mode='min',
                                save_top_k=1,
                                save_last=True,
                                filename='best_rmse'), # True
                LearningRateMonitor(logging_interval='epoch'),
                EarlyStopping(monitor="validation_loss/rmse/", mode="min", patience=150)
                ]
        
        if not(test):
            plTrainer = pl.Trainer(max_epochs=run_info['epochs'], deterministic=True, num_sanity_val_steps=0, callbacks=callbacks)

            plTrainer.fit(plModel)
            plTrainer.test(plModel, ckpt_path='./lightning_logs/version_' + str(plTrainer.logger.version) + '/checkpoints/best_rmse.ckpt')

        else:
            plTrainer = pl.Trainer(max_epochs=1000, deterministic=True, num_sanity_val_steps=0, callbacks=callbacks)
            plTrainer.test(plModel, ckpt_path=checkpoint)
