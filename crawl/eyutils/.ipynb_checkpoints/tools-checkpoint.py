# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd 
import torch
from datetime import datetime as dt

def adjust_learning_rate(optimizer, epoch, args):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj=='type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch-1) // 1))}
    elif args.lradj=='type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6, 
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))

def date_target_slice (df, str_date, end_date, target_var, shift_len, target_raw = 'MOPJ') :
    # date slice
    if 'date' in df.columns :
        df.rename(columns={'date':'Date'}, inplace=True)
    df['Date']= df['Date'].astype('datetime64')
    # date_shift 생성
    df_mopj = df.copy()
    df_mopj[target_var] = df_mopj[target_raw]
    for i in range(0, len(df_mopj)) :
        if (i+shift_len)<len(df_mopj) :
            df_mopj[target_var].iloc[i] = df_mopj[target_raw].iloc[i+shift_len]
    df_mopj = df_mopj[(df_mopj['Date']>=dt.strptime(str_date, '%Y-%m-%d')) & (df_mopj['Date']<=dt.strptime(end_date, '%Y-%m-%d'))]
    df_mopj.drop(target_raw, axis=1, inplace=True)
    df_mopj.reset_index(inplace=True, drop=True)
    df_mopj[target_var] = df_mopj[target_var].apply(pd.to_numeric)
    df = df[(df['Date']>=dt.strptime(str_date, '%Y-%m-%d')) & (df['Date']<=dt.strptime(end_date, '%Y-%m-%d'))]
    df = pd.DataFrame(df.loc[:,'Date'])
    df.reset_index(inplace=True, drop=True)
    
    return df, df_mopj

def chgrat_target (shift_len, df) :
    ts_tmp = pd.DataFrame()
    for j in range(0, len(df.columns)) :
        ts = df.iloc[:,j]
        target_raw = ts.name
        target_var = ts.name+'_chgrat'+str(shift_len)
        if (ts.astype(str).str.contains(',', regex=False).any()) :
            ts = ts.str.replace(',','')
        ts = ts.astype('float')
        ts_tmp[target_var] = ts
        for i in range(0, len(ts_tmp)) :
            if (i+shift_len)<len(ts_tmp) :
                ts_tmp[target_var][i] = float(ts_tmp[target_var][i])
                ts_tmp[target_var][i+shift_len] = float(ts_tmp[target_var][i+shift_len])
                ts_tmp = ts_tmp.astype({target_var:'float'})
                if ts[i] == 0:
                    ts_tmp[target_var][i+shift_len] = np.inf
                else:
                    ts_tmp[target_var][i+shift_len] = float(ts_tmp[target_var][i+shift_len]-ts[i]) / float(ts[i])
    return ts_tmp

class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path+'/'+'checkpoint.pth')
#         print(f'saved.. :'+path+'/'+'checkpoint.pth')
        self.val_loss_min = val_loss

class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

class StandardScaler():
    def __init__(self):
        self.mean = 0.
        self.std = 1.
    
    def fit(self, data):
        self.mean = data.mean(0)
        self.std = data.std(0)

    def transform(self, data):
        mean = torch.from_numpy(self.mean).type_as(data).to(data.device) if torch.is_tensor(data) else self.mean
        std = torch.from_numpy(self.std).type_as(data).to(data.device) if torch.is_tensor(data) else self.std
#         np.save("/project/work/Model/Informer2020/results/mean1.npy" ,mean)        
#         np.save("/project/work/Model/Informer2020/results/std1.npy" ,std)        
        return (data - mean) / std

    def inverse_transform(self, data):
#         mean = torch.from_numpy(np.load("/project/work/Model/Informer2020/results/mean1.npy")).type_as(data).to(data.device)
#         std = torch.from_numpy(np.load("/project/work/Model/Informer2020/results/std1.npy")).type_as(data).to(data.device)
        mean = torch.from_numpy(self.mean).type_as(data).to(data.device) if torch.is_tensor(data) else self.mean
        std = torch.from_numpy(self.std).type_as(data).to(data.device) if torch.is_tensor(data) else self.std
        return (data * std) + mean
