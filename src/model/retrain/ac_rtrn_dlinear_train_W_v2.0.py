# -*- coding: utf-8 -*-
## 2023.12.05 Version
# 공통 Package
import os
import glob
import pandas as pd
import numpy as np
import dlp
import matplotlib.pyplot as plt
import time
import random
import math
import psutil
import gc
import json

## for time
import time
from tqdm import tqdm
from datetime import datetime as dt
from datetime import timedelta
from dateutil.relativedelta import relativedelta
from pandas.tseries.offsets import BDay 

from pygam import LinearGAM
import pygam
from sklearn.preprocessing import RobustScaler

import pickle
import warnings
warnings.filterwarnings(action='ignore')

import logging
logging.basicConfig(level='INFO')
logging.getLogger('fbprophet').setLevel(logging.WARNING) 
logging.getLogger('matplotlib').setLevel(logging.WARNING)


## Torch pacakge
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import _LRScheduler
from copy import deepcopy

## 환경변수 추가
import sys
sys.path.append('./src/common')

import ac_preprocess_util as prep
import DBHelper_AC as dbh



class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

def get_input_ver(path_prep, pred_target_point, path_fs, pred_date):
    '''
    모델 실행일자(pred_date) 기준으로 input 데이터 버전을 가져온다.

    input  : path_prep          : input 데이터 path
             pred_target_point  : 예측 시점 (ex. M+1, M+4)
             path_fs            : input 변수 선후행 정보 path
             pred_date          : 모델 실행일자 (ex. "2022-12-15")
    return : input_date_list[end_date_limit_index]       : input 데이터 버전 str
    '''
    input_file_list = sorted(glob.glob(path_prep+'DONE*/df_input_{}_v*.csv'.format(pred_target_point))) ## 경로확인
    input_date_list = list(map(lambda x : x.split('/')[5].split('DONE')[1] , input_file_list))
    print('pred_date : ',pred_date)
    if pred_date in input_date_list:
        return pred_date

    end_date_limit_index = -1
    start_date_limit = prep.get_fs_ver(path_fs, pred_date)
    print('start_date_limit :', start_date_limit)
    end_date_limit = prep.get_next_fs_ver(path_fs, pred_date)
    print('end_date_limit', end_date_limit)

    input_date_list = [i for i in input_date_list if i >= start_date_limit]
    
    print('input_date_list : ', input_date_list)
    
    if len(input_date_list) == 0: #에러
        return None
    
    if end_date_limit == None:
        pass
    else:
        if pred_date not in input_date_list:
            ########################################################################
            if len([i for i in input_date_list if i < end_date_limit]) != 0:
                input_date_list = [i for i in input_date_list if i < end_date_limit]
            ########################################################################
            print(input_date_list)
            input_date_list.append(pred_date)
            input_date_list.sort()
            if pred_date < input_date_list[-1]:
                end_date_limit_index = input_date_list.index(pred_date) +1
            else:
                end_date_limit_index = input_date_list.index(pred_date) -1
    return input_date_list[end_date_limit_index]


def variable_shift(path_lst, shift_len, pred_date, version_date, target, train_str_date):
    '''
    변수별 선후행 정보를 반영하여 변수별로 해당하는 일수만큼 shift한다.

    input  : pmo_path          : 일별 전처리 input path
             shift_len         : 예측길이 (ex. M+1: 20, M+4: 80)
             pred_date         : input 변수 선후행 정보 path
             version_date      : 분기별 input 변수 선후행 정보 version
             target            : 실제 환율값(USDKRW)
             train_str_date    : 훈련 데이터 시작일(ex. "2015-01-01")
    return : raw_data         : raw 데이터 df (pd.DataFrame)
             data             : 변수별 선후행 정보를 반영한 결과 df (pd.DataFrame)
             vars_            : 변수명 list
             idx              : input 데이터와 target 데이터의 공통 일자 list
    '''
    shift_idx = 1 if shift_len==20 else 4
    m_what = 'M+1' if shift_len ==20 else 'M+4'

    path_prep = path_lst[0]
    path_FS = path_lst[1]           # 분기별 input 변수 선후행 정보
    input_ver = get_input_ver(path_prep, m_what, path_FS, pred_date)


    print('input_ver:',input_ver)
    path_done = path_prep+'DONE'+input_ver+'/'     # 일별 전처리 완료 개별 파일 경로
    
    ## input load
    path_input = '{}df_input_{}_v{}.csv'.format(path_done, m_what, input_ver)
    raw_data = pd.read_csv(path_input, index_col=0)
    data = raw_data.copy()
    
    if pred_date < input_ver:
        data = data[data.index<=pred_date].copy()
    elif pred_date > input_ver:
        pd_index = pd.DataFrame(index=pd.date_range(start=train_str_date, end=pred_date, freq='b'))
        data = pd.merge(pd_index, data, left_index=True, right_index=True, how='left')
        data = data.interpolate(how = 'cubic')
        data = data.bfill()
        data = data.ffill()
    else:
        pass
    
    data.index = list(map(lambda x: str(x)[:10], pd.date_range(start=train_str_date, periods=len(data), freq='b')))
    vars_ = data.columns
    idx = sorted(set(target.index).intersection(data.index))
    data = data.loc[idx]
    prevars = pd.read_csv(path_FS +'FS{}/'.format(version_date) + '{}_pearson_result_2{}.csv'.format(shift_len, version_date),encoding='cp949', index_col=0).set_index('col')
    prevars = prevars.loc[vars_]
    #prevars = prevars.loc[sorted(x for x in prevars.index if x in vars_)]
    opt1 = prevars.TYPE_p1_강약 == '선행'
    opt2 = prevars.TYPE_p1_강약 == '강선행'
    opt3 = prevars.TYPE_p1_강약 == '약선행'
    opt4 = prevars.TYPE_p1_강약 == '강선행우세'
    opt5 = prevars.TYPE_p1_강약 == '약선행우세'
    opt6 = prevars.TYPE_p1_강약 == '선행우세'
    prevars = prevars[opt1 | opt2 | opt3 | opt4 | opt5 | opt6]
    for e in prevars.index:
        data[e] = data[e].shift(int(prevars.loc[e].fw_lag_p))
    data = data.dropna()
    return raw_data, data, vars_, idx


# # CosineAnnealingWarmUpRestarts

class CosineAnnealingWarmUpRestarts(_LRScheduler):
    def __init__(self, optimizer, T_0, T_mult=1, eta_max=0.1, T_up=0, gamma=1., last_epoch=-1):
        if T_0 <= 0 or not isinstance(T_0, int):
            raise ValueError("Expected positive integer T_0, but got {}".format(T_0))
        if T_mult < 1 or not isinstance(T_mult, int):
            raise ValueError("Expected integer T_mult >= 1, but got {}".format(T_mult))
        if T_up < 0 or not isinstance(T_up, int):
            raise ValueError("Expected positive integer T_up, but got {}".format(T_up))
        self.T_0 = T_0
        self.T_mult = T_mult
        self.base_eta_max = eta_max
        self.eta_max = eta_max
        self.T_up = T_up
        self.T_i = T_0
        self.gamma = gamma
        self.cycle = 0
        self.T_cur = last_epoch
        super(CosineAnnealingWarmUpRestarts, self).__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.T_cur == -1:
            return self.base_lrs
        elif self.T_cur < self.T_up:
            return [(self.eta_max - base_lr)*self.T_cur / self.T_up + base_lr for base_lr in self.base_lrs]
        else:
            return [base_lr + (self.eta_max - base_lr) * (1 + math.cos(math.pi * (self.T_cur-self.T_up) / (self.T_i - self.T_up))) / 2
                    for base_lr in self.base_lrs]

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
            self.T_cur = self.T_cur + 1
            if self.T_cur >= self.T_i:
                self.cycle += 1
                self.T_cur = self.T_cur - self.T_i
                self.T_i = (self.T_i - self.T_up) * self.T_mult + self.T_up
        else:
            if epoch >= self.T_0:
                if self.T_mult == 1:
                    self.T_cur = epoch % self.T_0
                    self.cycle = epoch // self.T_0
                else:
                    n = int(math.log((epoch / self.T_0 * (self.T_mult - 1) + 1), self.T_mult))
                    self.cycle = n
                    self.T_cur = epoch - self.T_0 * (self.T_mult ** n - 1) / (self.T_mult - 1)
                    self.T_i = self.T_0 * self.T_mult ** (n)
            else:
                self.T_i = self.T_0
                self.T_cur = epoch
                
        self.eta_max = self.base_eta_max * (self.gamma**self.cycle)
        self.last_epoch = math.floor(epoch)
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group['lr'] = lr

            

def SMAPE(y_true, y_pred):
    """
    Computes SMAPE (Symmetric Mean Absolute Percentage Error) between y_true and y_pred
    """
    epsilon = 1e-10 # add a small value to avoid division by zero
    return torch.mean(torch.abs(y_pred - y_true) / (torch.abs(y_true) + torch.abs(y_pred) + epsilon)) * 100

def NMAE(y_true, y_pred):
    """
    Computes NMAE (Normalized Mean Absolute Error) between y_true and y_pred
    """
    return torch.mean(torch.abs(y_pred - y_true) / (torch.max(y_true) - torch.min(y_true))) * 100


def QM_serch_BDay(date_point):
    
    Month_gubun = str(pd.to_datetime(date_point).to_period("M"))

    Month_start = (pd.to_datetime(date_point).replace(day=1)+BDay(0)).strftime('%Y-%m-%d')  
    Month_end = ((pd.to_datetime(Month_start) + relativedelta(months = 1)).replace(day=1)-BDay(1)).strftime('%Y-%m-%d')  

    Quater_gubun = str(pd.to_datetime(date_point).to_period("Q"))

    Quater_start = (pd.to_datetime(date_point).to_period("Q").to_timestamp() + BDay(0)).strftime('%Y-%m-%d')  
    Quater_end = ((pd.to_datetime(Quater_start) + relativedelta(months = 1)).replace(day=1)-BDay(1)).strftime('%Y-%m-%d')  

    rslt_df = pd.DataFrame([[Month_gubun,Month_start,Month_end]
                            ,[Quater_gubun,Quater_start,Quater_end]]
                           , index = ['Month', 'Quater']
                           , columns = ['Gubun', 'Start', 'End'])

    return rslt_df





# Set seed
def set_seed(seed: int = 1000) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # When running on the CuDNN backend, two further options must be set
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Set a fixed value for the hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Random seed set as {seed}")



class moving_avg(torch.nn.Module):
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = torch.nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x

class series_decomp(torch.nn.Module):
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        residual = x - moving_mean
        return moving_mean, residual 

def forward(self, x):
    trend_init, seasonal_init = self.decompsition(x)
    trend_init, seasonal_init = trend_init.permute(0,2,1), seasonal_init.permute(0,2,1)
    if self.individual:
        trend_output = torch.zeros([trend_init.size(0), trend_init.size(1), self.forecast_size], dtype=trend_init.dtype).to(trend_init.device)
        seasonal_output = torch.zeros([seasonal_init.size(0), seasonal_init.size(1), self.forecast_size], dtype=seasonal_init.dtype).to(seasonal_init.device)
        for idx in range(self.channels):
            trend_output[:, idx, :] = self.Linear_Trend[idx](trend_init[:, idx, :])
            seasonal_output[:, idx, :] = self.Linear_Seasonal[idx](seasonal_init[:, idx, :])                
    else:
        trend_output = self.Linear_Trend(trend_init)
        seasonal_output = self.Linear_Seasonal(seasonal_init)
    x = seasonal_output + trend_output
    return x.permute(0,2,1)   

class LTSF_DLinear2(torch.nn.Module):
    def __init__(self, window_size, forecast_size, kernel_size, individual, feature_size, dropout_rate):
        super(LTSF_DLinear2, self).__init__()
        self.window_size = window_size
        self.forecast_size = forecast_size
        self.decompsition = series_decomp(kernel_size)
        self.individual = individual
        self.channels = feature_size
        self.dropout_rate = dropout_rate
        
        
        if self.individual:
            self.Linear_Seasonal = torch.nn.ModuleList()
            self.Linear_Trend = torch.nn.ModuleList()
            for i in range(self.channels):
                self.Linear_Trend.append(torch.nn.Linear(self.window_size, self.forecast_size))
                self.Linear_Trend[i].weight = torch.nn.Parameter((1/self.window_size)*torch.ones([self.forecast_size, self.window_size]))
                self.Linear_Seasonal.append(torch.nn.Linear(self.window_size, self.forecast_size))
                self.Linear_Seasonal[i].weight = torch.nn.Parameter((1/self.window_size)*torch.ones([self.forecast_size, self.window_size]))
        else:
            self.Linear_Trend = torch.nn.Linear(self.window_size, self.forecast_size)
            self.Linear_Trend.weight = torch.nn.Parameter((1/self.window_size)*torch.ones([self.forecast_size, self.window_size]))
            
            self.Linear_Seasonal = torch.nn.Linear(self.window_size,  self.forecast_size)
            self.Linear_Seasonal.weight = torch.nn.Parameter((1/self.window_size)*torch.ones([self.forecast_size, self.window_size]))

            
        self.interaction_output = torch.nn.Linear(self.channels, self.channels)
        self.interaction_output.weight = torch.nn.Parameter((1/self.channels)*torch.ones([self.channels, self.channels]))
        self.dropout = torch.nn.Dropout(self.dropout_rate)

    def forward(self, x):
        trend_init, seasonal_init = self.decompsition(x)
        trend_init, seasonal_init = trend_init.permute(0,2,1), seasonal_init.permute(0,2,1)
        if self.individual:
            trend_output = torch.zeros([trend_init.size(0), trend_init.size(1), self.forecast_size], dtype=trend_init.dtype).to(trend_init.device)
            seasonal_output = torch.zeros([seasonal_init.size(0), seasonal_init.size(1), self.forecast_size], dtype=seasonal_init.dtype).to(seasonal_init.device)
            
            for idx in range(self.channels):
                trend_dropout = self.dropout(trend_init[:, idx, :])
                seasonal_dropout = self.dropout(seasonal_init[:, idx, :])
                
                trend_output[:, idx, :] = self.Linear_Trend[idx](trend_dropout)
                seasonal_output[:, idx, :] = self.Linear_Seasonal[idx](seasonal_dropout)               
        else:
            trend_output = self.Linear_Trend(trend_init)
            seasonal_output = self.Linear_Seasonal(seasonal_init)    
            
        trend_output = trend_output.permute(0,2,1)
        seasonal_output = seasonal_output.permute(0,2,1)        
        x = seasonal_output + trend_output
        x = self.interaction_output(x)
    
        return x
    
def correlation_loss(y_true, y_pred):
    true_value = y_true.detach().clone()
    pred_value = y_pred.detach().clone()
    
    vx = true_value - torch.mean(true_value, dim =  1, keepdim = True)
    vy = pred_value - torch.mean(pred_value, dim =  1, keepdim = True)
    
    cov = torch.sum(vx*vy, dim = 1, keepdim = True)
    corr = cov / (torch.sqrt(torch.sum(vx ** 2, dim = 1, keepdim = True)) * torch.sqrt(torch.sum(vy ** 2, dim = 1, keepdim = True)) + 1e-12)
    corr_score = torch.mean(corr) # 범위가  -1 <= Score <= 1

    return corr_score 


def do_normalization(tensor):
    t_value = tensor.clone()    
    t_mean = torch.mean(tensor, dim =1, keepdim = True)
    t_std = torch.std(tensor, dim =1, keepdim = True)
    
    norm_t_value = ((t_value - t_mean)/t_std)
    return norm_t_value
    
    
def model_train(model, train_loader, val_loader, optimizer, lr_scheduler, criterion, max_epochs, early_stop_patience, save_epoch_rate, forced_break = None, validation = True):    
    # initialize variables to keep track of best model and early stopping
    best_model = None
    epochs_since_last_improvement = 0
    best_val_loss = np.inf
    best_train_loss = np.inf
    best_val_corr = -np.inf
    early_stop_indicator = 0
    valid_indicator = 1 if validation else 0 
    train_loss_dict = {}
    val_loss_dict = {}

    ## Start Train
    for epoch in tqdm(range(1, max_epochs+1)):
        train_loss_array = np.array([])
        train_smape_loss_array = np.array([])
        train_nmae_loss_array = np.array([])
        train_corr_array = np.array([])
        val_corr_array = np.array([])
        
        # start_training
        train_loss = 0
        model.train()
        for batch_idx, (train_input_df, train_target) in enumerate(train_dl):
            
            # reset_grad
            optimizer.zero_grad()
            
            ## 예측값 Loss    
            output = model(train_input_df)
            loss = criterion(train_target[:,:,-1].squeeze(), output[:,:,-1].squeeze())     
            train_smape = SMAPE(train_target[:,:,-1].squeeze(), output[:,:,-1].squeeze())
            train_nmae = NMAE(train_target[:,:,-1].squeeze(), output[:,:,-1].squeeze())
            if len(train_target[:,:,-1].shape) == 2:
                train_corr = correlation_loss(train_target[:,:,-1], output[:,:,-1])
            else:
                train_corr = correlation_loss(train_target[:,:,-1].squeeze(), output[:,:,-1].squeeze())              
                
            # do next step
            loss.backward()
            optimizer.step()
            if lr_scheduler != None:
                lr_scheduler.step(epoch)
            train_loss += loss.item()
            
            # For saving loss
            train_loss_array = np.append(train_loss_array, loss.item())
            train_smape_loss_array = np.append(train_smape_loss_array, train_smape.item())
            train_nmae_loss_array = np.append(train_nmae_loss_array, train_nmae.item())
            train_corr_array = np.append(train_corr_array, train_corr.item())
            
        train_loss = train_loss/(batch_idx+1)
        
        # validation        
        if valid_indicator == 1:
            model.eval()
            val_loss = 0
            val_dev_loss = 0
            with torch.no_grad():
                for batch_idx, (val_input_df, val_target) in enumerate(val_loader):

                    ## 예측값 Loss
                    output = model(val_input_df)
                    loss = criterion(val_target[:,:,-1], output[:,:,-1])
                    val_loss += loss.item()
                    val_corr_array = np.append(val_corr_array, correlation_loss(val_target[:,:,-1], output[:,:,-1]))

                val_loss = val_loss/(batch_idx+1)
                val_corr = np.mean(val_corr_array)
        else:
            val_loss = train_loss
            val_corr = np.mean(train_corr_array)

        # check for early stopping
        # deep double descent 방지 및 Train_loss가 충분히 작아지고 난 뒤에 저장하도록
        if epoch > int(max_epochs * save_epoch_rate):
            if val_loss < best_val_loss: 
                best_val_loss = val_loss
                best_val_corr = val_corr
                #best_val_corr_min = np.min(train_corr_array)
                best_train_loss = train_loss
                best_train_smape = np.mean(train_smape_loss_array)
                best_train_nmae = np.mean(train_nmae_loss_array)            
                best_model = deepcopy(model.state_dict())
                epochs_since_last_improvement = 0
                
                ## 과적합 방지를 위한 최소기준, best_val_corr이 0.7보다 크면 종료
                if ((valid_indicator == 0) & (best_val_corr > 0.7)): 
                    print(f"Without_Valid, Stop early because corr is sufficient. corr : {val_corr}")
                    break             
                
            elif val_loss > best_val_loss:
                epochs_since_last_improvement += 1
                if epochs_since_last_improvement >= early_stop_patience:
                    print(f"No improvement in {early_stop_patience} epochs. Stopping early.")
                    early_stop_indicator = 1
                    break

        if forced_break == epoch:
            best_val_loss = val_loss
            best_train_loss = train_loss
            best_val_corr = val_corr
            best_train_smape = np.mean(train_smape_loss_array)
            best_train_nmae = np.mean(train_nmae_loss_array)            
            best_model = deepcopy(model.state_dict())
            print(f"break at {epoch}")
            break
           
            
    # load best model state dict and return
    model.load_state_dict(best_model)
    seleted_model = model
    total_loss_df = pd.DataFrame([best_val_loss, best_train_loss,best_train_smape, best_train_nmae, best_val_corr]).T
    total_loss_df.columns = ['best_val_loss', 'best_train_loss','best_train_smape', 'best_train_nmae', 'best_val_corr']
    
    return seleted_model, total_loss_df, early_stop_indicator

def quantile_replace(df, n_qunatile = 16, valid_period = None):
    
    temp = df.copy()
    
    if valid_period != None:
        temp_train = temp.iloc[:-valid_period]
        temp_valid = temp.iloc[-valid_period:]

        qunatile_lst = np.linspace(0,1,n_qunatile)
        qunatile_values = round(temp_train.quantile(qunatile_lst),5).unique()

        qunatile_values[0] = -np.inf
        qunatile_values[-1] = np.inf

        rslt_train = pd.cut(temp_train, bins = qunatile_values, labels = sorted(range(len(qunatile_values)))[1:]).astype(float)
        rslt_valid = pd.cut(temp_valid, bins = qunatile_values, labels = sorted(range(len(qunatile_values)))[1:]).astype(float)

        scaler = RobustScaler()
        scaler.fit(rslt_train.values.reshape(-1,1)) 
        rslt_train_scaled = scaler.transform(rslt_train.values.reshape(-1,1)) 
        rslt_valid_scaled = scaler.transform(rslt_valid.values.reshape(-1,1)) 
        
        rslt_scaled = np.append(rslt_train_scaled, rslt_valid_scaled)
        
    else:
        qunatile_lst = np.linspace(0,1,n_qunatile)
        qunatile_values = temp.quantile(qunatile_lst).unique()

        qunatile_values[0] = -np.inf
        qunatile_values[-1] = np.inf

        rslt = pd.cut(temp, bins = qunatile_values, labels = sorted(range(len(qunatile_values)))[1:]).astype(float)

        scaler = RobustScaler()
        rslt_scaled = scaler.fit_transform(rslt.values.reshape(-1,1)) 

    return rslt_scaled




def get_train_set(df, forecast_size, window_size, validation_set_size, batch_size, validation = True, do_nrom = False):
    temp = df.copy()
    x_set = temp.iloc[:-forecast_size].copy()
    y_set = temp.iloc[window_size:].copy()

    ################################################################################################
    # 모델 학습을 위한 데이터 셋 생성 
    ################################################################################################        
    if validation:
        # Train set
        ## Target이 항상 가장 마지막 Columns이어야함
        ## 논리 : 20일 전까지 data를 통해 최근 20의 Train을 맞춘다!
        train_x = x_set.iloc[:-(validation_set_size+forecast_size)].copy()
        train_y = y_set.iloc[:-(validation_set_size+forecast_size)].copy()
    else:
        train_x = x_set.copy()
        train_y = y_set.copy()        

    train_x_ten = torch.tensor(np.array(train_x), dtype = torch.float)
    train_y_ten = torch.tensor(np.array(train_y), dtype = torch.float)

    # apply window size
    train_x_fnl = train_x_ten.unfold(0, window_size,1).permute(0,2,1)
    train_y_fnl = train_y_ten.unfold(0, forecast_size,1).permute(0,2,1)
    print(f"train_Y_fnl shape : {train_y_fnl.shape}, train_X_fnl shape : {train_x_fnl.shape}")
    
    train_x_fnl = train_x_fnl[:train_y_fnl.shape[0],:]
    
    if do_nrom:
        train_x_fnl[:,:,-1] = do_normalization(train_x_fnl[:,:,-1])
        train_y_fnl[:,:,-1] = do_normalization(train_y_fnl[:,:,-1])

    # Create a TensorDataset object.
    train_ds = TensorDataset(train_x_fnl, train_y_fnl)

    # Create a DataLoader object.
    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle = False,
        drop_last = False
    ) 
    
    ################################################################################################
    # Validation set --> 직전 20일
    ################################################################################################ 
    valid_x = x_set.iloc[-(window_size + validation_set_size):].copy()
    valid_y = y_set.iloc[-(forecast_size + validation_set_size):].copy()
    
    print(f"Validation len : {valid_y.shape}")

    valid_x_ten = torch.tensor(np.array(valid_x), dtype = torch.float)
    valid_y_ten = torch.tensor(np.array(valid_y), dtype = torch.float)

    valid_x_fnl = valid_x_ten.unfold(0, window_size,1).permute(0,2,1)
    valid_y_fnl = valid_y_ten.unfold(0, forecast_size,1).permute(0,2,1)
    valid_ds = TensorDataset(valid_x_fnl, valid_y_fnl)     
    
    if do_nrom:
        valid_x_fnl[:,:,-1] = do_normalization(valid_x_fnl[:,:,-1])
        valid_y_fnl[:,:,-1] = do_normalization(valid_y_fnl[:,:,-1])    

    valid_dl = DataLoader(
        valid_ds,
        batch_size = 1,
        shuffle = False,
        drop_last = False
    )   
    
    return train_x, train_y, train_dl, valid_x, valid_y, valid_dl


'''
################################################
Path 설정 및 생성
################################################
'''

run_date = dt.today().strftime('%Y-%m-%d')
run_date = sys.argv[1] # 모델 실행일자

shift_len_list = [20, 80] # 예측 길이 List # hardcoded param 
# target_db = 1 # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계) # hardcoded param 
target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)

### Dataset path 설정
if target_db==1:
    pmo_path = dlp.dataset_paths['PREP']+'/data/'               # datasets : 일별 전처리 input / 환율 target / 분기별 input 변수 선후행 정보
    path_fs = pmo_path+'fs/'                                    # datasets : 분기별 input 변수 선후행 정보
    path_prep = pmo_path+'prep/'                                # folder : 일별 전처리 input 상위 폴더
    aml_path = dlp.dataset_paths['AML']
    path_lst = [path_prep, path_fs]
    
else:
    pmo_path = dlp.dataset_paths['PREP_D']+'/data/'               # datasets : 일별 전처리 input / 환율 target / 분기별 input 변수 선후행 정보
    path_fs = pmo_path+'fs/'                                    # datasets : 분기별 input 변수 선후행 정보
    path_prep = pmo_path+'prep/'                                # folder : 일별 전처리 input 상위 폴더
    aml_path = dlp.dataset_paths['AML_D']
    path_lst = [path_prep, path_fs]
        

### 일별 학습결과 저장 path 생성
SAVE_ROOT_MODEL_RTRN = os.path.join(aml_path, '{}'.format('rtrn'))
os.makedirs(SAVE_ROOT_MODEL_RTRN, exist_ok = True)

if not os.path.exists(SAVE_ROOT_MODEL_RTRN+'/status_flag.csv'):
    status_flag = pd.DataFrame([0], columns=['STATUS_FLAG'])
else:
    status_flag = pd.read_csv(SAVE_ROOT_MODEL_RTRN+'/status_flag.csv', index_col=0)
    status_flag.iloc[0] = 0
    
status_flag.to_csv(SAVE_ROOT_MODEL_RTRN+'/status_flag.csv')


'''
################################################
사용자 정의 param
################################################
'''
args = dotdict()
args.train_start_date = '2015-01-01' # hardcoded param 
args.target_name = str('USDKRW') # hardcoded param 

empty_dates_m1 = [run_date]
empty_dates_m4 = [run_date]

print('empty_dates_m1 :', empty_dates_m1)
print('empty_dates_m4 :', empty_dates_m4)


######### 학습관련 pram 지정

# CPU size set
num_logical_cpus = psutil.cpu_count()
os.environ['NUMEXPR_MAX_THREADS'] = str(int(num_logical_cpus * 0.9))
os.environ["LRU_CACHE_CAPACITY"] = "1"

# learning params set
lr_params = {'epochs' : 5000,
             'early_stop_rate' : 0.1, ## 전체 epoch의 10%까지 val loss 가 내려가지 않으면 stop
             'T_0_rate' : 0.05,
             'T_mult' : 2,
             'T_up' : 10,
             'gamma' : 0.5,
             'max_lr_rate' : 100,
             'save_epoch_rate' : 0.1 ## 전체 epoch의 10%가 지난 뒤 부터 모델 저장
            }
# set seed num
seed = 1000

'''
############################
2.1  Dlinear 주별 학습 수행 
############################
'''



for shift_len in shift_len_list:
    ################################################################################################
    # Base Setting for Modeling
    ################################################################################################
    
    ## Model type 및 shift_idx setting 
    if shift_len == 20:
        shift_idx = 1
        Model_type = 'M+1'
    else:
        shift_idx = 4
        Model_type = 'M+4'
    
    print('shift_idx : ', 'M+'+str(shift_idx))
    print('run_date : ', run_date)
   
    ## 학습수행일 기준 모델 학습결과 저장 Path 생성
    SAVE_PATH_MODEL_RTRN_TRAIN = os.path.join(SAVE_ROOT_MODEL_RTRN, 'SEQ_DLN_ENS', run_date) # hardcorded
    os.makedirs(SAVE_PATH_MODEL_RTRN_TRAIN, exist_ok = True)
    
    empty_dates = empty_dates_m1 if shift_len==20 else empty_dates_m4

    for emp_pred_date in empty_dates :

        # 주별 학습 결과 저장을 위한 Path 생성
        ## 결측된 일자 중 매월 첫 영업일 혹은 월요일의 모델 학습결과 저장 Path 생성
        SAVE_PATH_MODEL_RTRN_EMPDAY = os.path.join(SAVE_PATH_MODEL_RTRN_TRAIN, emp_pred_date)
        SAVE_PATH_MODEL_RTRN_BYMODEL = os.path.join(SAVE_PATH_MODEL_RTRN_EMPDAY, 'TRAINED_MODEL',Model_type)
        
        os.makedirs(SAVE_PATH_MODEL_RTRN_EMPDAY, exist_ok = True)
        os.makedirs(SAVE_PATH_MODEL_RTRN_BYMODEL, exist_ok = True)

        print('emp_pred_date : ' , emp_pred_date)
        print('model_nm : M +', shift_idx)
        dlp.logger.info(f'emp_pred_date : {emp_pred_date}')
        dlp.logger.info(f'model_nm : M +{str(shift_idx)}')

        if len(glob.glob(SAVE_PATH_MODEL_RTRN_BYMODEL + '/*.pkl')) != 0:
            print('In "{}", Already have Trained Model'.format(SAVE_PATH_MODEL_RTRN_BYMODEL))
            dlp.logger.info('In "{}", Already have Trained Model'.format(SAVE_PATH_MODEL_RTRN_BYMODEL))
            continue

        version_date = prep.get_fs_ver(path_fs, emp_pred_date) #예측 수행일 기준 가장 가까운 날의 pearson 버전 
        target_end_date = (pd.to_datetime(emp_pred_date) - BDay(1)).strftime('%Y-%m-%d')

        # Set seed values
        set_seed(seed)

        # Target import / 동행성 예측
        db_target = dbh.select_data('TARGET', target_db, 'DATE', DATE_START=args.train_start_date, DATE_END=target_end_date)
        target = db_target.set_index('DATE')[['USDKRW']]        
        
        ## get_time_var
        time_var_lst, time_df_scaled = prep.get_time_vars(target, shift_len)
        time_df_scaled = time_df_scaled[time_var_lst]        

        ################################################################################################
        # Input data import and preprocessing
        ################################################################################################

        ##### 데이터 불러오기
        raw_data, data, vars_, idx = variable_shift(path_lst, shift_len, emp_pred_date, version_date, target, args.train_start_date)
        data = pd.merge(data, time_df_scaled, left_index = True, right_index = True, how = 'left')
        data = pd.merge(data, target.loc[idx], left_index = True, right_index = True, how = 'left')
        

        ################################################################################################
        # Empty date 기준, 해당분기의 Hyper Parameter 호출 
        ################################################################################################
        
        calendar_df = QM_serch_BDay(emp_pred_date)
       
        Hyper_Param_Path = os.path.join(aml_path,'rtrn', 'SEQ_DLN_ENS', 'TUNE_LOG', 'log_best_{}.csv'.format(Model_type)) # hardcorded
        
        param_df = pd.read_csv(Hyper_Param_Path, index_col = 0)
        param_df = param_df.sort_values(['Target_Quater','RANK','Update_time'])
        param_df = param_df.drop_duplicates(['Target_Quater','RANK'], keep = 'last')
        param_df['DAY_DIFF'] = (pd.to_datetime(param_df['Target_Q_START_Date']) - pd.to_datetime(emp_pred_date)).apply(lambda x:abs(x).days)
        param_df = param_df[param_df['Target_Q_START_Date'] <= emp_pred_date]

        param_filter = (param_df['DAY_DIFF'] == param_df['DAY_DIFF'].min())

        if np.any(param_filter) == True: 
            param_bydate = param_df.copy()
            param_bydate = param_df[param_filter]                
            param_bydate = param_bydate.sort_values(['Update_time'], ascending = False)
            
            print(f"Import param version : {param_bydate['Target_Quater'].unique().item()}({param_bydate['Target_Q_START_Date'].unique().item()}) / run_date : {param_bydate['Run_date'].unique().item()}")
            dlp.logger.info(f"Import param version : {param_bydate['Target_Quater'].unique().item()}({param_bydate['Target_Q_START_Date'].unique().item()}) / run_date : {param_bydate['Run_date'].unique().item()}")            

        else: # 해당분기 Hyper param이 없으면 가장 최근 분기로 불러옴

            param_bydate = param_df.copy()

            # 최근분기 계산
            last_Qut = sorted(set(param_bydate['Target_Quater']))[-1]
            last_QDay = sorted(set(param_bydate['Target_Q_START_Date']))[-1]

            # filter reset
            param_filter_last = ((param_df['Target_Q_START_Date'] == last_QDay) & (param_df['Target_Quater'] == last_Qut))

            # get Param
            param_bydate = param_df[param_filter_last]                
            param_bydate = param_bydate.sort_values(['Update_time'], ascending = False)

            print('{} Hyper param is empty!! plz check Hyperparam df'.format(calendar_df.loc['Quater','Gubun']))
            dlp.logger.info('{} Hyper param is empty!! plz check Hyperparam df'.format(calendar_df.loc['Quater','Gubun']))
            
            

        ################################################################################################
        # Dlinear 학습
        ################################################################################################    
    
        loss_by_rank = {}

        for rank in sorted(param_bydate['RANK'].unique()):

            param_detail = param_bydate[param_bydate['RANK'] == rank].copy()
            forecast_size = shift_len
            window_size = param_detail[(x for x in param_detail.columns if 'window_size' in x)].values.item()
            kernel_size = param_detail[(x for x in param_detail.columns if 'kernel_size' in x)].values.item()
            batch_size = param_detail[(x for x in param_detail.columns if 'batch_size' in x)].values.item()
            dropout_rate = param_detail[(x for x in param_detail.columns if 'dropout_rate' in x)].values.item()
            weight_decay = param_detail[(x for x in param_detail.columns if 'weight_decay' in x)].values.item()
            set_lr = param_detail[(x for x in param_detail.columns if 'lr' in x)].values.item()
            n_qunatile = param_detail[(x for x in param_detail.columns if 'n_qunatile' in x)].values.item()
            feature_size = data.shape[1]

            data_set = data.copy()            
            ## 1년짜리 모델이랑
            ## 짧은 모델이랑
            if forecast_size == 20:
                validation_th = (pd.to_datetime(data_set.index[-1]) - relativedelta(months = 3)).strftime('%Y-%m-%d')
                
            else:
                validation_th = (pd.to_datetime(data_set.index[-1]) - relativedelta(years = 1)).strftime('%Y-%m-%d')

            validation_len = data_set[validation_th:].shape[0]
            validation_idx = sorted(data_set.shape[0] - x*validation_len for x in range(2))
            validation_dates = sorted(data_set.index[x-1] for x in validation_idx if x > 0)
            model_gubun_lst = ['Valid_True', 'Valid_False']

            ## CV적용해보자
            rslt_model_dict = {}
            total_loss_dict = {}

            for idx, valid_date in enumerate(validation_dates):

                input_set = data_set.copy()
                model_gubun = model_gubun_lst[idx]
                validation_apply = json.loads(model_gubun.split('_')[-1].lower())
                print(f"{model_gubun}' validation T / F : {validation_apply}")
                
                validation_set_size  = data_set.loc[valid_date:].shape[0]
                
                for col in [e for e in input_set.columns if e not in ['USDKRW'] + time_var_lst]:    
                    input_set[col] = quantile_replace(data_set[col], n_qunatile = n_qunatile, valid_period = (forecast_size + validation_set_size))   
                train_X, train_Y, train_dl, validation_X, validation_Y, validation_dl = get_train_set(input_set, forecast_size, window_size, validation_set_size, batch_size, validation = validation_apply)

                # 모델 정의
                DLinear_model = LTSF_DLinear2(
                                            window_size = window_size,
                                            kernel_size = kernel_size,
                                            feature_size = feature_size,
                                            forecast_size = forecast_size,
                                            individual = True,
                                            dropout_rate = dropout_rate
                                            )

                epochs = lr_params['epochs'] 
                early_stop = int(epochs * lr_params['early_stop_rate'])
                max_lr = set_lr * lr_params['max_lr_rate']
                lr = 0
                early_stop_indicator = 0

                criterion = torch.nn.MSELoss()
                optimizer = torch.optim.AdamW(DLinear_model.parameters(), lr = lr, eps=1e-8, weight_decay = weight_decay)
                scheduler = CosineAnnealingWarmUpRestarts(optimizer, T_0 = int(epochs * lr_params['T_0_rate']), T_mult = lr_params['T_mult'], eta_max = max_lr,  T_up = lr_params['T_up'], gamma = lr_params['gamma'])

                rslt_model, total_loss, early_stop_indicator = model_train(DLinear_model, train_dl, validation_dl, optimizer,scheduler, criterion, epochs, early_stop, save_epoch_rate = lr_params['save_epoch_rate'],validation = validation_apply)
                
                rslt_model_dict[model_gubun] = rslt_model
                total_loss_dict[model_gubun] = total_loss
                print(f"{rank}'s {valid_date} : {total_loss}")
                dlp.logger.info(f"{rank}'s {valid_date} : {total_loss}")
                dlp.logger.info("-------------------------------------------------------------------")

                ## save_rslt_model
            loss_by_rank[rank] = [rslt_model_dict, total_loss_dict]

        ################################################################################################
        # 학습 결과 저장
        ################################################################################################                     
        with open(os.path.join(SAVE_PATH_MODEL_RTRN_BYMODEL+'/total_train_rslt.pkl'.format(emp_pred_date, Model_type)),"wb") as f:
            pickle.dump(loss_by_rank, f)
        
                    
        ################################################################################################
        # 학습에 필요한 Data 저장
        ################################################################################################                     
        raw_data.to_csv(SAVE_PATH_MODEL_RTRN_BYMODEL+'/Train_INPUT_RAW_DLN'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv') # 주별 학습 수행시 사용된 Raw Data 저장
        input_set.to_csv(SAVE_PATH_MODEL_RTRN_BYMODEL+'/Train_INPUT_PRE_DLN'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv') # 주별 학습 수행시 사용된 Input Data 저장
        param_bydate.to_csv(SAVE_PATH_MODEL_RTRN_BYMODEL+'/Train_INPUT_PARAM_TOTSET_DLN'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv') # 주별 학습 수행시 사용된 Input Data 저장

        print('{} : Save data set Complete'.format(emp_pred_date))
        dlp.logger.info('{} : Save data set Complete'.format(emp_pred_date))
        gc.collect()
        
        
    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
    print('{} Complete'.format(Model_type))
    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ \n')          
    
status_flag = pd.read_csv(SAVE_ROOT_MODEL_RTRN+'/status_flag.csv', index_col=0)
status_flag.iloc[0] = 1

status_flag.to_csv(SAVE_ROOT_MODEL_RTRN+'/status_flag.csv')