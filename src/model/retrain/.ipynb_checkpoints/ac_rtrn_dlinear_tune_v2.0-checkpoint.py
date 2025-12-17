# -*- coding: utf-8 -*-


'''
#######################################
0. 필수 라이브러리 및 사용자 함수 설정
#######################################
'''

# 23.12.06 Version - Fixed
# -*- coding: utf-8 -*-
# 공통 Package
import os
import glob
import dlp

## Base
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

## for time
import time
from tqdm import tqdm
from datetime import datetime as dt
from datetime import timedelta
from dateutil.relativedelta import relativedelta
from pandas.tseries.offsets import BDay 

import math
from pygam import LinearGAM
import pygam
from sklearn.preprocessing import RobustScaler

## warnings logging
import warnings
warnings.filterwarnings(action='ignore')

import logging
logging.basicConfig(level='INFO')
logging.getLogger('fbprophet').setLevel(logging.WARNING) 
logging.getLogger('matplotlib').setLevel(logging.WARNING)


## CPU_SIZE
import psutil

## torch
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import _LRScheduler


## Package for Tune
from functools import partial
import ray
from ray import tune
from ray.tune import CLIReporter
from ray.tune.schedulers import ASHAScheduler
from ray.tune.suggest.hyperopt import HyperOptSearch

## self prep import
## 환경변수 추가
import sys
sys.path.append('./src/common')

import ac_preprocess_util as prep
import DBHelper_AC as dbh


'''
####################
0.2 사용자 함수 설정
####################
'''

class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


def get_input_ver(path_prep, pred_target_point, path_fs, pred_date):
    '''
    ##################################################################
    # 모델 실행일자(pred_date) 기준으로 input 데이터 버전을 가져온다.
    ##################################################################

    input  : path_prep          : input 데이터 path
             pred_target_point  : 예측 시점 (ex. M+1, M+4)
             path_fs            : input 변수 선후행 정보 path
             pred_date          : 모델 실행일자 (ex. "2022-12-15")
    return : input_date_list[end_date_limit_index]       : input 데이터 버전 str
    '''
    input_file_list = sorted(glob.glob(path_prep+'DONE*/df_input_{}_v*.csv'.format(pred_target_point)))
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
    ######################################################################
    # 변수별 선후행 정보를 반영하여 변수별로 해당하는 일수만큼 shift한다.
    ######################################################################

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

def correlation_loss(y_true, y_pred):
    
    """
    Computes Correlation between y_true and y_pred
    """
    true_value = y_true.detach().clone()
    pred_value = y_pred.detach().clone()
    
    vx = true_value - torch.mean(true_value, dim =  1, keepdim = True)
    vy = pred_value - torch.mean(pred_value, dim =  1, keepdim = True)
    
    cov = torch.sum(vx*vy, dim = 1, keepdim = True)
    corr = cov / (torch.sqrt(torch.sum(vx ** 2, dim = 1, keepdim = True)) * torch.sqrt(torch.sum(vy ** 2, dim = 1, keepdim = True)) + 1e-12)
    corr_score = torch.mean(corr) # 범위가  -1 <= Score <= 1

    return corr_score 


def get_std(y_true, y_pred):
    """
    Computes Standard deviation between y_true and y_pred
    """
    dim_size = len(y_pred)
    rslt_temp = []
    for i in range(dim_size):
        true_array = y_true[i].detach().numpy()
        pred_array = y_pred[i].detach().numpy()
        std_diff = (np.std(true_array) - np.std(pred_array))**2
        rslt_temp.append(std_diff)
    return(np.mean(rslt_temp))


def QM_serch_BDay(date_point):
                  
    '''
    #########################################
    # Input되는 Date의 월, 분기 정보를 출력함
    #########################################
    
    ㅇinput
     - date_point : 입력일자
     
    ㅇreturn
     - rslt_df : 입력된 일자의 소속 월, 분기 정보 출력
     
     예시) 2023.3.12 입력
            Gubun    Start       End
    Month   2024-03  2024-03-01  2024-03-29
    Quater  2024Q1   2024-01-01  2024-03-29
     
    '''    
    Month_gubun = str(pd.to_datetime(date_point).to_period("M"))

    Month_start = (pd.to_datetime(date_point).replace(day=1)+BDay(0)).strftime('%Y-%m-%d')  
    Month_end = ((pd.to_datetime(Month_start) + relativedelta(months = 1)).replace(day=1)-BDay(1)).strftime('%Y-%m-%d')  

    Quater_gubun = str(pd.to_datetime(date_point).to_period("Q"))

    Quater_start = (pd.to_datetime(date_point).to_period("Q").to_timestamp() + BDay(0)).strftime('%Y-%m-%d')  
    Quater_end = ((pd.to_datetime(Quater_start) + relativedelta(months = 3)).replace(day=1)-BDay(1)).strftime('%Y-%m-%d')  

    rslt_df = pd.DataFrame([[Month_gubun,Month_start,Month_end]
                            ,[Quater_gubun,Quater_start,Quater_end]]
                           , index = ['Month', 'Quater']
                           , columns = ['Gubun', 'Start', 'End'])

    return rslt_df


def set_seed(seed: int = 1000) -> None:
    """ Set Seed """    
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


'''
###############################
# DLinear source code
###############################
'''
###### 이동 평균선 계산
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

###### 시계열 분해
class series_decomp(torch.nn.Module):
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        residual = x - moving_mean
        return moving_mean, residual 


###### Dlinear 예측 메인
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

            
        self.interaction_output = torch.nn.Linear(self.channels, 1)
        self.interaction_output.weight = torch.nn.Parameter((1/self.channels)*torch.ones([1, self.channels]))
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


def quantile_replace(df, n_qunatile = 16, valid_period = None):
    '''
    ##############################
    # Input DF의 컬럼별 범주화 수행
    ##############################
    
    ㅇinput
     - df : 입력 DataFrame
     - n_qunatile : 범주의 개수
     - valid_period : 범주 기준치 산출 제외 구간 설정
     
    ㅇreturn
     - rslt_scaled : 범주화 및 Robust Scaled 된 DF
    '''       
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





# Define the training function
def hyper_train(config, input_df, seed, epochs):
    '''
    ################################
    # Ray_Tune을 위한 모델 학습 코드
    ################################
    
    ㅇinput
     - config : Hyperparam set
     - input_df : Train input data
     - seed : Seed 번호
     - epochs : Train epochs 수
     
    ㅇreturn
     - report : Ray_tune의 Report, Train 및 Validation 구간에서 산출된 Loss를 출력
      * train_loss, valid_loss, valid_corr, valid_std, valid_nmae, valid_smape
     '''      
                  
    ###### Set seed values
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    def_input_df = input_df.copy()   
    if config['forecast_size'] == 20:
        before_3mon = (pd.to_datetime(def_input_df.index[-1]) - relativedelta(months = 3)).strftime('%Y-%m-%d')
        # split Train / Validation
        Validation_lenth = def_input_df[before_3mon:].shape[0]
    else:
        before_1year = (pd.to_datetime(def_input_df.index[-1]) - relativedelta(years = 1)).strftime('%Y-%m-%d')
        # split Train / Validation
        Validation_lenth = def_input_df[before_1year:].shape[0]
    
    for col in [e for e in def_input_df.columns if e not in ['USDKRW'] + time_var_lst]:    
        def_input_df[col] = quantile_replace(def_input_df[col], n_qunatile = config['n_qunatile'], valid_period = Validation_lenth)   
        
    ###### Train set
    train_df = def_input_df.iloc[:-Validation_lenth].copy()
    
    train_X = train_df.copy()
    train_Y = train_df.iloc[config['window_size']:].copy()    
    
    train_X_ten = torch.tensor(np.array(train_X), dtype = torch.float)
    train_Y_ten = torch.tensor(np.array(train_Y), dtype = torch.float)

    train_X_fnl = train_X_ten.unfold(0, config['window_size'], 1).permute(0,2,1)
    train_Y_fnl = train_Y_ten.unfold(0, config['forecast_size'], 1).permute(0,2,1)

    train_X_fnl = train_X_fnl[:train_Y_fnl.shape[0],:]
    
    ###### Create a TensorDataset object.
    train_ds = TensorDataset(train_X_fnl, train_Y_fnl)

    ###### Create a DataLoader object.
    train_dl = DataLoader(
        train_ds,
        batch_size=config['batch_size'],
        shuffle = False,
        drop_last = False
    )       
    
    ###### Validation Set
    validation_X = def_input_df.iloc[-(Validation_lenth + config['window_size']) : - config['forecast_size']].copy()
    validation_Y = def_input_df.iloc[-Validation_lenth:].copy()  

    valid_X_ten = torch.tensor(np.array(validation_X), dtype = torch.float)
    valid_Y_ten = torch.tensor(np.array(validation_Y), dtype = torch.float)
    
    valid_X_fnl = valid_X_ten.unfold(0, config['window_size'], 1).permute(0,2,1)
    valid_Y_fnl = valid_Y_ten.unfold(0, config['forecast_size'], 1).permute(0,2,1)
    
    valid_X_fnl = valid_X_fnl[:valid_Y_fnl.shape[0],:]
 
    validation_ds = TensorDataset(valid_X_fnl, valid_Y_fnl)            
    validation_dl = DataLoader(
        validation_ds,
        batch_size = valid_X_fnl.shape[0],
        shuffle = False,
        drop_last = False
    )   
    
    
    ###### Initialize the model
    Pred_model = LTSF_DLinear2(window_size = config['window_size'],
                               kernel_size = config['kernel_size'],
                               feature_size = validation_X.shape[1],
                               forecast_size = config['forecast_size'],
                               individual = True,
                               dropout_rate = config['dropout_rate']
                              )

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.AdamW(Pred_model.parameters(), lr = config["lr"], weight_decay = config["weight_decay"], eps=1e-8)

    ###### Set up the training loop
    for epoch in tqdm(range(1, epochs+1)):
        epoch_steps = 0
        loss_list = []
        train_corr_list = []

        Pred_model.train()
        for batch_idx, (train_input_df, train_target) in enumerate(train_dl):
            optimizer.zero_grad()

            # forward pass
            output = Pred_model(train_input_df)
            loss = criterion(train_target[:,:,-1].squeeze(), output[:,:,-1].squeeze()) 

            # backward pass
            loss.backward()
            optimizer.step()

            # Record loss 
            loss_list.append(loss.item())
            
            # Cal corr ans record
            if len(train_target[:,:,-1].shape) == 2:
                train_corr = correlation_loss(train_target[:,:,-1], output[:,:,-1])
            else:
                train_corr = correlation_loss(train_target[:,:,-1].squeeze(), output[:,:,-1].squeeze())
            train_corr_list.append(train_corr)
        
        # Validation Loss
        Pred_model.eval()
        with torch.no_grad():
            valid_loss_list = []
            valid_corr_list = []
            valid_std_list = []
            valid_SMAPE_list = []
            valid_NMAE_list = []

            for vaild_input_df, vaild_target in validation_dl:
                output = Pred_model(vaild_input_df)
                
                # valid loss cal
                valid_loss = criterion(vaild_target[:,:,-1], output[:,:,-1])                 
                valid_loss_list.append(valid_loss.item())
                
                # valid loss cal
                valid_smape = SMAPE(vaild_target[:,:,-1].squeeze(), output[:,:,-1].squeeze())
                valid_SMAPE_list.append(valid_smape.item())
                
                # valid loss cal
                valid_nmae = NMAE(vaild_target[:,:,-1].squeeze(), output[:,:,-1].squeeze())
                valid_NMAE_list.append(valid_nmae.item())                

                # valid corr cal_
                valid_corr = correlation_loss(vaild_target[:,:,-1].squeeze(), output[:,:,-1].squeeze())
                valid_corr_list.append(valid_corr)

                # valid corr cal
                valid_std = get_std(vaild_target[:,:,-1].squeeze(), output[:,:,-1].squeeze())
                valid_std_list.append(valid_std) 

        # Report loss to Tune
        train_loss_sum = np.mean(loss_list)
        valid_loss_sum = np.mean(valid_loss_list)
        valid_corr_sum = np.mean(valid_corr_list)
        valid_std_sum = np.mean(valid_std_list)
        valid_nmae_sum = np.mean(valid_NMAE_list)
        valid_smape_sum = np.mean(valid_SMAPE_list)        
        
        tune.report(train_loss = train_loss_sum
                    , valid_loss = valid_loss_sum
                    , valid_corr = valid_corr_sum
                    , valid_std = valid_std_sum
                    , valid_nmae = valid_nmae_sum
                    , valid_smape = valid_smape_sum )


'''
###################################################################################
# Dlinear 분기별 Hyperparam Tune
# 수행일 : 분기별 마지막 월의 금요일 중 뒤에서 3번째
# EX) 2024.3 --> 1,8,15,22,29 중 15일에 수행
# Hyperparam Set
 - window_size : 입력 Seq의 길이
 - kernel_size : 이동평균선의 길이(홀수만 지정 가능)
 - forecast_size : 예측 Seq 길이(20, 80)
 - batch_size : 64로 고정
 - lr : 학습률, 1e-5로 고정
 - n_qunatile : 입력 변수 범주화 level 개수
   (EX : n_qunatile = 10이면, Quantile을 10등분 : [0, 0.1, 0.2, 0.3, 0.4, 0.56, 0.67, 0.78, 0.89, 1.0])
 - weight_decay : L2 정규화 반영 수준(L2 penalty)
 - dropout_rate : Layer Dropout_rate
###################################################################################
'''


'''
###########################
1. 경로 설정 및 실행일 설정
###########################
'''
#####  Setting
shift_len_list = [20,80]

##### Run_date 및 path 설정
run_date = pd.datetime.now().strftime('%Y-%m-%d')
run_date = sys.argv[1]

target_db = 1 # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계) # hardcoded param 
target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)

load_db = 1 # TARGET 값은 항상 운영계에서 가져옴

print(run_date+'_START')

### Dataset path 설정
if target_db==1:
    pmo_path = dlp.dataset_paths['PREP']+'/data/'               # datasets : 일별 전처리 input / 환율 target / 분기별 input 변수 선후행 정보
    aml_path = dlp.dataset_paths['AML']
else:
    pmo_path = dlp.dataset_paths['PREP_D']+'/data/'               # datasets : 일별 전처리 input / 환율 target / 분기별 input 변수 선후행 정보
    aml_path = dlp.dataset_paths['AML_D']


##### Data Import path
path_fs = pmo_path+'fs/'      
path_prep = pmo_path+'prep/'  

##### Result save path
path_lst = [path_prep, path_fs]

##### 일별 Tune 결과 저장 path 생성
SAVE_ROOT_MODEL_RTRN = os.path.join(aml_path, 'rtrn/SEQ_DLN_ENS/{}'.format(run_date))
os.makedirs(SAVE_ROOT_MODEL_RTRN, exist_ok = True)

##### 통합 Tune 결과 저장 path 생성 
SAVE_MODEL_RTRN_TOT = os.path.join(aml_path,'rtrn/SEQ_DLN_ENS/TUNE_LOG')
os.makedirs(SAVE_MODEL_RTRN_TOT, exist_ok = True)
os.makedirs(SAVE_MODEL_RTRN_TOT + '/BACK_UP', exist_ok = True)

'''
######################
1.1 CPU 및 기타값 설정
######################
'''

args = dotdict()
args.train_start_date = '2015-01-01' # hardcoded param 
args.target_name = str('USDKRW') # hardcoded param 


##### CPU size set
num_logical_cpus = psutil.cpu_count()
os.environ['NUMEXPR_MAX_THREADS'] = str(int(num_logical_cpus * 0.9))
os.environ['RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE'] = '1'        


'''
#####################
2. Hyper-param Search
#####################
'''
for shift_len in shift_len_list:
    
    if shift_len == 20:
        shift_idx = 1
        Model_type = 'M+1'
    else:
        shift_idx = 4
        Model_type = 'M+4'
                  
    ##############################################
    # 2.0 Parameter pool setting(예측값 마다 다름)
    ##############################################
    # hardcoded
    config = {
        "window_size": tune.grid_search(sorted(int((x+1)*shift_len/2) for x in list(range(1,5)))),
        "kernel_size": tune.grid_search(sorted(math.floor(int((x+1)*shift_len/8))*2+1 for x in list(range(2,6)))),
        "forecast_size": tune.grid_search([shift_len]),
        "batch_size" : tune.grid_search([64]),
        "lr": tune.grid_search([1e-5]),
        "n_qunatile" : tune.grid_search([11, 16]),
        "weight_decay" : tune.grid_search([1e-2]),
        "dropout_rate" : tune.grid_search([0.1, 0.3, 0.5])
    }
    
    print(config)
                  
    # hardcoded
    dlp.logger.info(f"{shift_len} : {config}")
    tune_param = {
            "max_epoch": 2000,
            "min_epoch": 2000
    }
    
    
    ######################################
    # 2.1 Data Vesrion Check and make path
    ######################################
    #####  Version Check
    input_pred_date = run_date
    calendar_df = QM_serch_BDay(input_pred_date)
                  
    version_date = prep.get_fs_ver(path_fs, input_pred_date) #예측 수행일 기준 가장 가까운 날의 pearson 버전 
    target_end_date = (pd.to_datetime(input_pred_date) - BDay(1)).strftime('%Y-%m-%d')                  
    
    ## Model type print
    print("{}'s {} Tune Start".format(Model_type, (calendar_df.loc['Quater', 'Start'])))
    
    ##### 일별 Tune 결과저장 path 생성
    SAVE_MODEL_RTRN_ByQuater = os.path.join(SAVE_ROOT_MODEL_RTRN, (calendar_df.loc['Quater', 'Start']))
    SAVE_MODEL_RTRN_DETAIL = os.path.join(SAVE_MODEL_RTRN_ByQuater, 'TUNE_LOG_DETAIL')
    os.makedirs(SAVE_MODEL_RTRN_ByQuater, exist_ok = True)
    os.makedirs(SAVE_MODEL_RTRN_DETAIL, exist_ok = True)
    
            

    ######################################
    # 2.2 Time 변수 생성 등 기타 사전 처리
    ######################################
    ##### 실제값 shift
    db_target = dbh.select_data('TARGET', load_db, 'DATE', DATE_START=args.train_start_date, DATE_END=target_end_date)
    target = db_target.set_index('DATE')[['USDKRW']]
    target_shift = target.loc[:, args.target_name].shift(-int(shift_len))

    ##### Time 변수 생성(Trend time, time)
    time_var_lst, time_df_scaled = prep.get_time_vars(target, shift_len)
    time_df_scaled = time_df_scaled[time_var_lst]    
    
    ##### 데이터 불러오기
    raw_data, data, vars_, idx = variable_shift(path_lst, shift_len, input_pred_date, version_date, target_shift, args.train_start_date)
    data = pd.merge(data, time_df_scaled, left_index = True, right_index = True, how = 'left')
    data = pd.merge(data, target.loc[idx], left_index = True, right_index = True, how = 'left')
    

                  
    ########################################
    # 2.3 Validation 구간 설정 및 Tune 수행
    #######################################
    input_set = data.copy().dropna()     
                  
    ##### Validation 구간 설정
    validation_len = int(input_set.shape[0] * 0.1) 
    validation_idx = sorted(input_set.shape[0] - x*validation_len -1 for x in range(5))
    validation_dates = sorted(input_set.index[x] for x in validation_idx if x > 0)

    analysis_rslt_df = pd.DataFrame()
                  
    ##### Validation 구간 별 Tune 수행
    for order_num, valid_date in enumerate(validation_dates):
        valid_set = input_set.loc[:valid_date].copy()
        # Setting Global Seed
        seed = 1000
        set_seed(seed)
        num_logical_cpus = psutil.cpu_count()

        ray.shutdown()
        ray.init(ignore_reinit_error=True
                 , object_store_memory=20*1024*1024*1024 # Memory 문제 발생 할 수있음
                 , num_cpus = int(num_logical_cpus * 0.6) # CPU의 60%만 사용
                 , log_to_driver=False
                )

        scheduler = ASHAScheduler(
            metric = "valid_loss",
            mode = "min",
            max_t = tune_param['max_epoch'],
            grace_period = tune_param['min_epoch'],
            reduction_factor = 2
        )              

        # Run the hyperparameter search
        analysis = tune.run(
            partial(hyper_train, input_df = valid_set, seed = seed, epochs = tune_param["max_epoch"]),
            scheduler = scheduler,
            config = config,
            verbose = 0
        )


        ## Best model select
        ## Min epoch만 돈 Case 삭제
        analysis_rslt = analysis.dataframe().copy()
        analysis_rslt = analysis_rslt.fillna(1e+10)
        analysis_rslt = analysis_rslt[[x for x in analysis_rslt.columns if ('config' in x) or ('valid' in x) or ('train' in x)]]
        ## var name change
        change_var_dict = {}
        for var_name in [x for x in analysis_rslt.columns if ('valid' in x) or ('train' in x)]:
            change_var_dict[var_name] = var_name+f'_{order_num}'
            
        analysis_rslt = analysis_rslt.rename(columns = change_var_dict)
        
        if analysis_rslt.shape[0] == 0:
            dlp.logger.info('Ray Tune Not work Maybe')
        elif valid_date == validation_dates[0]:
            analysis_rslt_df = analysis_rslt.copy()
        else:
            analysis_rslt_df = pd.merge(analysis_rslt_df, analysis_rslt, how = 'inner', on = [x for x in analysis_rslt.columns if 'config' in x])

    #########################################
    # 2.4 Hyperparam별 Rank 산출 및 Top3 선택
    #########################################
                  
    ##### hyperparam case기준 Total Loss 계산 - 최근에 가중치 부여
    loss_df_byparam = analysis_rslt_df.groupby([x for x in analysis_rslt_df.columns if 'config' in x]).mean().reset_index()
    loss_df_byparam = loss_df_byparam.drop([x for x in loss_df_byparam.columns if 'config' not in x], axis = 1)
    weight = sorted([np.reciprocal(float(x+1)) for x in range(len(validation_dates))])
    for col in ['train_loss', 'valid_loss', 'valid_corr', 'valid_std', 'valid_nmae', 'valid_smape']:
        weighted_mean = analysis_rslt_df[[x for x in analysis_rslt_df.columns if col in x]].T.apply(lambda x:np.average(x, weights = weight))
        loss_df_byparam[col] = weighted_mean

                  
    ##### Validation loss 기준 상위 10%만 Filtering
    rank_df = loss_df_byparam.copy()
    valid_loss_threshold = rank_df['valid_loss'].quantile(0.1)
    dlp.logger.info('valid_loss_threshold is {}'.format(valid_loss_threshold))    
    rank_df = rank_df[rank_df['valid_loss'] <= valid_loss_threshold]
    
    ##### 타 지표별 Rank 산출 - Param Score
    rank_df['rank_valid_corr'] = rank_df['valid_corr'].rank(method='dense', ascending=False) 
    rank_df['rank_valid_nmae'] = rank_df['valid_nmae'].rank(method='dense', ascending=True)
    rank_df['rank_valid_smape'] = rank_df['valid_smape'].rank(method='dense', ascending=True)
    rank_df['rank_train_loss'] = rank_df['train_loss'].rank(method='dense', ascending=True) 

    ##### 지표 Rank 별 Final rank 산출(가중합)
    loss_type_weight = [0.5,0.2,0.2,0.1]
    dlp.logger.info('Loss weight is {}'.format(loss_type_weight))
    
    rank_cal_df = rank_df[[x for x in rank_df.columns if 'rank' in x]].transpose()
    rank_df['fnl_rank'] = round(rank_cal_df.apply(lambda x : np.average(x, weights = loss_type_weight)),2)     

    ##### TOP3 Param select
    best_param = rank_df.sort_values('fnl_rank').iloc[:3]
    best_param = best_param.reset_index(drop=True).reset_index().rename(columns = {'index' : 'RANK'})
    best_param['RANK'] += 1

                  
    ####################
    # 2.5 최종 결과 저장
    ####################
    ##### Save best param
    best_param['Run_date'] = run_date
    best_param['Update_time'] = pd.datetime.now()
    best_param['Model_type'] = Model_type
    best_param['Target_Quater'] = calendar_df.loc['Quater', 'Gubun']
    best_param['Target_Q_START_Date'] = calendar_df.loc['Quater', 'Start']
    best_param['Target_Q_END_Date'] = calendar_df.loc['Quater', 'End']        
    best_param = best_param.reset_index(drop=True)
    best_param.to_csv(SAVE_MODEL_RTRN_DETAIL+'/best_param_{}_{}.csv'.format(calendar_df.loc['Quater', 'Start'], Model_type), index=False)


    ##### Save Analysis_report
    loss_df_byparam['Run_date'] = run_date
    loss_df_byparam['Update_time'] = pd.datetime.now()
    loss_df_byparam['Model_type'] = Model_type
    loss_df_byparam['Target_Q_START_Date'] = calendar_df.loc['Quater', 'Start']
    loss_df_byparam['Target_Q_END_Date'] = calendar_df.loc['Quater', 'End']
    loss_df_byparam = loss_df_byparam.reset_index(drop=True)
    loss_df_byparam.to_csv(SAVE_MODEL_RTRN_DETAIL +'/Combined_rslt_{}_{}.csv'.format(calendar_df.loc['Quater', 'Start'], Model_type))
    analysis_rslt_df.to_csv(SAVE_MODEL_RTRN_DETAIL +'/Detail_rslt_{}_{}.csv'.format(calendar_df.loc['Quater', 'Start'], Model_type))
    

    ##### Save Input & Raw DataSet
    # 예측 수행시 사용된 Raw Data 저장
    raw_data.to_csv(SAVE_MODEL_RTRN_DETAIL+'/Train_INPUT_RAW_DLN_{}_'.format(calendar_df.loc['Quater', 'Start']) + 'M+' + str(shift_idx)+'.csv') 
    # 예측 수행시 사용된 Input Data 저장
    input_set.to_csv(SAVE_MODEL_RTRN_DETAIL+'/Train_INPUT_PRE_DLN_{}_'.format(calendar_df.loc['Quater', 'Start']) + 'M+' + str(shift_idx)+'.csv') 

    ##### Ray Quit
    ray.shutdown()

    ##### Make rslt_df and save file
    if len(glob.glob(os.path.join(SAVE_MODEL_RTRN_TOT,'*{}.csv').format(Model_type))) == 0:
        best_param.to_csv(os.path.join(SAVE_MODEL_RTRN_TOT,'log_best_{}.csv'.format(Model_type)))
        loss_df_byparam.to_csv(os.path.join(SAVE_MODEL_RTRN_TOT,'log_{}.csv'.format(Model_type)))
        
        print('Tune Log folder is empty & Save First Param set'.format(Model_type))
        dlp.logger.info('Tune Log folder is empty & Save First Param set'.format(Model_type))                    

    else:
        ## Read_Log
        try:
            log_best = pd.read_csv(os.path.join(SAVE_MODEL_RTRN_TOT,'log_best_{}.csv'.format(Model_type)), index_col = 0)
            log_detail = pd.read_csv(os.path.join(SAVE_MODEL_RTRN_TOT,'log_{}.csv'.format(Model_type)), index_col = 0)
            print('{} Hyper Param csv load Complete '.format(Model_type))
            dlp.logger.info('{} Hyper Param csv load Complete'.format(Model_type))
            
            ## Check File import
            if (log_best.shape[0] == 0) | (log_detail.shape[0] == 0):
                print('Check {} : Tune File Import Error'.format(Model_type))
                dlp.logger.info('Check {} : Tune File Import Error'.format(Model_type))
            
        except:
            log_best = pd.DataFrame()
            log_detail = pd.DataFrame()
            print('Check {} : Hyper Param csv is None'.format(Model_type))
            dlp.logger.info('Check {} : Hyper Param csv is None'.format(Model_type))
            

        ## Check column size
        if (best_param.shape[1] == log_best.shape[1]) & (loss_df_byparam.shape[1] == log_detail.shape[1]):
            log_best = log_best.append(best_param)
            log_detail = log_detail.append(loss_df_byparam)
            print('{} Tune result append complete'.format(Model_type))
            dlp.logger.info('{} Tune result append complete'.format(Model_type))
            
            log_best.to_csv(os.path.join(SAVE_MODEL_RTRN_TOT,'log_best_{}.csv'.format(Model_type)))
            log_detail.to_csv(os.path.join(SAVE_MODEL_RTRN_TOT,'log_{}.csv'.format(Model_type)))        
            print('{} Tune result Save to CSV complete'.format(Model_type))
            dlp.logger.info('{} Tune result Save to CSV complete'.format(Model_type))
            
        else:
            best_param.to_csv(os.path.join(SAVE_MODEL_RTRN_TOT,'BACK_UP/Backup_{}_log_best_{}_{}.csv'.format(run_date, calendar_df.loc['Quater', 'Start'], Model_type)))
            loss_df_byparam.to_csv(os.path.join(SAVE_MODEL_RTRN_TOT,'BACK_UP/Backup_{}_log_{}_{}.csv'.format(run_date, calendar_df.loc['Quater', 'Start'], Model_type)))
            print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
            print('Check {} : Column Unmatching Warning'.format(Model_type))
            dlp.logger.info('Check {} : Column Unmatching Warning'.format(Model_type))
