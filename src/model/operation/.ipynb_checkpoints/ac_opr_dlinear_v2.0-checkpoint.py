# -*- coding: utf-8 -*-

# -*- coding: utf-8 -*-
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
import pickle
import copy
from pygam import LinearGAM, ExpectileGAM
import pygam

from functools import reduce
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.svm import NuSVR

# for bootstrap
from scipy import stats
from scipy.stats import dirichlet

## for time
import time
from tqdm import tqdm
from datetime import datetime as dt
from datetime import timedelta
from dateutil.relativedelta import relativedelta
from pandas.tseries.offsets import BDay 
from pandas.tseries.offsets import MonthEnd, MonthBegin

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


    
### Dlinear model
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
    def __init__(self, window_size, forecast_size, kernel_size, individual, feature_size):
        super(LTSF_DLinear2, self).__init__()
        self.window_size = window_size
        self.forecast_size = forecast_size
        self.decompsition = series_decomp(kernel_size)
        self.individual = individual
        self.channels = feature_size
        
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
            
        trend_output = trend_output.permute(0,2,1)
        seasonal_output = seasonal_output.permute(0,2,1)        
        x = seasonal_output + trend_output
        x = self.interaction_output(x)
        return x

def timedecay(result, shift_len, seq_name, pred_date_range, range_num):
    '''
    timedecay 수행 기간을 계산한 후 timedecay를 수행한다.

    input  : result            : 일별 예측 결과(timedecay 수행 전)
             shift_len         : 예측길이 (ex. M+1: 20, M+4: 80)
             seq_name          : timedecay 대상 (ex. 'PRED_VAL')
             pred_date_range   : 모델 실행일자 list (ex. ["2022-12-15", "2022-12-13")
             range_num         : 모델 실행일자 index (ex. 1)
    return : df_ret_daily        : timedecay 결과 df (pd.DataFrame)
             col_date            : 모델 실행일자 str (ex. "2022-12-15")
             slice_start_date    : 모델 예측기간 시작일자 str (ex. "2022-12-15")
             slice_end_date      : 모델 예측기간 마지막 일자 str (ex. "2023-01-05")
    '''
    exp_end_date = pred_date_range[range_num]
    exp_start_date = (pd.to_datetime(exp_end_date) - BDay(shift_len)).strftime('%Y-%m-%d')
    slice_start_date = exp_end_date
    slice_end_date = (pd.to_datetime(exp_end_date) + BDay(shift_len-1)).strftime('%Y-%m-%d')
    col_date = pred_date_range[range_num]
    daily = result[result.PRED_DATE >=exp_start_date]
    daily = daily[daily.PRED_DATE <= exp_end_date]
    
    daily = daily.sort_values(['PRED_DATE','PRED_TARGET_DATE','PRED_TARGET_POINT'])
    daily['key'] = daily['PRED_DATE'] +  daily['PRED_TARGET_DATE'] +  daily['PRED_TARGET_POINT']
    daily = daily.drop_duplicates('key', keep = 'last')
    daily = daily.drop('key',axis=1)
    
    df_ret_daily = get_exp_smooth(daily, weight_dict, shift_len, seq_name)
    
    return df_ret_daily, col_date, slice_start_date, slice_end_date



def first_value_adj(pred, real_before):
    '''
    예측값에 첫값 보정을 수행한다.

    input  : pred          : timedecay 결과값
             real_before   : 하루전 실제 환율값
    return : ret        : 첫값 보정 수행 결과 df (pd.DataFrame)
    '''
    gap = real_before[-1] - pred[0]
    ret = pred + gap
    return ret



def get_exp_smooth(seqex, weight_dict, shift, seq_name):
    '''
    Ver 2023.05.26 전값보정을 위해 수정
    
    timedecay를 수행하기 위해 지수 평활법(Exponential smoothing)을 적용한다.

    input  : seqex        : 일별 예측값
             weight_dict  : 시점에 따른 가중치
             shift        : 예측길이 (ex. M+1: 20, M+4: 80)
             seq_name     : timedecay 대상 (ex. 'PRED_VAL')
    return : df_ret       : timedecay 결과 df (pd.DataFrame)
    '''
    pred_date_list = seqex.PRED_DATE.drop_duplicates().tolist()
    pred_target_date_list = seqex.PRED_TARGET_DATE.drop_duplicates().tolist()

    df_exp_smooth = pd.DataFrame()

    for date in pred_date_list:
        seqex_slice_by_date = seqex[seqex.PRED_DATE == date]
        seqex_slice_by_date= seqex_slice_by_date.loc[:,['PRED_TARGET_DATE', seq_name]]
        seqex_slice_by_date.set_index('PRED_TARGET_DATE', inplace = True)
        seqex_slice_by_date = seqex_slice_by_date.T
        seqex_slice_by_date.reset_index(inplace = True, drop = True)
        seqex_slice_by_date.index = [date]

        if date == pred_date_list[-1]:
            seqex_slice_by_date[pred_date_list[-2]] = seqex_slice_by_date.T.iloc[0].item()
            seqex_slice_by_date = seqex_slice_by_date[sorted(seqex_slice_by_date.columns)]      
            
        df_exp_smooth = df_exp_smooth.append(seqex_slice_by_date)

    df_ret = pd.DataFrame()
    for target_date in pred_target_date_list:
        exp_source = df_exp_smooth.loc[:,target_date].dropna()
        source_len = len(exp_source)
        weights = weight_dict[source_len+shift+1] # # 수정 Parts
        weighted_ts = exp_source  * np.flip(weights, 0)
        exp_val = weighted_ts.sum()
        df_ret = df_ret.append(pd.DataFrame([exp_val], index = [target_date]))
    return df_ret




def get_time_vars(target_df, shift, cutoff_rt = 0.90):
    
    def_target = target_df.copy()
    
    if 'DataFrame' not in str(type(def_target)):
        def_target = pd.DataFrame(def_target)
   
    try:
        def_target.index = [x.strftime('%Y-%m-%d') for x in def_target['USDKRW'].index]
    except:
        pass
    
    ## GAM Param
    if shift == 20:
        splines_size = len(set([x[:7] for x in def_target.index]))
    else:
        splines_size = int(len(set([x[:7] for x in def_target.index]))/4)
    lam = np.logspace(-3, 3, 11)
    X = np.array([i for i in range(len(def_target.index))]).reshape(-1,1)
    
    # GAM Fit
    gam = LinearGAM(pygam.s(0, spline_order=1, n_splines = splines_size))
    gam.gridsearch(X, def_target.values.reshape(-1,1), lam=lam)
    y_hat = gam.predict(X)
    
    ## Make slope and DIR
    temp_cal_df = def_target.copy()
    temp_cal_df['SMOOTH_GAM'] = y_hat
    temp_cal_df['SLOPE'] = np.gradient(y_hat)
    temp_cal_df['SLOPE_DIR'] = [1 if x > 0 else -1 if x < 0 else 0 for x in np.gradient(y_hat)]

    ## get local extremum point
    by_len = shift
    local_extremum_df = pd.DataFrame(columns = ['SAVE_IDX', 'RNF_INDICATOR'], index = temp_cal_df.index)
    for date in temp_cal_df.index:
        date_idx = np.where(temp_cal_df.index == date)[0].item()

        if (date_idx < by_len) | (date_idx > temp_cal_df.shape[0] - by_len):
            continue
        before = temp_cal_df.iloc[date_idx-by_len : date_idx].copy()
        after = temp_cal_df.iloc[date_idx+1 : date_idx+by_len+1].copy()

        filter_1 = ((before['SLOPE_DIR'].sum() * after['SLOPE_DIR'].sum()) < 0)
        filter_2 = (abs(before['SLOPE_DIR'].sum())==by_len) & (abs(after['SLOPE_DIR'].sum())==by_len) 
        save_filter = filter_1 * filter_2       

        if before['SLOPE_DIR'].sum() > 0:
            rise_n_fall = 1
        elif before['SLOPE_DIR'].sum() < 0:
            rise_n_fall = -1

        if save_filter == 1:
            if len(local_extremum_df['SAVE_IDX']) == 0:
                local_extremum_df.loc[date,'SAVE_IDX'] = date_idx
                local_extremum_df.loc[date,'RNF_INDICATOR'] = rise_n_fall
            else:
                if local_extremum_df['SAVE_IDX'].iloc[-1]+1 == date_idx:
                    continue
                else:
                    local_extremum_df.loc[date,'SAVE_IDX'] = date_idx
                    local_extremum_df.loc[date,'RNF_INDICATOR'] = rise_n_fall

    # Make time variable
    local_extremum_df = local_extremum_df.dropna()

    save_date_lst = local_extremum_df.index.sort_values(ascending = False).tolist()

    cutoff = temp_cal_df['SMOOTH_GAM'].diff(shift).abs().quantile(cutoff_rt)
    remove_dates = []
    for save_date_idx in range(len(save_date_lst)):
        if (save_date_idx+1 == len(save_date_lst)) | (save_date_idx == 0) | (save_date_lst[save_date_idx] in remove_dates):
            continue
        save_date = save_date_lst[save_date_idx]
        be_1step_date = save_date_lst[save_date_idx-1]
        af_1step_date = save_date_lst[save_date_idx+1]

        if ((np.abs(temp_cal_df.loc[save_date]['SMOOTH_GAM'] - temp_cal_df.loc[be_1step_date]['SMOOTH_GAM']) < cutoff) 
            & (np.abs(temp_cal_df.loc[af_1step_date]['SMOOTH_GAM'] - temp_cal_df.loc[save_date]['SMOOTH_GAM']) < cutoff)) :
            remove_dates.append(save_date)

    # make recount_df
    recount_df =  local_extremum_df.loc[~local_extremum_df.index.isin(remove_dates)].copy()

    recount_df = recount_df.loc[recount_df[recount_df['SAVE_IDX'].diff(1) != 1].index]

    # make time_Df
    temp_cal_df['SLOPE_MEAN'] = temp_cal_df['SLOPE'].rolling(shift).mean().fillna(0)
    temp_cal_df = pd.merge(temp_cal_df, recount_df[['RNF_INDICATOR','SAVE_IDX']], how = 'left', left_index = True, right_index = True)
    temp_cal_df['DAYS'] = range(1, temp_cal_df.shape[0]+1)
    temp_cal_df['SAVE_IDX'] = temp_cal_df['SAVE_IDX'].fillna(method = 'bfill')
    temp_cal_df['SAVE_IDX'] = temp_cal_df['SAVE_IDX'].fillna(method = 'ffill')
    temp_cal_df = temp_cal_df.fillna(0)
    temp_cal_df['TREND_TIME'] = temp_cal_df.groupby(['SAVE_IDX']).cumcount()

    # do RobustScaling
    scaler = RobustScaler()
    scaler_cols = ['SLOPE_MEAN', 'DAYS', 'TREND_TIME']
    for col in scaler_cols:
        temp_cal_df[col] = scaler.fit_transform(temp_cal_df[col].values.reshape(-1,1))

    return_var_lst = ['TREND_TIME', 'DAYS']
    return_df_scaled = temp_cal_df[return_var_lst].copy()
    
    del temp_cal_df
        
    return return_var_lst, return_df_scaled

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
        qunatile_values = round(temp.quantile(qunatile_lst),5).unique()

        qunatile_values[0] = -np.inf
        qunatile_values[-1] = np.inf

        rslt = pd.cut(temp, bins = qunatile_values, labels = sorted(range(len(qunatile_values)))[1:]).astype(float)

        scaler = RobustScaler()
        rslt_scaled = scaler.fit_transform(rslt.values.reshape(-1,1)) 

    return rslt_scaled



'''
######################
# 1 사용자 정의 param 
######################
'''

# ## 모델 실행일자 설정 및 예측길이 설정`
shift_len_list = [20, 80] # 예측 길이 List # hardcoded param 

run_date =  sys.argv[1] # 모델 실행일자
target_db = int(sys.argv[2]) # # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)

args = dotdict()
args.train_start_date = '2015-01-01' # hardcoded param 
args.target_name = str('USDKRW') # hardcoded param 


'''
###################
# Path 설정 및 생성
###################
'''

if target_db == 1:
    ### Dataset path 설정
    pmo_path = dlp.dataset_paths['PREP']+'/data/'               # datasets : 일별 전처리 input / 환율 target / 분기별 input 변수 선후행 정보
    path_fs = pmo_path+'fs/'                                    # datasets : 분기별 input 변수 선후행 정보
    path_prep = pmo_path+'prep/'                                # folder : 일별 전처리 input 상위 폴더
    aml_path = dlp.dataset_paths['AML']
    aml_path_rtrn =  os.path.join(aml_path, 'rtrn')
    path_lst = [path_prep, path_fs]

    ### 일별 예측결과 저장 path 생성
    SAVE_PATH_MODEL_OPR = os.path.join(aml_path, 'opr')
    os.makedirs(SAVE_PATH_MODEL_OPR,exist_ok = True)
    
else:
    ### Dataset path 설정
    pmo_path = dlp.dataset_paths['PREP_D']+'/data/'               # datasets : 일별 전처리 input / 환율 target / 분기별 input 변수 선후행 정보
    path_fs = pmo_path+'fs/'                                    # datasets : 분기별 input 변수 선후행 정보
    path_prep = pmo_path+'prep/'                                # folder : 일별 전처리 input 상위 폴더
    aml_path = dlp.dataset_paths['AML_D']
    aml_path_rtrn = os.path.join(aml_path, 'rtrn')
    path_lst = [path_prep, path_fs]

    ### 일별 예측결과 저장 path 생성
    SAVE_PATH_MODEL_OPR = os.path.join(aml_path, 'opr')
    os.makedirs(SAVE_PATH_MODEL_OPR, exist_ok = True)  


'''
################################################################################################ 
# 2. D-linear 일별 예측 수행
#   - 결과 DB에서 예측값이 결측된 일자를 확인하고 (최대 20영업일) 결측된 일자까지 예측을 수행한다. 
################################################################################################
'''

empty_dates_m1 = prep.check_empty_dates('DLN_PRED_RSLT', run_date, 'M+1', 1, target_db, 20)
empty_dates_m4 = prep.check_empty_dates('DLN_PRED_RSLT', run_date, 'M+4', 1, target_db, 20)
print('empty_dates_m1 :', empty_dates_m1)
print('empty_dates_m4 :', empty_dates_m4)


for shift_len in shift_len_list:

    if shift_len == 20:
        shift_idx = 1
        Model_type = 'M+1'
    else:
        shift_idx = 4
        Model_type = 'M+4'
        
    
    print('shift_idx : ', 'M+'+str(shift_idx))
    print('run_date : ', run_date)
    
   # 예측수행일 기준 예측 결과 저장 Path 생성
    SAVE_PATH_MODEL_OPR_PRED = os.path.join(SAVE_PATH_MODEL_OPR, run_date)
    os.makedirs(SAVE_PATH_MODEL_OPR_PRED, exist_ok = True)
    

    empty_dates = empty_dates_m1 if shift_len==20 else empty_dates_m4

    for emp_pred_date in tqdm(empty_dates):

        print(empty_dates)
        print('emp_pred_date : ' , emp_pred_date)
        print('model_nm : M +', shift_idx)
        
        forecast_result = pd.DataFrame()
        calendar_df = QM_serch_BDay(emp_pred_date)

        ## Setting seed
        seed = 1000
        set_seed(seed)


        ###############################################################################################################
        # 데이터 Import 및 날짜 지정
        ###############################################################################################################
        
        version_date = prep.get_fs_ver(path_fs, emp_pred_date) #예측 수행일 기준 가장 가까운 날의 pearson 버전 
        target_end_date = (pd.to_datetime(emp_pred_date) - BDay(1)).strftime('%Y-%m-%d')

        # 동행성 예측
        db_target = dbh.select_data('TARGET', 1, 'DATE', DATE_START=args.train_start_date, DATE_END=target_end_date)
        target = db_target.set_index('DATE')[['USDKRW']]
        
        
        ################################################################################################
        # Input data import and preprocessing
        ################################################################################################
        time_var_lst, time_df_scaled = get_time_vars(target, shift_len)
        time_df_scaled = time_df_scaled[time_var_lst]

        ## 데이터 불러오기
        raw_data, data, vars_, idx = variable_shift(path_lst, shift_len, emp_pred_date, version_date, target, args.train_start_date)        
        data = pd.merge(data, time_df_scaled, left_index = True, right_index = True, how = 'left')        
        data = pd.merge(data, target.loc[idx], left_index = True, right_index = True, how = 'left')
        
        train_end_date = (pd.to_datetime(emp_pred_date) - BDay(shift_len+1)).strftime('%Y-%m-%d')
        test_start_date = (pd.to_datetime(train_end_date) + BDay(1)).strftime('%Y-%m-%d')
        seq_end_date = (pd.to_datetime(test_start_date) + BDay(shift_len)).strftime('%Y-%m-%d')

        
        data_set = data.copy()
        

        ###############################################################################################################
        # 학습된 모델 Import
        ###############################################################################################################

        # drop duplicates
        version_set = sorted(set(x.split('/')[-1] for x in glob.glob(os.path.join(aml_path_rtrn ,'SEQ_DLN_ENS','*','*'))))

        # Version Setting
        version_list = sorted((x for x in version_set if len([i for i in x if i.isalpha()]) == 0))
        version_list = [x for x in version_list if x <= emp_pred_date][-5:]

        # Trained model collect
        Trained_model_df = pd.DataFrame()
        params_df = pd.DataFrame()
        for version in version_list:
            file_path_list = glob.glob(os.path.join(aml_path_rtrn,'SEQ_DLN_ENS','*',f"{version}",'TRAINED_MODEL',f"{Model_type}",'*'))
            folder_list = [x.split('SEQ_DLN_ENS')[-1].split('/')[1] for x in file_path_list if 'Train_INPUT_PARAM_TOTSET' in x]
                        
            for folder in folder_list:
                folder_date = folder
                file_path_detail_list = glob.glob(os.path.join(aml_path_rtrn,'SEQ_DLN_ENS',f"{folder_date}",f"{version}",'TRAINED_MODEL',f"{Model_type}",'*'))
                file_path_detail_list = sorted(file_path_detail_list, reverse = True)
                
                for x in file_path_detail_list:
                    if '.pkl' in x:
                        split_rslt = x.split('/')
                        folder_date = folder_date
                        target_date = [i for i in split_rslt if len([j for j in i if j.isalpha()]) == 0][2]
                        target_mon = split_rslt[-2]
                        pth_path = x
                        Trained_model_df = Trained_model_df.append(pd.DataFrame([folder_date,target_date,target_mon,pth_path]).transpose())

                    elif 'PARAM_TOTSET' in x:
                        param_df_part = pd.read_csv(x,index_col = 0)
                        try:
                            param_df_part['Target_date'] = target_date
                        except:
                            param_df_part['Target_date'] = None
                        params_df = params_df.append(param_df_part)

                    else:
                        continue
                        
                if len(file_path_detail_list) % 4 != 0:
                    print('{} Trained Version dont have enough file plz check Train_model path'.format(version))
                    pd.set_option('display.max_colwidth', -1)
                    print(pd.DataFrame(file_path_detail_list))
                    dlp.logger.info('{} Trained Version dont have enough file plz check Train_model path'.format(version))
                    dlp.logger.info(pd.DataFrame(file_path_detail_list))
                    continue

        Trained_model_df.columns = ['Folder_date', 'Target_date','Target_model','Model_path']

#         2024.01.15 제거
#         ## Model의 Target_date가 Emp date 포함 주차의 월요일보다 크거나 같도록 filter를 생성
#         Model_filter = Trained_model_df['Target_date'] >= (pd.to_datetime(emp_pred_date) - BDay(pd.to_datetime(emp_pred_date).weekday())).strftime('%Y-%m-%d')
        
#         if np.sum(Model_filter) == 0: 
#             # 만약 이번주차 학습모델이 없다면 제일 최근 학습결과를 가져오도록
#             print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
#             print('There is no Trained Model in this week')
#             dlp.logger.info('There is no Trained Model in this week')
#         else:
#             Trained_model_df = Trained_model_df[Model_filter]
        

        Trained_model_last = Trained_model_df.sort_values(['Target_date', 'Folder_date']).iloc[-1]
        params_df = params_df[params_df['Target_date'] == Trained_model_last['Target_date']]
        params_df = params_df.sort_values(['Target_Quater', 'RANK', 'Update_time']).drop_duplicates(['Target_Quater', 'RANK'], keep = 'last')

        ## 최신 모델 Train rslt load
        with open(Trained_model_last['Model_path'], 'rb') as f:
            train_rslt_byrank = pickle.load(f)
        

        # Train 된 상태를 저장(Train이 잘됐는지 확인하기 위함)
        trained_status = pd.DataFrame()
        for dict_key in train_rslt_byrank:
            for sub_dict_key in train_rslt_byrank[dict_key][1]:
                trained_status = trained_status.append(train_rslt_byrank[dict_key][1][sub_dict_key])
        trained_status.index = sorted([str(x)+'_Valid_A_True' for x in params_df['RANK'].unique()] +[str(x)+'_Valid_B_False' for x in params_df['RANK'].unique()])
        trained_status = trained_status[['best_val_loss','best_train_loss','best_val_corr']]
        
        print(f"ENP_PRED_DATE : {emp_pred_date} and MODEL_TYPE : {Model_type}, Folder_date = {Trained_model_last[['Folder_date']].item()}, Target_date = {Trained_model_last[['Target_date']].item()}")
        dlp.logger.info(f"ENP_PRED_DATE : {emp_pred_date} and MODEL_TYPE : {Model_type}, Folder_date = {Trained_model_last[['Folder_date']].item()}, Target_date = {Trained_model_last[['Target_date']].item()}")         
        print(trained_status)
        dlp.logger.info(trained_status)

        ###############################################################################################################
        # Test set 생성 및 예측값 출력
        ###############################################################################################################

        pred_list = []
        for dict_key in train_rslt_byrank:
            pred_result = pd.DataFrame()
            params_df_idv = params_df[params_df['RANK'] == dict_key]
            window_size = params_df_idv[(x for x in params_df_idv.columns if 'window_size' in x)].values.item()
            n_qunatile = params_df_idv[(x for x in params_df_idv.columns if 'n_qunatile' in x)].values.item()
            print(f'window_size : {window_size}, n_qunatile : {n_qunatile}')      

            for sub_dict_key in train_rslt_byrank[dict_key][0]:
                trained_model = train_rslt_byrank[dict_key][0][sub_dict_key]
                if shift_len == 20:
                    valid_date = (pd.to_datetime(Trained_model_last['Target_date']) - relativedelta(months = 3)).strftime('%Y-%m-%d')                    
                else:
                    valid_date = (pd.to_datetime(Trained_model_last['Target_date']) - relativedelta(years = 1)).strftime('%Y-%m-%d')   

                ## to quantile
                input_set = data_set.copy()
                validation_len = data_set[valid_date:].shape[0] if 'true' in sub_dict_key.lower() else None

                for col in [e for e in input_set.columns if e not in ['USDKRW'] + time_var_lst]:    
                    input_set[col] = quantile_replace(input_set[col], n_qunatile = n_qunatile, valid_period = validation_len)   

                # Make Test_set
                test_X = input_set.copy()
                test_X_ten = torch.tensor(np.array(test_X), dtype = torch.float)
                test_X_fnl = test_X_ten.unfold(0, window_size,1).permute(0,2,1)

                ## make Test Y
                test_Y_array = input_set.iloc[window_size:]['USDKRW'].values
                test_Y_df = pd.DataFrame()
                for i in range(test_X_fnl.shape[0]):
                    sliced_array = test_Y_array[i:]
                    sliced_array = sliced_array[:shift_len]
                    sliced_df = pd.DataFrame(sliced_array.reshape(1,-1), columns = sorted(range(sliced_array.shape[0])))
                    test_Y_df =  test_Y_df.append(sliced_df)

                # Model 적합(예측값 출력)
                forecast_set = trained_model(test_X_fnl)[:,:,-1]
                pred_result[f"{str(dict_key) + '_' + sub_dict_key}_PRED"] = forecast_set.detach().numpy().reshape(-1)
                pred_result['TRUE'] = test_Y_df.values.reshape(-1)
                pred_result.index = sorted(range(pred_result.shape[0]), reverse = True)
                pred_list.append(pred_result)

        combined_result = reduce(lambda left, right: pd.merge(left, right, left_index = True, right_index = True), pred_list)
        combined_result = combined_result.T.drop_duplicates().T
        combined_result = combined_result.reset_index(drop=True)
        combined_result.columns = [('_').join(x.split('_')[:-1]) for x in combined_result.columns]
        
       
        print('START_DLN_ENS')
        ## apply stacking methods by linear regression
        
        lin_test = combined_result.iloc[-shift_len:].reset_index(drop=True).copy()
        lin_train = combined_result.iloc[:-shift_len].reset_index(drop=True).copy()
        lin_train = lin_train.dropna()
        
        ## scaled_df
        scaler_x = StandardScaler()
        scaled_train_x = pd.DataFrame(scaler_x.fit_transform(lin_train.drop(['TRUE'],axis = 1)))
        scaled_test = pd.DataFrame(scaler_x.transform(lin_test.drop(['TRUE'],axis = 1)))
        
        
        ## import ens model
        ens_model = NuSVR() if shift_len == 20 else LinearRegression()
        ens_model.fit(scaled_train_x, lin_train[['TRUE']])
        ensembled_forecast_y = ens_model.predict(scaled_test)
        

        ## output_set 만들기
        forecast_result['PRED_TARGET_DATE'] = pd.date_range(seq_end_date, periods = shift_len, freq='b').strftime('%Y-%m-%d')
        forecast_result['PRED_DATE'] = seq_end_date  # 예측 시점일 추가 (traget-1day)
        forecast_result['PRED_VAL'] = ensembled_forecast_y
        forecast_result['MODEL_ID'] =  'DLN' + version_date
        forecast_result['PRED_TARGET_POINT'] = Model_type
        forecast_result['CORRECT_YN'] = 0  # daily 예측 - 0 / daily + 첫값보정 - 1 / daily + timedecay + 첫값보정 - 2
        forecast_result['UPDATE_DATE'] = dt.today().strftime('%Y-%m-%d-%H:%M:%S')
        common_rslt = forecast_result.copy()

        daily_result = common_rslt[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN', 'UPDATE_DATE']]        
        # Daily Dln 결과값 .csv 저장
        SAVE_PATH_MODEL_OPR_PRED_MD = os.path.join(SAVE_PATH_MODEL_OPR_PRED, emp_pred_date, 'SEQ_DLN_ENS' , 'M+' + str(shift_idx))
        os.makedirs(SAVE_PATH_MODEL_OPR_PRED_MD, exist_ok = True)


        raw_data.to_csv(SAVE_PATH_MODEL_OPR_PRED_MD+'/INPUT_RAW_DLN'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv') # 일별 예측 수행시 사용된 Raw Data 저장
        input_set.to_csv(SAVE_PATH_MODEL_OPR_PRED_MD+'/INPUT_PRE_DLN'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv') # 일별 예측 수행시 사용된 Input Data 저장
        daily_result.to_csv(SAVE_PATH_MODEL_OPR_PRED_MD+'/PRED_DAILY_DLN'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv')

        # Daily Dln 결과값 DB 저장 (CORRECT_YN = 0)
        daily_result_df_db = daily_result[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN']]
        dbh.save_data(daily_result_df_db, 'DLN_PRED_RSLT', target_db, cnt=20)        


        
        
    ################################################################################################
    # Dlinear 일별 예측 수행 - 예측값보정 / TIME_DCAY
    ################################################################################################

    empty_dates = empty_dates_m1 if shift_len==20 else empty_dates_m4

    for range_num, emp_pred_date in tqdm(enumerate(empty_dates)):

        version_date = prep.get_fs_ver(path_fs, emp_pred_date) #예측 수행일 기준 가장 가까운 날의 pearson 버전 
        print('fs version_date : ', version_date)        
        print('emp_pred_date : ' , emp_pred_date)
        print('range_num :', range_num)
        print('model_nm : M+', shift_idx)

        ## CORRECT_YN = '0' import
        daily_result_db = dbh.select_data('DLN_PRED_RSLT', target_db, between_field_nm = 'PRED_DATE', DATE_START=args.train_start_date, DATE_END=emp_pred_date, PRED_TARGET_POINT='M+'+str(shift_idx), CORRECT_YN='0')
        daily_result_db = daily_result_db.sort_values(['PRED_DATE','PRED_TARGET_DATE', 'UPDATE_DATE'])
        daily_result_db = daily_result_db.drop_duplicates(['PRED_DATE','PRED_TARGET_DATE'], keep = 'last')
   


        ## CORRECT_YN = '1' import
        previous_pred_date = (pd.to_datetime(emp_pred_date) - BDay(1)).strftime('%Y-%m-%d')
        daily_padj_result_db = dbh.select_data('DLN_PRED_RSLT', target_db, between_field_nm = 'PRED_DATE', DATE_START=args.train_start_date, DATE_END=previous_pred_date, PRED_TARGET_POINT='M+'+str(shift_idx), CORRECT_YN='1')
        if len(daily_padj_result_db) ==0:
            daily_padj_result_db = daily_result_db.copy()
            daily_padj_result_db = daily_padj_result_db.drop(daily_padj_result_db.index, axis = 0)
            
#######################################################
#         daily_padj_result_db = daily_padj_result_db[((daily_padj_result_db['PRED_DATE'] <= previous_pred_date)
#                                                      & (daily_padj_result_db['PRED_TARGET_POINT'] == 'M+'+str(shift_idx)) 
#                                                      & (daily_padj_result_db['CORRECT_YN'] == 1) 
#                                                     )]             
#######################################################
            

        daily_padj_result_db = daily_padj_result_db.sort_values(['PRED_DATE','PRED_TARGET_DATE', 'UPDATE_DATE'])
        daily_padj_result_db = daily_padj_result_db.drop_duplicates(['PRED_DATE','PRED_TARGET_DATE'], keep = 'last')

        ## Target import
        target = dbh.select_data('TARGET', 1)
        target.set_index('DATE',inplace = True)
        target = pd.DataFrame(target.loc[:,'USDKRW'])
        target.index = pd.to_datetime(target.index)

        ## exp weight import
        # 전값보정을 위해 수정
        weight_dict = prep.get_weight_dict(shift_len+1)
        seq_name = 'PRED_VAL'


        ## empty dataframe setting
        # Tdecay : Time Dcay
        # Vdaj : 전값 보정
        # --> Timde Dcay 수행 전 예측 수행일 -BDay(1)과 실제값을 맞춤
        # Padj : 예측값 보정
        # --> 당일 예측seq의 당일 예측값과 / 전일예측 seq의 당일 예측값을 맞춤
        df_padj_ret = pd.DataFrame()
        df_tdcay_adj_ret = pd.DataFrame()
        df_pvadj_ret = pd.DataFrame()


        Padj_result_df = pd.DataFrame()
        Padj_Tdecay_Vadj_result_df = pd.DataFrame()        
        PVadj_result_df = pd.DataFrame()



        ################################################################################################
        # 예측값 보정
        ################################################################################################        
        present_c0_pred = daily_result_db[(daily_result_db['PRED_DATE'] == emp_pred_date) & (daily_result_db['PRED_TARGET_DATE'] == emp_pred_date)]['PRED_VAL'].item()
        previous_c1_pred = present_c0_pred

        if len(daily_padj_result_db) != 0:
            previous_c1_pred = daily_padj_result_db[(daily_padj_result_db['PRED_DATE'] == previous_pred_date) & (daily_padj_result_db['PRED_TARGET_DATE'] == emp_pred_date)]['PRED_VAL'].item()

        pred_value_diff = previous_c1_pred - present_c0_pred

        # 예측값 보정
        padj_array = daily_result_db[daily_result_db['PRED_DATE'] == emp_pred_date]['PRED_VAL'].values + pred_value_diff
        padj_index = daily_result_db[daily_result_db['PRED_DATE'] == emp_pred_date]['PRED_TARGET_DATE'].tolist()

        # result save
        df_padj_ret['PRED_VAL'] = padj_array
        df_padj_ret['PRED_TARGET_DATE'] = padj_index
        df_padj_ret['MODEL_ID'] = 'DLN'+version_date
        df_padj_ret['PRED_DATE'] = empty_dates[range_num]
        df_padj_ret['PRED_TARGET_POINT'] = 'M+' + str(shift_idx)
        df_padj_ret['CORRECT_YN'] = 1
        df_padj_ret['UPDATE_DATE'] = dt.today()
        df_padj_ret = df_padj_ret[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN', 'UPDATE_DATE']]        

        Padj_result_df = pd.concat([Padj_result_df, df_padj_ret], axis=0)
        Padj_result_df = Padj_result_df.reset_index(drop=True)

        if Padj_result_df.shape[0] != shift_len:
            dlp.logger.info("ERROR : Padj_result_df's PRED len is wrong")                 


        ################################################################################################
        # 예측값 보정 + Timedecay + 전값 보정 
        ################################################################################################
        
        ##끝값 Delta 저장
        Padj_result_df_last_delta = Padj_result_df['PRED_VAL'].iloc[-1]-Padj_result_df['PRED_VAL'].iloc[-2]
        ##
        
        daily_padj_result_db = daily_padj_result_db.append(Padj_result_df)
        daily_padj_result_db = daily_padj_result_db.sort_values(['PRED_DATE','PRED_TARGET_DATE', 'UPDATE_DATE'])
        daily_padj_result_db = daily_padj_result_db.drop_duplicates(['PRED_DATE','PRED_TARGET_DATE'], keep = 'last')
        daily_padj_result_db = daily_padj_result_db.reset_index(drop=True)       
        daily_padj_result_db['PRED_RSLT_ID'] = daily_padj_result_db.index

        if len(daily_padj_result_db) == shift_len:
            first_values = daily_padj_result_db.iloc[0]

            first_values['PRED_DATE'] = previous_pred_date
            daily_padj_result_db = daily_padj_result_db.append(first_values)

            first_values['PRED_TARGET_DATE'] = previous_pred_date
            daily_padj_result_db = daily_padj_result_db.append(first_values)

            daily_padj_result_db = daily_padj_result_db.sort_values(['PRED_DATE','PRED_TARGET_DATE', 'UPDATE_DATE'])


        df_padj_ret_daily, col_date, slice_start_date, slice_end_date = timedecay(daily_padj_result_db, shift_len, seq_name, empty_dates, range_num)
        previous_start_date = (pd.to_datetime(slice_start_date) - BDay(1)).strftime('%Y-%m-%d')

        if len(df_padj_ret_daily.columns) > 0:
            df_padj_ret_daily.columns = [col_date]
            df_padj_ret_daily = df_padj_ret_daily[df_padj_ret_daily.index >=previous_start_date]
            df_padj_ret_daily = df_padj_ret_daily[df_padj_ret_daily.index <=slice_end_date]

            # 전값 보정
            org_index = df_padj_ret_daily.index
            df_padj_ret_daily = pd.DataFrame(first_value_adj(df_padj_ret_daily.values, target.loc[:previous_start_date, args.target_name].values))
            df_padj_ret_daily.index = org_index
            df_padj_ret_daily.columns = [seq_name]
            df_padj_ret_daily = df_padj_ret_daily.drop(previous_start_date, axis = 0)
            df_tdcay_adj_ret = pd.concat([df_tdcay_adj_ret,df_padj_ret_daily], axis=1)     
            
            ## 끝값 delta로 치환
            df_tdcay_adj_ret.iloc[-1]=df_tdcay_adj_ret.iloc[-2]+Padj_result_df_last_delta
            ##

        df_tdcay_adj_ret['MODEL_ID'] = 'DLN'+version_date
        df_tdcay_adj_ret['PRED_DATE'] = empty_dates[range_num]
        df_tdcay_adj_ret['PRED_TARGET_POINT'] = 'M+' + str(shift_idx)
        df_tdcay_adj_ret['PRED_TARGET_DATE'] = df_tdcay_adj_ret.index
        df_tdcay_adj_ret['CORRECT_YN'] = 2
        df_tdcay_adj_ret['UPDATE_DATE'] = dt.today()
        df_tdcay_adj_ret = df_tdcay_adj_ret[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN', 'UPDATE_DATE']]

        Padj_Tdecay_Vadj_result_df = pd.concat([Padj_Tdecay_Vadj_result_df, df_tdcay_adj_ret], axis=0)
        Padj_Tdecay_Vadj_result_df = Padj_Tdecay_Vadj_result_df.reset_index(drop=True)

        if Padj_Tdecay_Vadj_result_df.shape[0] != shift_len:
            dlp.logger.info("ERROR : timedecay_daily_result_df's PRED len is wrong")        


        ################################################################################################
        # Dlinear 예측값 보정 + 전값보정
        ################################################################################################

        yesterday_c1_value = daily_padj_result_db[(daily_padj_result_db['PRED_DATE'] == previous_pred_date) & (daily_padj_result_db['PRED_TARGET_DATE'] == previous_pred_date)]['PRED_VAL'].item()
        today_c1_array = Padj_result_df['PRED_VAL'].values
        org_index = Padj_result_df['PRED_TARGET_DATE'].values

        # 전일값과 Combin
        comb_array = np.append(yesterday_c1_value, today_c1_array)
        comb_index = np.append(previous_start_date, org_index)

        # 전값 보정
        # Target을 전 영업일자 까지만 불러와 전값으로 보정해줌
        vadj_rslt_df = pd.DataFrame(first_value_adj(comb_array, target.loc[:previous_start_date, args.target_name].values))
        vadj_rslt_df.index = comb_index
        vadj_rslt_df.columns = [seq_name]
        vadj_rslt_df = vadj_rslt_df.drop(previous_start_date, axis = 0)
        df_pvadj_ret = pd.concat([df_pvadj_ret,vadj_rslt_df], axis=1)     

        # save result
        df_pvadj_ret['MODEL_ID'] = 'DLN'+version_date
        df_pvadj_ret['PRED_DATE'] = empty_dates[range_num]
        df_pvadj_ret['PRED_TARGET_POINT'] = 'M+' + str(shift_idx)
        df_pvadj_ret['PRED_TARGET_DATE'] = df_pvadj_ret.index
        df_pvadj_ret['CORRECT_YN'] = 3
        df_pvadj_ret['UPDATE_DATE'] = dt.today()
        df_pvadj_ret = df_pvadj_ret[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN', 'UPDATE_DATE']]

        PVadj_result_df = pd.concat([PVadj_result_df, df_pvadj_ret], axis=0)
        PVadj_result_df = PVadj_result_df.reset_index(drop=True)

        if PVadj_result_df.shape[0] != shift_len:
            dlp.logger.info("ERROR : PVadj_result_df's PRED len is wrong")



        ## Save the result
        # 결측된 일자의 예측 결과 저장 Path 생성
        SAVE_PATH_MODEL_OPR_PRED_MD = os.path.join(SAVE_PATH_MODEL_OPR_PRED, emp_pred_date, 'SEQ_DLN_ENS' , 'M+' + str(shift_idx))
        os.makedirs(SAVE_PATH_MODEL_OPR_PRED_MD, exist_ok = True)

        ## Save the result
        ## 1) 예측값 보정
        Padj_result_df.to_csv(SAVE_PATH_MODEL_OPR_PRED_MD+'/PRED_FADJ_DLN'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv')
        Padj_result_df_db = Padj_result_df[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN']]
        dbh.save_data(Padj_result_df_db, 'DLN_PRED_RSLT', target_db, cnt=20)      

        ## 2) 예측값 보정 + Timedcay + 전값 보정
        Padj_Tdecay_Vadj_result_df.to_csv(SAVE_PATH_MODEL_OPR_PRED_MD+'/PRED_PVADJ_TMDC_DLN'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv')
        Padj_Tdecay_Vadj_result_df_db = Padj_Tdecay_Vadj_result_df[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN']]
        dbh.save_data(Padj_Tdecay_Vadj_result_df_db, 'DLN_PRED_RSLT', target_db, cnt=20) 

        ## 3) 예측값 보정 + 전값 보정
        PVadj_result_df.to_csv(SAVE_PATH_MODEL_OPR_PRED_MD+'/PRED_PVADJ_DLN'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv')
        PVadj_result_df_db = PVadj_result_df[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN']]
        dbh.save_data(PVadj_result_df_db, 'DLN_PRED_RSLT', target_db, cnt=20)            



    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
    print('{} Complete'.format(Model_type))
    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ \n')                    