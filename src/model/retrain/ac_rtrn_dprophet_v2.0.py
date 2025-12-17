# -*- coding: utf-8 -*-



### Best Parameter 산출로직

'''
PROPHET 모델의 경우 일배치로 모델을 학습하며
분기별로 Best Parameter를 산출하여 모델에 적용한다.
예측의 경우 예측길이(shift_len)에 따라 각각 모델을 학습하여 결과를 저장한다.
'''

'''
#################
0. 기본 환경 설정
0.1 모델 Package Load
#################
'''

# 공통 Package
import os
import torch
import glob
import pandas as pd
import numpy as np
import dlp
import matplotlib.pyplot as plt
import time

import pygam
from pygam import LinearGAM
from sklearn.preprocessing import RobustScaler


from datetime import datetime as dt
from pandas.tseries.offsets import BDay

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats

# Prophet 관련 Package
from prophet import Prophet
from prophet.utilities import regressor_coefficients
from fbprophet.plot import add_changepoints_to_plot

import warnings
warnings.filterwarnings(action='ignore')
import logging
logging.basicConfig(level='INFO')
 
mlogger = logging.getLogger('matplotlib')
mlogger.setLevel(logging.WARNING)

from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss

## 환경변수 추가
import sys
sys.path.append('./src/common')

import ac_preprocess_util as prep
import DBHelper_AC as dbh

        
'''
####################
1. 사용자 정의
1.1 사용자 정의 함수
####################
'''

class dotdict(dict):
    """
    dot.notation access to dictionary attributes
    """
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__
    
def mean_absolute_percentage_error(y_test, y_pred):
    """
    실제값과 예측값 간의 MAPE을 계산한다.
    
    input  : y_test      : 실제값
             y_pred      : 예측값
    return : MAPE 결과값
    """
    return np.mean(np.abs((y_test - y_pred) / y_test)) * 100

def get_weight_dict(shift, exp_con = 10):
    """
    예측길이(shift)에 따른 지수함수 기반 가중치를 산출한다.
    
    input  : shift      : 예측길이 (ex. M+1: 20, M+4: 80)
             exp_con    : 
    return : weight_dict : 시점에 따른 가중치
    """
    exp_constant = exp_con
    weight_dict = {}

    weight_list = []
    for i in range(1,shift+1):
        weight_list.append(1/np.exp(i/10))

    for i in range(0,shift+1):
        weight_list_slice = weight_list[:i]
        weight_list_slice = np.array(weight_list_slice)
        divisor = sum(weight_list_slice)
        wls_div = weight_list_slice/divisor
        weight_dict[i+shift] = wls_div
    return weight_dict

def get_exp_smooth(seqex, weight_dict, shift, seq_name):
    '''
    timedecay를 수행하기 위해 지수 평활법(Exponential smoothing)을 적용한다.

    input  : seqex        : 일별 예측값
             weight_dict  : 시점에 따른 가중치
             shift        : 예측길이 (ex. M+1: 20, M+4: 80)
             seq_name     : timedecay 대상 (ex. 'PRED_VAL')
    return : df_ret      : timedecay 결과 df (pd.DataFrame)
    '''
    pred_date_list = seqex.pred_date.drop_duplicates().tolist()
    pred_target_date_list = seqex.ds_real.drop_duplicates().tolist()

    df_exp_smooth = pd.DataFrame()

    for date in pred_date_list:
        seqex_slice_by_date = seqex[seqex.pred_date == date]
        seqex_slice_by_date= seqex_slice_by_date.loc[:,['ds_real', seq_name]]
        seqex_slice_by_date.set_index('ds_real', inplace = True)
        seqex_slice_by_date = seqex_slice_by_date.T
        seqex_slice_by_date.reset_index(inplace = True, drop = True)
        seqex_slice_by_date.index = [date]
        df_exp_smooth = df_exp_smooth.append(seqex_slice_by_date)

    df_ret = pd.DataFrame()
    for target_date in pred_target_date_list:
        exp_source = df_exp_smooth.loc[:,target_date].dropna()
        source_len = len(exp_source)
        weights = weight_dict[source_len+shift]
        weighted_ts = exp_source  * np.flip(weights, 0)
        exp_val = weighted_ts.sum()
        df_ret = df_ret.append(pd.DataFrame([exp_val], index = [target_date]))
    return df_ret

def get_exp_smooth_sum(df_exp_smooth, weight_dict, shift):
    '''
    전체 합성 timedecay를 수행하기 위해 지수 평활법(Exponential smoothing)을 적용한다.

    input  : df_exp_smooth   : 일별 예측값
             weight_dict     : 시점에 따른 가중치
             shift           : 예측길이 (ex. M+1: 20, M+4: 80)
    return : df_result        : timedecay 결과 df (pd.DataFrame)
    '''
    df_result = pd.DataFrame()
    pred_target_date = df_exp_smooth.columns.tolist()
    for target_date in pred_target_date:
        exp_source = df_exp_smooth.loc[:,target_date].dropna()
        source_len = len(exp_source)
        weights = weight_dict[source_len+shift]
        weighted_ts = exp_source * np.flip(weights, 0)
        exp_val = weighted_ts.sum()
        df_result = df_result.append(pd.DataFrame([exp_val], index = [target_date]))
    return df_result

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
    #input_date_list = list(map(lambda x : x.split('/')[5].split('DONE')[1] , input_file_list))
    input_date_list = list(map(lambda x : x.split('/')[-2].split('DONE')[1] , input_file_list))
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
    if range_num >= shift_len:
        exp_end_date = pred_date_range[range_num]
        exp_start_date = (pd.to_datetime(exp_end_date) - BDay(shift_len)).strftime('%Y-%m-%d')
        slice_start_date = (pd.to_datetime(exp_end_date) + BDay(1)).strftime('%Y-%m-%d')
        slice_end_date = (pd.to_datetime(exp_end_date) + BDay(shift_len)).strftime('%Y-%m-%d')
    else:
        exp_start_date = pred_date_range[0]
        exp_end_date = pred_date_range[range_num]
        slice_start_date = (pd.to_datetime(exp_end_date) + BDay(1)).strftime('%Y-%m-%d')
        slice_end_date = (pd.to_datetime(exp_end_date) + BDay(shift_len)).strftime('%Y-%m-%d')
    col_date = pred_date_range[range_num]
    daily = result[result.pred_date >=exp_start_date]
    daily = daily[daily.pred_date <= exp_end_date]
    df_ret_daily = get_exp_smooth(daily, weight_dict, shift_len, seq_name)
    
    return df_ret_daily, col_date, slice_start_date, slice_end_date

def get_changepoints(target_db, train_str_date, run_date, macd_osc):
    '''
    실행일자 기준 모델의 changepoint 일자 list를 가져온다.

    input  : target_db        : DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)
             train_str_date   : 훈련 데이터 시작일(ex. "2015-01-01")
             run_date         : 모델 실행일자 (ex. "2022-12-15")
             macd_osc         : MACD oscillator
    return : changepoints        : changepoint 일자 list
    '''
    db_target = dbh.select_data('TARGET', target_db, 'DATE', DATE_START=train_str_date, DATE_END=run_date)
    db_target.reset_index(inplace=True)
    macd = db_target[['index', 'DATE', 'MACD_OSC', 'MACD_SIGNAL']]
    macd['diff']=macd.loc[macd.MACD_SIGNAL==1,'index'].diff()
    macd_osc_dt = macd.loc[(macd.MACD_OSC<=-(macd_osc))|(macd.MACD_OSC>=macd_osc),'DATE'].to_list() # MACD OSC 범위를 만족하는 DATE
    changepoints = []
    for i in range(len(macd_osc_dt)):
        front_sort = macd.loc[(macd.DATE<macd_osc_dt[i])&(macd.MACD_SIGNAL)==1].sort_values(by='index', ascending=False).reset_index()
        back_sort = macd.loc[(macd.DATE>macd_osc_dt[i])&(macd.MACD_SIGNAL)==1].sort_values(by='index', ascending=True).reset_index()
        if len(front_sort)==0:
            pass
        elif (front_sort.loc[0,'diff'] == 1) | (front_sort.loc[0,'diff'] == 2):  # MACD SIGNAL이 하루 또는 이틀 연속으로 등장하는 경우 changepoint에서 제외
            pass 
        else:
            changepoints.append(front_sort.loc[0,'DATE'])
        if len(back_sort)==0:
            pass
        elif (back_sort.loc[0,'diff'] == 1) | (back_sort.loc[0,'diff'] == 2):
            pass
        else:
            changepoints.append(back_sort.loc[0,'DATE'])
    changepoints = sorted(list(set(changepoints)))
    
    return changepoints
    
    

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


'''
####################
1.2 Path 설정 및 생성
####################
'''

### 모델 실행일자 설정 및 예측길이 설정
run_date = dt.today().strftime('%Y-%m-%d')
run_date =  sys.argv[1] # 모델 실행일자

target_db = 1 # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계) # hardcoded param 
target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)
load_db = 1 # TARGET 은 항상 운영계에서 load함

shift_len_list = [20, 80] # 예측 길이 List # hardcoded param


### Dataset path 설정
if target_db==1:
    pmo_path = dlp.dataset_paths['PREP']+'/data/'               # datasets : 일별 전처리 input / 환율 target / 분기별 input 변수 선후행 정보
    aml_path = dlp.dataset_paths['AML']
    log_path = dlp.dataset_paths['LOG']
else:
    pmo_path = dlp.dataset_paths['PREP_D']+'/data/'               # datasets : 일별 전처리 input / 환율 target / 분기별 input 변수 선후행 정보
    aml_path = dlp.dataset_paths['AML_D']
    log_path = dlp.dataset_paths['LOG_D']

path_fs = pmo_path+'fs/'                                    # datasets : 분기별 input 변수 선후행 정보
path_prep = pmo_path+'prep/'                                # folder : 일별 전처리 input 상위 폴더
path_lst = [path_prep, path_fs]

### 예측결과 저장 path 생성
# - 분기별 Parameter 성능 지표 (분기) - 'AML' / SAVE_ROOT_MODEL
# - 분기별 Parameter 성능 지표 (분기) - 'LOG'/ SAVE_ROOT_LOG_RTRN

# 분기별 Best Parameter용 
SAVE_ROOT_MODEL = aml_path + '/{}/{}'.format('rtrn', 'Dpro')
SAVE_ROOT_LOG_RTRN = log_path + '/{}/{}'.format('rtrn', 'Dpro')
os.makedirs(SAVE_ROOT_MODEL, exist_ok=True)
os.makedirs(SAVE_ROOT_LOG_RTRN, exist_ok=True)

    
'''
'''
'''''''''''''''''''''''''''''''''''
'''
'''
1.2 사용자 정의 param 
'''
'''
'''''''''''''''''''''''''''''''''''
'''
'''

args = dotdict()
args.train_start_date = '2015-01-01' # hardcoded param 
args.target_name = str('USDKRW') # hardcoded param 

### 분기별 Best Parameter 실험 Pool
param_info_df = pd.DataFrame(columns = ['Parameter_name','Condition','Prior_scale','Changepoints'],
                            data= [['Parameter1', 'Prior scale_0.05', 0.05, None],
                            ['Parameter2', 'Prior scale_0.3', 0.3, None],
                            ['Parameter3', 'Prior scale_0.5', 0.5, None],
                            ['Parameter4', 'Prior scale_0.7', 0.7, None],
                            ['Parameter5', 'MACD_4', 0.05, get_changepoints(load_db, args.train_start_date, run_date, 4)],
                            ['Parameter6', 'MACD_3.5', 0.05, get_changepoints(load_db, args.train_start_date, run_date, 3.5)],
                            ['Parameter7', 'MACD_3', 0.05, get_changepoints(load_db, args.train_start_date, run_date, 3)]])


for shift_len in shift_len_list:

    shift_idx = 1 if shift_len==20 else 4
    
    ## Target import
    db_target = dbh.select_data('TARGET', load_db, 'DATE', DATE_START = args.train_start_date, DATE_END = run_date)
    target = db_target.set_index('DATE')[['USDKRW']]        
    target_shift = target.loc[:, args.target_name].shift(-int(shift_len))

    version_date = prep.get_fs_ver(path_fs, run_date) #예측 수행일 기준 가장 가까운 날의 pearson 버전
    print('run_date :' , run_date)
    print('version_date :', version_date)

    ## get_time_var
    time_var_lst, time_df_scaled = get_time_vars(target, shift_len)
    time_df_scaled = time_df_scaled[time_var_lst]    
    raw_data, data, vars_, idx = variable_shift(path_lst, shift_len, run_date, version_date, target_shift, args.train_start_date)

    data = pd.merge(data, time_df_scaled, left_index = True, right_index = True, how = 'left')
    data = pd.merge(data, target_shift.loc[idx], left_index = True, right_index = True, how = 'left')
    data = data.dropna()
    
    print(f"Drop_na result {data.shape}")

    if shift_len == 20:
        selected_col = []
        for col in [e for e in data.columns if e not in ['USDKRW']+time_var_lst]:   
            if ((round(adfuller(data[col])[1],3) < 0.01) & (round(kpss(data[col])[1], 3) > 0.01)):
                continue
            else:
                selected_col.append(col)
    else:
        selected_col = [e for e in data.columns if e not in ['USDKRW']+time_var_lst]

    data = data[['TREND_TIME','DAYS','USDKRW'] + selected_col].dropna().copy()
    data_first_date = data.index[0]

    ### 모델 Best Parameter 선정을 위한 Validation 기간 설정
    validation_range = 20 ## 1개월
    validation_len = shift_len
    validation_idx = sorted(data.shape[0] - x*validation_len -1 for x in range(validation_range))
    validation_dates = sorted(data.index[x] for x in validation_idx if x > 0)
    perform_df = pd.DataFrame()

    for index_, j in param_info_df.iterrows():

        subset_perform_df =pd.DataFrame(columns = ['CORR','RMSE','MAPE', 'CORR_GOOD_RATE'])
        for valid_date in validation_dates:
            input_df = data.loc[:valid_date].copy()
            test_start_date = input_df.iloc[-shift_len:].index[0]
            seq_end_date = input_df.iloc[-shift_len:].index[-1]
            train_end_date = (pd.to_datetime(test_start_date) - BDay(1)).strftime('%Y-%m-%d')

            if j['Changepoints'] is None:
                changepoint_list = None
            else:
                changepoint_list_macd = [chpoint for chpoint in j['Changepoints']] 
                changepoint_list = time_df_scaled[time_df_scaled['TREND_TIME'].diff(-1) > 0].index.tolist()
                changepoint_list = changepoint_list + changepoint_list_macd
                changepoint_list = sorted(set(changepoint_list))

                ## Change_point lag
                changepoint_list = [(pd.to_datetime(x) -BDay(shift_len)).strftime('%Y-%m-%d') for x in changepoint_list]
                changepoint_list = [x for x in changepoint_list if ((x > data_first_date) & (x <= train_end_date))]     

            print('M'+ str(shift_idx) , valid_date)
            print('train_end_date : ', train_end_date,
                 'test_start_date : ', test_start_date,
                 'seq_end_date : ', seq_end_date) 

            train = input_df.loc[args.train_start_date:train_end_date]   
            test = input_df.loc[test_start_date:seq_end_date]

            train['ds'] = train.index # 모델 fitting시 'ds', 'y' 컬럼명이 무조건 존재해야함
            train = train.rename(columns={args.target_name:"y"})

            test['ds'] = test.index
            test = test.rename(columns={args.target_name:"y"})

            ### MODELING
            np.random.seed(1000)
            m = Prophet(interval_width=0.95 
                        , changepoint_prior_scale = j['Prior_scale']
                        , changepoints = changepoint_list
                        , yearly_seasonality = True
                        , weekly_seasonality = False
                        , daily_seasonality = False
                        , changepoint_range = 1
                       )    #신뢰구간 0.95로 변경(default: 0.8)
            m.add_seasonality(name='monthly', period = 20, fourier_order=10)
            
            for col in time_var_lst + selected_col:
                m.add_regressor(col)

            m.fit(train)
            forecast = m.predict(test.drop(columns='y'))
            forecast['ds_real'] = pd.date_range((pd.to_datetime(seq_end_date) + BDay(1)).strftime('%Y-%m-%d'), periods=len(forecast), freq='b').strftime('%Y-%m-%d')
            forecast['pred_date'] = seq_end_date  #예측 시점일 추가 (traget-1day)
            forecast = forecast[['yhat','ds_real','pred_date']]               

            pred_values = forecast['yhat'].values
            true_values = test['y'].values

            corr = np.corrcoef(true_values, pred_values)[0][1]
            rmse = mean_squared_error(true_values, pred_values) ** 1/2
            mape = mean_absolute_error(true_values, pred_values)
            corr_good_rate = 1 if corr > 0.5 else 0 
            subset_perform_df.loc[valid_date] = np.array([corr,rmse,mape,corr_good_rate])

        print(f"{j[0]}'s done'")
        print(f"------------------------------------------------------------------------\n")
        ## save valid result by param
        mean_subset_perform = subset_perform_df.mean(axis = 0)
        mean_subset_perform['PARAMETER_NAME'] = j[0]
        mean_subset_perform['CONDITION'] = j[1]
        mean_subset_perform['PRED_TARGET_POINT'] = 'M+' + str(shift_idx)

        perform_df = perform_df.append(mean_subset_perform, ignore_index = True)

    # 분기별 Parameter 성능평가지표 저장 Path 생성 - MODEL
    SAVE_PATH_EVAL = os.path.join(SAVE_ROOT_MODEL, 'DPRO'+version_date)
    SAVE_PATH_EVAL_MD = os.path.join(SAVE_PATH_EVAL, 'M+' + str(shift_idx))
    os.makedirs(SAVE_PATH_EVAL, exist_ok = True)
    os.makedirs(SAVE_PATH_EVAL_MD, exist_ok = True)

    perform_df.to_csv(SAVE_PATH_EVAL_MD+'/'+'DPRO'+version_date+'_M+'+str(shift_idx)+'.csv', encoding='cp949')

    # 분기별 Parameter 성능평가지표 저장 Path 생성 - LOG
    SAVE_PATH_LOG_RTRN = os.path.join(SAVE_ROOT_LOG_RTRN, 'DPRO'+version_date)
    SAVE_PATH_LOG_RTRN_MD = os.path.join(SAVE_PATH_LOG_RTRN, 'M+' + str(shift_idx))
    os.makedirs(SAVE_PATH_LOG_RTRN, exist_ok = True)
    os.makedirs(SAVE_PATH_LOG_RTRN_MD, exist_ok = True)

    # 분기별 - Parameter별 성능평가 결과 .csv 저장
    perform_df.to_csv(SAVE_PATH_LOG_RTRN_MD+'/'+'DPRO'+version_date+'_M+'+str(shift_idx)+'.csv', encoding='cp949') 
    raw_data.to_csv(SAVE_PATH_LOG_RTRN_MD+'/INPUT_DPRO'+version_date+'_'+'M+' + str(shift_idx)+'.csv') # 분기별 Best Parameter 탐색 수행시 사용된 Input Data 저장

    # 분기별 - Best Parameter DB 저장 (tb_chvs_l1_pu_ac_model_log_h)
    perform_df.sort_values(by=['CORR_GOOD_RATE', 'CORR', 'MAPE','RMSE'], ascending = [False, False, True, True], inplace=True)
    perform_df.reset_index(drop=True, inplace=True)
    best_param_cond = perform_df.iloc[[0]]['PARAMETER_NAME'][0][-1]

    model_log_df = pd.DataFrame(columns = ['MODEL_ID', 'MODEL_VER', 'PARAM_COMB', 'PRED_TARGET_POINT', 'MODEL_PATH'])
    model_log_df.loc[0,'MODEL_ID'] = 'DPRO'+version_date
    model_log_df.loc[0,'MODEL_VER'] = version_date
    model_log_df.loc[0,'PARAM_COMB'] = best_param_cond
    model_log_df.loc[0,'PRED_TARGET_POINT'] = 'M+'+str(shift_idx)
    model_log_df.loc[0,'MODEL_PATH'] = None
    model_log_df = model_log_df.fillna(0)
    dbh.save_data(model_log_df, 'MODEL_LOG', target_db, cnt=20)    

    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
    print('M+{} Complete'.format(str(shift_idx)))
    dlp.logger.info('M+{} Complete'.format(str(shift_idx)))
    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ \n')      
