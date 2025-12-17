# -*- coding: utf-8 -*-
import os
import glob
import pandas as pd
import numpy as np
import dlp
import matplotlib.pyplot as plt
import time
import random

from datetime import datetime as dt
from pandas.tseries.offsets import BDay 

# performance cal
from sklearn.metrics import mean_squared_log_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# for bootstrap
from scipy import stats
from scipy.stats import dirichlet

# Prophet 관련 Package
from prophet import Prophet
from prophet.utilities import regressor_coefficients
from fbprophet.plot import add_changepoints_to_plot

# Feature engineering
from pandas.tseries.offsets import MonthEnd, MonthBegin
from pygam import LinearGAM
import pygam
from sklearn.preprocessing import RobustScaler
import warnings
from pandas.core.common import SettingWithCopyWarning
warnings.filterwarnings(action='ignore')
warnings.filterwarnings("ignore", category=SettingWithCopyWarning)

import logging
logging.basicConfig(level='INFO')
logging.basicConfig(level=logging.ERROR)
logging.getLogger('fbprophet').setLevel(logging.ERROR) 
logging.getLogger('matplotlib').setLevel(logging.WARNING)


from tqdm import tqdm
import shap
import xgboost as xgb
from xgboost import XGBRegressor
from bayes_opt import BayesianOptimization

from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss


## 환경변수 추가
import sys
sys.path.append('./src/common')

import ac_preprocess_util as prep
import DBHelper_AC as dbh


'''
################################################################
0.1 함수 정의
################################################################
'''


class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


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

def get_bp_ver(target_db, shift_idx, pred_date):
    '''
    실행일자 기준 모델의 Best parameter version 일자를 가져온다.

    input  : target_db         : DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)
             shift_idx         : 예측길이 index (ex. M+1: 1, M+4: 4)
             pred_date         : 모델 실행일자 (ex. "2022-12-15")
    return : ret         : Best parameter version 일자 str
    '''
    db = dbh.select_data('MODEL_LOG', target_db, PRED_TARGET_POINT='M+'+str(shift_idx))
    fs_list = db.loc[db.MODEL_ID.str.contains('DPRO'), 'MODEL_VER'].to_list()
    if pred_date not in fs_list:
        fs_list.append(pred_date)
        fs_list.sort()
        idx = fs_list.index(pred_date) - 1
    else:
        idx = fs_list.index(pred_date)
    ret = fs_list[idx]
    return ret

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


## Set seed
def set_seed(seed: int = 1000) -> None:
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Random seed set as {seed}")

def gam_chat(df_m1, n_splines = 100, ci = 0.99):

    X = np.array([i for i in range(len(df_m1.index))]).reshape(-1,1)
    gam = LinearGAM(pygam.s(0, spline_order=3, n_splines = n_splines))
    gam.gridsearch(X, df_m1.values)

    y_hat = gam.predict(X)
    y_hat_lower, y_hat_upper = gam.prediction_intervals(X, width=ci).T
    
    y_hat_upper_series = pd.Series(y_hat_upper, index=df_m1.index)
    y_hat_lower_series = pd.Series(y_hat_lower, index=df_m1.index)
    
    df_m1_copy = df_m1.copy()
    df_m1_copy.loc[df_m1_copy < y_hat_lower_series] = y_hat_lower_series[df_m1_copy < y_hat_lower_series]
    df_m1_copy.loc[df_m1_copy > y_hat_upper_series] = y_hat_upper_series[df_m1_copy > y_hat_upper_series]
    
    return pd.DataFrame(df_m1_copy)




'''
###################################################
1.2 사용자 정의 param 
###################################################
'''
### 모델 실행일자 설정 및 예측길이 설정

run_date = dt.today().strftime('%Y-%m-%d')
run_date =  sys.argv[1] # 모델 실행일자

# target_db = 1 # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계) # hardcoded param 
target_db = int(sys.argv[2]) # # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)


if target_db==1:
    ### Dataset path 설정
    pmo_path = dlp.dataset_paths['PREP']+'/data/'               # datasets : 일별 전처리 input / 환율 target / 분기별 input 변수 선후행 정보
    path_fs = pmo_path+'fs/'                                    # datasets : 분기별 input 변수 선후행 정보
    path_prep = pmo_path+'prep/'                                # folder : 일별 전처리 input 상위 폴더
    path_lst = [path_prep, path_fs]

    ## 
    aml_path = dlp.dataset_paths['AML']
    log_path = dlp.dataset_paths['LOG']

    ### 일별 예측결과 저장 path 생성
    SAVE_PATH_MODEL_OPR = aml_path + '/{}'.format('opr') # hardcoded
    os.makedirs(SAVE_PATH_MODEL_OPR, exist_ok = True)
else:
    ### Dataset path 설정
    pmo_path = dlp.dataset_paths['PREP_D']+'/data/'               # datasets : 일별 전처리 input / 환율 target / 분기별 input 변수 선후행 정보
    path_fs = pmo_path+'fs/'                                    # datasets : 분기별 input 변수 선후행 정보
    path_prep = pmo_path+'prep/'                                # folder : 일별 전처리 input 상위 폴더
    path_lst = [path_prep, path_fs]

    ## 
    aml_path = dlp.dataset_paths['AML_D']
    log_path = dlp.dataset_paths['LOG_D']

    ### 일별 예측결과 저장 path 생성
    SAVE_PATH_MODEL_OPR = aml_path + '/{}'.format('opr') # hardcoded
    os.makedirs(SAVE_PATH_MODEL_OPR, exist_ok = True)


shift_len_list = [20, 80] # 예측 길이 List # hardcoded param 

args = dotdict()
args.train_start_date = '2015-01-01' # hardcoded param 
args.target_name = str('USDKRW') # hardcoded param 

### 분기별 Best Parameter 실험 Pool
param_info_df = pd.DataFrame(columns = ['Parameter_name','Condition','Prior_scale','Changepoints'],
                            data= [['Parameter1', 'Prior scale_0.05', 0.05, None],
                            ['Parameter2', 'Prior scale_0.3', 0.3, None],
                            ['Parameter3', 'Prior scale_0.5', 0.5, None],
                            ['Parameter4', 'Prior scale_0.7', 0.7, None],
                            ['Parameter5', 'MACD_4', 0.05, get_changepoints(target_db, args.train_start_date, run_date, 4)],
                            ['Parameter6', 'MACD_3.5', 0.05, get_changepoints(target_db, args.train_start_date, run_date, 3.5)],
                            ['Parameter7', 'MACD_3', 0.05, get_changepoints(target_db, args.train_start_date, run_date, 3)],      

                                  ])

'''
###################################################
2. Prophet 일별 예측 수행
###################################################
'''
empty_dates_m1 = prep.check_empty_dates('DPRO_PRED_RSLT', run_date, 'M+1', 1, target_db, 20)
empty_dates_m4 = prep.check_empty_dates('DPRO_PRED_RSLT', run_date, 'M+4', 1, target_db, 20)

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
    
    for emp_pred_date in empty_dates:
                
        print('emp_pred_date : ' , emp_pred_date)
        print('model_nm : M +', shift_idx)
        
        version_date = prep.get_fs_ver(path_fs, emp_pred_date) #예측 수행일 기준 가장 가까운 날의 pearson 버전 
        target_end_date = (pd.to_datetime(emp_pred_date) - BDay(1)).strftime('%Y-%m-%d')

        # set_seed
        seed = 1000
        set_seed(seed)

        # Best Parameter
        bp_version_date = get_bp_ver(target_db, shift_idx, emp_pred_date) # 예측 수행일 기준 가장 가까운 버전의 Best parameter version_date
        pram_best_info = dbh.select_data('MODEL_LOG', target_db, MODEL_ID = 'DPRO'+str(bp_version_date), PRED_TARGET_POINT = 'M+'+str(shift_idx))
        
        best_param_idx = pram_best_info['PARAM_COMB'][0] -1
        best_prior_sc = param_info_df.iloc[best_param_idx]['Prior_scale']
        best_chgpt = param_info_df.iloc[best_param_idx]['Changepoints']

        # 동행성 예측
        db_target = dbh.select_data('TARGET', 1, 'DATE', DATE_START=args.train_start_date, DATE_END=target_end_date)
        target = db_target.set_index('DATE')[['USDKRW']]
        target_shift = target.loc[:, args.target_name].shift(-int(shift_len))
        
        ## get_time_var
        time_var_lst, time_df_scaled = prep.get_time_vars(target, shift_len)
        time_df_scaled = time_df_scaled[time_var_lst]

        #raw_data, data, vars_, idx = variable_shift(pmo_path, shift_len, emp_pred_date, version_date, target_shift, args.train_start_date)
        raw_data, data, vars_, idx = variable_shift(path_lst, shift_len, emp_pred_date, version_date, target_shift, args.train_start_date)

        data = pd.merge(data, time_df_scaled, left_index = True, right_index = True, how = 'left')
        data = pd.merge(data, target_shift.loc[idx], left_index = True, right_index = True, how = 'left')
        
        train_end_date = (pd.to_datetime(emp_pred_date) - BDay(shift_len+1)).strftime('%Y-%m-%d')
        test_start_date = (pd.to_datetime(train_end_date) + BDay(1)).strftime('%Y-%m-%d')
        seq_end_date = (pd.to_datetime(test_start_date) + BDay(shift_len)).strftime('%Y-%m-%d')

        
        ##### Change_point slice and lag
        if best_chgpt is None:
            changepoint_list = None
        else:
            changepoint_list_macd = [chpoint for chpoint in best_chgpt  if ((best_chgpt is not None) & (train_end_date >= chpoint))]
            changepoint_list = time_df_scaled[time_df_scaled['TREND_TIME'].diff(-1) > 0].index.tolist()
            changepoint_list = changepoint_list + changepoint_list_macd
            changepoint_list = sorted(set(changepoint_list))
            
            ## Change_point lag 
            changepoint_list = [(pd.to_datetime(x) -BDay(shift_len)).strftime('%Y-%m-%d') for x in changepoint_list]
            changepoint_list = [x for x in changepoint_list if x > data.index[0]]
            
            
        # 모델별 결과 저장을 위한 Path 생성
        ## 결측된 일자의 예측 결과 저장 Path 생성
        
        SAVE_PATH_MODEL_OPR_PRED_MD = os.path.join(SAVE_PATH_MODEL_OPR_PRED, emp_pred_date, 'Dpro' , 'M+' + str(shift_idx))
        SAVE_PATH_MODEL_OPR_COEF = os.path.join(SAVE_PATH_MODEL_OPR_PRED_MD, 'COEF')
        SAVE_PATH_MODEL_OPR_PLOT = os.path.join(SAVE_PATH_MODEL_OPR_PRED_MD, 'PLOT')
        
        os.makedirs(SAVE_PATH_MODEL_OPR_PRED_MD, exist_ok = True)
        os.makedirs(SAVE_PATH_MODEL_OPR_COEF, exist_ok = True)
        os.makedirs(SAVE_PATH_MODEL_OPR_PLOT, exist_ok = True)
        


        ####################################################
        ## M+1 / M+4 예측 수행
        ####################################################
        
        if shift_len == 20:
            #############################
            ## data preprocessing for m1
            #############################
            
            ## anomy remove
            data_new_m1 = data.copy()
            data_trend = data_new_m1.copy()
            data_remainder = data_new_m1.copy()

            ## classificate stationary_cols
            stationary_cols = []
            non_stationary_cols = []
            for col in [e for e in data_new_m1.columns if e not in ['USDKRW']+time_var_lst]:   
                if ((round(adfuller(data_new_m1[col])[1],3) < 0.01)& (round(kpss(data_new_m1[col])[1], 3) > 0.01)):
                    stationary_cols.append(col)
                else:
                    non_stationary_cols.append(col)

            decompose_target = data_new_m1[['USDKRW']].dropna().copy()
            decompose_target.index = pd.to_datetime(decompose_target.index)

            ## trend transform
            stl_model = STL(decompose_target,robust = True).fit()
            data_trend.loc[stl_model.trend.index.strftime('%Y-%m-%d'), 'USDKRW'] = stl_model.trend.values
            data_remainder.loc[stl_model.trend.index.strftime('%Y-%m-%d'), 'USDKRW'] = (stl_model.resid + stl_model.seasonal).values

            ## split trend and remainder
            data_trend.index = pd.to_datetime(data_trend.index)
            data_remainder.index = pd.to_datetime(data_remainder.index)        

            for col in non_stationary_cols:   
                loop_stl_model = STL(data_trend[[col]], period = shift_len, seasonal = shift_len+1, trend = shift_len+1, robust = True).fit()

                ## Trend
                data_trend.loc[loop_stl_model.trend.index, col] = loop_stl_model.trend.values
                data_trend = data_trend.rename(columns  = {col : col + '%trend'})
                data_trend[col+ '%trend'] = prep.gaussian_replace(data_trend, col+ '%trend',replace_na =True, apply_diff = False)
                data_trend[col+ '%trend'] = prep.gaussian_replace(data_trend, col+ '%trend',replace_na =True, apply_diff = True)

                ## Remainder
                data_remainder.loc[loop_stl_model.trend.index, col] = (loop_stl_model.resid + loop_stl_model.seasonal).values
                data_remainder = data_remainder.rename(columns  = {col : col + '%remainder'})

                del loop_stl_model

            data_remainder.index = (data_remainder.index).strftime('%Y-%m-%d')
            data_trend.index = (data_trend.index).strftime('%Y-%m-%d')
            data_trend = data_trend.drop(stationary_cols, axis =1)

        
            #############################
            ## m1 predict
            #############################  
            
            ##### Trend pred
            train = data_trend.loc[args.train_start_date:train_end_date,:].copy()
            test = data_trend.loc[:seq_end_date,:].copy()

            train.loc[:, 'ds'] = pd.to_datetime(train.index)     # 모델 fitting시 'ds', 'y' 컬럼명이 무조건 존재해야함
            train = train.rename(columns={args.target_name:"y"})

            test.loc[:, 'ds'] = pd.to_datetime(test.index)   # Add this line
            test = test.rename(columns={args.target_name:"y"})

            ## trend pred
            set_seed(seed)
            m = Prophet(interval_width=0.95
                        , changepoints = changepoint_list
                        , changepoint_prior_scale = best_prior_sc
                        , yearly_seasonality = True
                        , weekly_seasonality = False
                        , daily_seasonality = False
                        , changepoint_range = 1
                       ) #신뢰구간 0.95로 변경(default: 0.8)
            
            m.add_seasonality(name='monthly', period = 20, fourier_order=10)
            
            for col in data_trend.drop('USDKRW',axis=1).columns.tolist():       # y로만 모델링
                m.add_regressor(col)   # y로만 모델링
            m.fit(train)
            forecast_rslt = m.predict(test.drop(columns='y')).iloc[-shift_len:].reset_index(drop=True)
            forecast_rslt['ds_real'] = pd.date_range(seq_end_date, periods = shift_len, freq='b').strftime('%Y-%m-%d')
            forecast_rslt['pred_date'] = seq_end_date  # 예측 시점일 추가 (traget-1day)
            forecast_rslt = forecast_rslt[['ds_real','pred_date','yhat','yhat_lower','yhat_upper']]      

            ##### remainder pred
            train_xgb = data_remainder.loc[args.train_start_date:train_end_date,:].copy()
            test_xgb = data_remainder.loc[test_start_date:seq_end_date,:].copy()
            dtrain = xgb.DMatrix(data=train_xgb.drop('USDKRW', axis = 1), label=train_xgb[['USDKRW']])
            
            #### function for bayesian optim
            def xgb_evaluate(learning_rate,max_depth,reg_lambda,reg_alpha,gamma,min_child_weight):
                params = {'learning_rate' : learning_rate,
                          'max_depth' : int(max_depth),
                          'reg_lambda' : reg_lambda,
                          'reg_alpha' : reg_alpha,
                          'gamma' : gamma,
                          'min_child_weight' : min_child_weight,
                          'eval_metric' : 'rmse',
                          'objective':'reg:squarederror'}

                # Used around 1000 boosting rounds in the full model
                cv_result = xgb.cv(params, dtrain, num_boost_round=100, nfold=3,)    

                return -1*cv_result['test-rmse-mean'].iloc[-1]

            xgb_boptim = BayesianOptimization(xgb_evaluate, {'learning_rate' : (0.01, 0.3),
                                                             'max_depth' : (3, 10),
                                                             'reg_lambda' : (0, 1),                            
                                                             'reg_alpha' : (0, 1),      
                                                             'gamma' : (0,1),
                                                             'min_child_weight' : (2,10)}, random_state = 1000, allow_duplicate_points=True)
            ## save optim result
            xgb_boptim.maximize(n_iter = 40)
            xgb_params = xgb_boptim.max['params']
            xgb_params['max_depth'] = int(xgb_params['max_depth'])
            
            ## XGB Regressor
            xgb_reg = XGBRegressor(**xgb_params).fit(train_xgb.drop('USDKRW', axis = 1),train_xgb[['USDKRW']])
            remainder_forecast = xgb_reg.predict(test_xgb.drop('USDKRW', axis = 1))
            forecast_rslt['yhat'] = forecast_rslt['yhat'] + remainder_forecast
            common_rslt = forecast_rslt[['ds_real', 'pred_date', 'yhat']].copy()

        elif shift_len == 80:
            
            #############################
            ## data preprocessing for m4
            #############################     
            ##### Anomy replace and apply gam
            data_new_m4 = data.copy()
            splines_size_error =[]

            for col in [e for e in data_new_m4.columns if e not in ['y','ds','USDKRW'] + time_var_lst]:        

                ## apply GAM smooth
                try :
                    data_new_m4[col] = gam_chat(data_new_m4[col], ci = 0.95, n_splines = 100) 
                except:
                    data_new_m4[col] = gam_chat(data_new_m4[col], ci = 0.95, n_splines = 50) 
                    splines_size_error.append(col)            

            # M+4 Start
            for col in [e for e in data_new_m4.columns if e not in ['y','ds','USDKRW'] + time_var_lst]:    
                data_new_m4[col] = data_new_m4[col] - data_new_m4[col][-1] # X Dpro

            data_new_y = data['USDKRW']
            last_y = data_new_y.dropna()[-1]
            data_new_y = data_new_y - last_y
            data_new_m4['USDKRW'] = data_new_y

            #############################
            ## m4 predict
            #############################
            train = data_new_m4.loc[args.train_start_date:train_end_date]  
            test = data_new_m4.loc[test_start_date:seq_end_date]

            train['ds'] = train.index     # 모델 fitting시 'ds', 'y' 컬럼명이 무조건 존재해야함
            train = train.rename(columns={args.target_name:"y"})

            test['ds'] = test.index
            test = test.rename(columns={args.target_name:"y"})

            print('best_param_index : ', best_param_idx)
            print('best_prior_sc : ' , best_prior_sc)
            print('changepoint_list : ', changepoint_list)

            ### MODELING
            set_seed(seed)
            m = Prophet(interval_width=0.95
                        , changepoints = changepoint_list
                        , changepoint_prior_scale = best_prior_sc
                        , yearly_seasonality = True
                        , weekly_seasonality = False
                        , daily_seasonality = False
                        , changepoint_range = 1
                       ) #신뢰구간 0.95로 변경(default: 0.8)
            m.add_seasonality(name='monthly', period = 20, fourier_order=10)
            for col in time_var_lst + list(vars_) :       # y로만 모델링
                m.add_regressor(col)   # y로만 모델링
                
            m.fit(train)
            forecast_rslt = m.predict(test.drop(columns='y'))
            forecast_rslt['ds_real'] = pd.date_range(seq_end_date, periods=len(forecast_rslt), freq='b').strftime('%Y-%m-%d')
            forecast_rslt['pred_date'] = seq_end_date  # 예측 시점일 추가 (traget-1day)
            forecast_rslt['yhat'] = forecast_rslt['yhat'] + last_y 
            common_rslt = forecast_rslt[['ds_real', 'pred_date', 'yhat']].copy()

        else:
            dlp.logger.info('ERROR : Shift len is wrong')
            print('shift_len ERROR')
            
        common_rslt = common_rslt.rename(columns = {'yhat':'PRED_VAL', 'ds_real':'PRED_TARGET_DATE', 'pred_date':'PRED_DATE'})
        common_rslt['MODEL_ID'] =  'DPRO' + version_date
        common_rslt['PRED_TARGET_POINT'] = Model_type
        common_rslt['CORRECT_YN'] = 0  # daily 예측 - 0 / timedecay 예측 - 1
        common_rslt['UPDATE_DATE'] = dt.today().strftime('%Y-%m-%d-%H:%M:%S')

        daily_result = common_rslt[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN', 'UPDATE_DATE']]
        ############################
        # Coef 및 Change_point 저장
        ############################
        

        ##### Sequence coefficient 저장
        coeff_df = regressor_coefficients(m)
        coeff_df['train_str_dt'] = args.train_start_date
        coeff_df['train_end_dt'] = train_end_date
        coeff_df.to_csv(SAVE_PATH_MODEL_OPR_COEF+'/COEF_DPRO_'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv')
        
        ##### Changepoint plot 저장
        forecast_train = m.predict(train.drop(columns='y'))
        fig = m.plot(forecast_train)
        if changepoint_list is None:
            threshold_value = 0.01
        else:
            threshold_value = 0
        add_changepoints_to_plot(fig.gca(), m, forecast_train, threshold = threshold_value, trend=True)
        plt.savefig(SAVE_PATH_MODEL_OPR_PLOT+'/CHP_DPRO'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.png')
        plt.grid()
        plt.close(fig)      
        

        ################################
        # 예측 값 및 Input데이터 등 저장
        ################################  
        ##### Daily Prophet 결과값 .csv 저장
        raw_data.to_csv(SAVE_PATH_MODEL_OPR_PRED_MD+'/INPUT_RAW_DPRO'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv') # 일별 예측 수행시 사용된 Raw Data 저장
        if shift_len == 20:
            data_new_m1.to_csv(SAVE_PATH_MODEL_OPR_PRED_MD+'/INPUT_PRE_DPRO'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv') # 일별 예측 수행시 사용된 Input Data 저장
        else:
            data_new_m4.to_csv(SAVE_PATH_MODEL_OPR_PRED_MD+'/INPUT_PRE_DPRO'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv') # 일별 예측 수행시 사용된 Input Data 저장
            
        daily_result.to_csv(SAVE_PATH_MODEL_OPR_PRED_MD+'/PRED_DAILY_DPRO'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv')
        
        # Daily Prophet 결과값 DB 저장 (CORRECT_YN = 0)
        daily_result_df_db = daily_result[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN']]
        dbh.save_data(daily_result_df_db, 'DPRO_PRED_RSLT', target_db, cnt=20)
        
        if daily_result_df_db.shape[0] != shift_len:
            dlp.logger.info("ERROR : Prophet result's len is wrong")  

    ################################################################################################
    # Prophet 일별 예측 수행 - Timedecay 및 첫값보정
    ################################################################################################
    
    empty_dates = empty_dates_m1 if shift_len==20 else empty_dates_m4
    for range_num, emp_pred_date in enumerate(empty_dates) :

        version_date = prep.get_fs_ver(path_fs, emp_pred_date) #예측 수행일 기준 가장 가까운 날의 pearson 버전 
        print('fs version_date : ', version_date)        
        
        print('emp_pred_date : ' , emp_pred_date)
        print('range_num :', range_num)
        print('model_nm : M+', shift_idx)

        
        ## CORRECT_YN = '0' import
        daily_result_db = dbh.select_data('DPRO_PRED_RSLT', target_db, between_field_nm = 'PRED_DATE', DATE_START=args.train_start_date, DATE_END=emp_pred_date, PRED_TARGET_POINT='M+'+str(shift_idx), CORRECT_YN='0')
        daily_result_db = daily_result_db.sort_values(['PRED_DATE','PRED_TARGET_DATE', 'UPDATE_DATE'])
        daily_result_db = daily_result_db.drop_duplicates(['PRED_DATE','PRED_TARGET_DATE'], keep = 'last')
        
        
        ## CORRECT_YN = '1' import
        previous_pred_date = (pd.to_datetime(emp_pred_date) - BDay(1)).strftime('%Y-%m-%d')
        daily_padj_result_db = dbh.select_data('DPRO_PRED_RSLT', target_db, between_field_nm = 'PRED_DATE', DATE_START=args.train_start_date, DATE_END=previous_pred_date, PRED_TARGET_POINT='M+'+str(shift_idx), CORRECT_YN='1')
        
        if len(daily_padj_result_db) ==0:
            daily_padj_result_db = daily_result_db.copy()
            daily_padj_result_db = daily_padj_result_db.drop(daily_padj_result_db.index, axis = 0)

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
        df_padj_ret['MODEL_ID'] = 'DPRO'+version_date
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


        df_tdcay_adj_ret['MODEL_ID'] = 'DPRO'+version_date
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
        df_pvadj_ret['MODEL_ID'] = 'DPRO'+version_date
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
        SAVE_PATH_MODEL_OPR_PRED_MD = os.path.join(SAVE_PATH_MODEL_OPR_PRED, emp_pred_date, 'Dpro' , 'M+' + str(shift_idx))
        if not os.path.exists(SAVE_PATH_MODEL_OPR_PRED_MD):
            os.makedirs(SAVE_PATH_MODEL_OPR_PRED_MD)
            
        
        ## Save the result
        
        ## 1) 예측값 보정
        Padj_result_df.to_csv(SAVE_PATH_MODEL_OPR_PRED_MD+'/PRED_FADJ_DPRO'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv')
        Padj_result_df_db = Padj_result_df[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN']]
        dbh.save_data(Padj_result_df_db, 'DPRO_PRED_RSLT', target_db, cnt=20)      
    
    
        ## 2) 예측값 보정 + Timedcay + 전값 보정
        Padj_Tdecay_Vadj_result_df.to_csv(SAVE_PATH_MODEL_OPR_PRED_MD+'/PRED_PVADJ_TMDC_DPRO'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv')
        Padj_Tdecay_Vadj_result_df_db = Padj_Tdecay_Vadj_result_df[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN']]
        dbh.save_data(Padj_Tdecay_Vadj_result_df_db, 'DPRO_PRED_RSLT', target_db, cnt=20) 
        
        ## 3) 예측값 보정 + 전값 보정
        PVadj_result_df.to_csv(SAVE_PATH_MODEL_OPR_PRED_MD+'/PRED_PVADJ_DPRO'+emp_pred_date+'_'+'M+' + str(shift_idx)+'.csv')
        PVadj_result_df_db = PVadj_result_df[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN']]
        dbh.save_data(PVadj_result_df_db, 'DPRO_PRED_RSLT', target_db, cnt=20)            

    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
    print('{} Complete'.format(Model_type))
    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ \n')        