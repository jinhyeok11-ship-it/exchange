# -*- coding: utf-8 -*-
"""
##########################################################################
#                                                                        #
#                          라이브러리 임포트                             #
#                                                                        #
##########################################################################
"""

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

from tqdm import tqdm
from datetime import datetime
from pandas.tseries.offsets import BDay 
from pandas.tseries.offsets import MonthEnd, MonthBegin

import warnings
warnings.filterwarnings(action='ignore')

## Model import
from sklearn.linear_model import LinearRegression
from sklearn import preprocessing
import shap

## 환경변수 추가
import sys
sys.path.append('./src/common')

import ac_preprocess_util as prep
import DBHelper_AC as dbh

"""
##########################################################################
#                                                                        #
#                          사용자 정의 함수                              #
#                                                                        #
##########################################################################
"""

def make_input_df(df_tuple, date_col):
    
    for idx, df in enumerate(df_tuple):
        temp = df.copy()
        model_name = temp['MODEL_ID'].tolist()[-1][:-10]
        target_point = temp['PRED_TARGET_POINT'].unique()[0].replace('+','').lower()
        temp = temp[['PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL']]
        temp.rename(columns = {'PRED_VAL' : f'{model_name}_{target_point}_rslt'}, inplace = True)
        if idx == 0:
            return_df = temp.copy()
            continue
        else:
            return_df = pd.merge(return_df,temp, on = ['PRED_DATE','PRED_TARGET_DATE'], how = 'inner')

    return return_df



"""
##########################################################################
#                                                                        #
#       {Time Decay?} / {M what?} 에 따른 입력 데이터 차등화               #
#                                                                        #
##########################################################################
"""
def get_empty_dates(tuple_input, ens_rslt, m_what, train_start_date):
    
    input_correct_num = tuple_input[0]['CORRECT_YN'].unique().item()-1
    ens_temp = ens_rslt.copy()
    pred_dates = sorted(set(tuple_input[0]['PRED_DATE']))
    
    if len(ens_temp) == 0:
        return_dates = sorted(x for x in pred_dates if x > train_start_date)
    elif len(ens_temp[(ens_temp['PRED_TARGET_POINT'] == m_what) & (ens_temp['CORRECT_YN'] == input_correct_num)]) == 0:
        return_dates = sorted(x for x in pred_dates if x > train_start_date)
    else:
        ens_dates = ens_temp[(ens_temp.PRED_TARGET_POINT==m_what)&(ens_temp.CORRECT_YN==input_correct_num)].PRED_DATE.unique()
        return_dates = sorted(x for x in pred_dates if x >= train_start_date)
        return_dates = sorted(x for x in return_dates if x not in ens_dates)
        
    return return_dates
  

"""
############################################################################
#                                                                          #
#                          함수 초기 세팅                                  #
#                                                                          #
############################################################################
"""

today =  sys.argv[1] # 모델 실행일자
target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)


if target_db==1:
    path_AML = dlp.dataset_paths['AML'] +'/data/'
    path_PREP = dlp.dataset_paths['PREP'] +'/data/'
    path_LOG = dlp.dataset_paths['LOG']+'/'

    path_prep = '/project/work/08. 모형고도화_최종/fake_path_done/prep/'
    path_fs = '/project/work/08. 모형고도화_최종/fake_fs/'
    aml_path = '/project/work/08. 모형고도화_최종/fake_aml/'
    log_path = '/project/work/08. 모형고도화_최종/fake_log/'
    db_path = '/project/work/08. 모형고도화_최종/db_save/'
    aml_path_rtrn =  aml_path + 'rtrn/'

    ## set path detail
    path_LOG_opr = path_LOG+'opr/'
    path_meta = path_PREP+'meta/'
    path_fs = path_PREP+'fs/'
else:
    path_AML = dlp.dataset_paths['AML_D'] +'/data/'
    path_PREP = dlp.dataset_paths['PREP_D'] +'/data/'
    path_LOG = dlp.dataset_paths['LOG_D']+'/'

    path_prep = '/project/work/08. 모형고도화_최종/fake_path_done/prep/'
    path_fs = '/project/work/08. 모형고도화_최종/fake_fs/'
    aml_path = '/project/work/08. 모형고도화_최종/fake_aml/'
    log_path = '/project/work/08. 모형고도화_최종/fake_log/'
    db_path = '/project/work/08. 모형고도화_최종/db_save/'
    aml_path_rtrn =  aml_path + 'rtrn/'

    ## set path detail
    path_LOG_opr = path_LOG+'opr/'
    path_meta = path_PREP+'meta/'
    path_fs = path_PREP+'fs/'    


# save root path by run_date
path_log_run_date = '{}{}/'.format(path_LOG_opr, today)
os.makedirs(path_log_run_date, exist_ok=True)

## hardcoed set
train_start_date = '2020-03-01'
target_name = 'USDKRW'

SEED = 1000 # for reproducibility

"""
###################
# 데이터셋 불러오기
###################
"""

# 데이터 불러오기
dpro = dbh.select_data('DPRO_PRED_RSLT', dest = target_db)
dln = dbh.select_data('DLN_PRED_RSLT', dest = target_db)
DENS_PRED_RSLT = dbh.select_data('DENS_PRED_RSLT', dest=target_db)

correct_yn_lst = [1,2,3]
shift_len_lst = [20,80]

result_dict = {}
result_df = pd.DataFrame()

for correct_yn in correct_yn_lst:
    time_decay = correct_yn-1

    if time_decay == 1:
        string = "TD"
    elif time_decay == 2:
        string = 'TD_2'
    else:
        string = 'NTD'

    MDL_M1 = dln[(dln.CORRECT_YN==correct_yn)&(dln.PRED_TARGET_POINT=='M+1')].sort_values('UPDATE_DATE').drop_duplicates(['PRED_DATE', 'PRED_TARGET_DATE'], keep='last').sort_values(['PRED_DATE', 'PRED_TARGET_DATE'])
    MDL_M4 = dln[(dln.CORRECT_YN==correct_yn)&(dln.PRED_TARGET_POINT=='M+4')].sort_values('UPDATE_DATE').drop_duplicates(['PRED_DATE', 'PRED_TARGET_DATE'], keep='last').sort_values(['PRED_DATE', 'PRED_TARGET_DATE'])
    Pro_M1 = dpro[(dpro.CORRECT_YN==correct_yn)&(dpro.PRED_TARGET_POINT=='M+1')].sort_values('UPDATE_DATE').drop_duplicates(['PRED_DATE', 'PRED_TARGET_DATE'], keep='last').sort_values(['PRED_DATE', 'PRED_TARGET_DATE'])
    Pro_M4 = dpro[(dpro.CORRECT_YN==correct_yn)&(dpro.PRED_TARGET_POINT=='M+4')].sort_values('UPDATE_DATE').drop_duplicates(['PRED_DATE', 'PRED_TARGET_DATE'], keep='last').sort_values(['PRED_DATE', 'PRED_TARGET_DATE'])

    for shift_len in shift_len_lst:

        model_type = 'M+1' if shift_len == 20 else 'M+4'
        m_string = 'M1' if model_type == 'M+1' else 'M4'

        date_cols = ['PRED_DATE', 'PRED_TARGET_DATE']
        df_tuple = (MDL_M1,MDL_M4,Pro_M1,Pro_M4) if shift_len == 20 else (MDL_M4,Pro_M4)
        df_input = make_input_df(df_tuple, date_cols)
        date_list_get = get_empty_dates(df_tuple, DENS_PRED_RSLT, model_type, train_start_date)
        
        ## import target
        target_temp = dbh.select_data('TARGET', 1)
        target_temp.set_index('DATE',inplace = True)
        target_temp = pd.DataFrame(target_temp.loc[:,'USDKRW'])
        if len(date_list_get) == 0:
            continue
        else:
            for empty_date in tqdm(date_list_get):
                target_temp_sliced = target_temp.loc[:empty_date].iloc[:-1]
                df_input_loop = df_input[df_input['PRED_DATE'] <= empty_date].copy()
                df_input_loop = pd.merge(df_input_loop.reset_index(), target_temp_sliced, left_on = 'PRED_TARGET_DATE', right_on = 'DATE', how = 'left')
                df_input_loop = df_input_loop.drop('index',axis = 1)
                pred_dates_len = len(df_input_loop['PRED_DATE'].unique())

                train_set = df_input_loop.set_index('PRED_DATE')[:(pd.to_datetime(empty_date) - BDay(1)).strftime('%Y-%m-%d')].dropna().reset_index(drop=True).copy()
                test_set = df_input_loop.set_index('PRED_DATE').loc[empty_date].reset_index(drop=True).copy()

                lin_model = LinearRegression(fit_intercept = True)  
                lin_model.fit(train_set.drop(['USDKRW', 'PRED_TARGET_DATE'],axis = 1), train_set[['USDKRW']])
                Y_pred_lin = lin_model.predict(test_set.drop(['USDKRW', 'PRED_TARGET_DATE'],axis = 1)).reshape(-1)  

                weight_df = pd.DataFrame(columns = [x for x in test_set.columns if 'rslt' in x])
                weight_df.loc[0,:] = lin_model.coef_[0]

                df_daily = pd.DataFrame()
                df_daily['PRED_VAL'] = Y_pred_lin
                df_daily['PRED_TARGET_DATE'] = test_set['PRED_TARGET_DATE'].values
                df_daily['PRED_DATE'] = empty_date
                df_daily['MODEL_ID'] = f"ENS_{m_string}_{string}_{today.replace('-','')[2:]}"
                df_daily['PRED_TARGET_POINT'] = model_type
                df_daily['CORRECT_YN'] = time_decay            
                df_daily['DPRO_COEF'] = weight_df[[x for x in weight_df.columns if 'DPRO' in x]].values.sum()
                df_daily['DLN_COEF'] = weight_df[[x for x in weight_df.columns if 'DLN' in x]].values.sum()
                result_df = result_df.append(df_daily)            
                ## save input ans result
                path_log_empty_date = os.path.join(path_log_run_date, empty_date, 'ens')
                os.makedirs(path_log_empty_date, exist_ok=True)
                df_daily.to_csv(path_log_empty_date + '/pred_rslt_{}_{}.csv'.format(string, model_type))
                train_set.to_csv(path_log_empty_date + '/train_{}_{}.csv'.format(string, model_type))
                test_set.to_csv(path_log_empty_date + '/test_{}_{}.csv'.format(string, model_type))

## DB SAVE
if len(result_df) == 0:
    dlp.logger.info("There is No Ensemble DataFrame!!!")
    print("There is No Ensemble DataFrame!!!")
else:  
    result_db = result_df[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE','PRED_TARGET_DATE', 'PRED_VAL', 'DPRO_COEF', 'DLN_COEF', 'CORRECT_YN']].copy()
    dbh.save_data(result_db, "DENS_PRED_RSLT", dest=target_db)