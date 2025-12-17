# -*- coding: utf-8 -*-
"""
############################
#   1. 라이브러리 임포트   #
############################
"""

import dlp
import pandas as pd
import numpy as np
from tqdm import tqdm
import time
from tqdm import tqdm
from datetime import datetime as dt
from datetime import timedelta
from dateutil.relativedelta import relativedelta
from pandas.tseries.offsets import BDay 
from pandas.tseries.offsets import MonthEnd, MonthBegin

## 환경변수 추가
import sys
sys.path.append('./src/common')

import ac_preprocess_util as prep
import DBHelper_AC as dbh

# full_month_check

def full_mon_check (accr_df, col):
    
    accr_temp = accr_df.copy()
    accr_df['YM'] = [pd.to_datetime(x).strftime('%Y-%m') for x in accr_df[col]]
    monthly_perform_df = accr_df.groupby('YM').mean().copy().reset_index()
    
    last_day = accr_df[col].iloc[-1]
    last_mon = accr_df['YM'].iloc[-1]
    
    if (pd.to_datetime(last_day) != (pd.to_datetime(last_mon) + relativedelta(months = 1) - BDay(1))):
        monthly_perform_df = monthly_perform_df[monthly_perform_df['YM'] != last_mon]
    
    monthly_perform_df = monthly_perform_df.drop('PRED_RSLT_ID', axis =1 )
    return monthly_perform_df


"""
########################################
#   2. 시스템 경로 및 주요 인자 설정   #
#        >  날짜                       #
#        >  운영계/개발계              #
#        >  DB 경로                    #
########################################
"""

today = dt.now().strftime("%Y-%m-%d")
target_db = 1 # 운영: 1, 개발: 0

today = sys.argv[1]   # 실행일자
target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)

PERFORMANCE_TABLE = dbh.select_data('PERFORMANCE_TABLE', dest=target_db)
PERFORMANCE_MONTHLY_TABLE = dbh.select_data('PERFORMANCE_MONTHLY_TABLE', dest=target_db)

accr_m1_cmb = PERFORMANCE_TABLE[(PERFORMANCE_TABLE.PRED_TARGET_POINT=='M+1')&(PERFORMANCE_TABLE.MODEL_NAME=='DCMB')]
accr_m4_cmb = PERFORMANCE_TABLE[(PERFORMANCE_TABLE.PRED_TARGET_POINT=='M+4')&(PERFORMANCE_TABLE.MODEL_NAME=='DCMB')]

m1_montly_perform = full_mon_check(accr_m1_cmb, 'TARGET_DATE_FROM')
m4_montly_perform = full_mon_check(accr_m4_cmb, 'TARGET_DATE_FROM')

"""
################################
#   3.    미적재 일자 탐색     #
################################
"""
empty_ym_m1 = m1_montly_perform['YM'].unique()
empty_ym_m4 = m4_montly_perform['YM'].unique()

if len(PERFORMANCE_MONTHLY_TABLE) != 0:
    empty_ym_m1 = sorted(set(empty_ym_m1).difference(PERFORMANCE_MONTHLY_TABLE[PERFORMANCE_MONTHLY_TABLE['PRED_TARGET_POINT'] =='M+1']['YM'].unique()))
    empty_ym_m4 = sorted(set(empty_ym_m4).difference(PERFORMANCE_MONTHLY_TABLE[PERFORMANCE_MONTHLY_TABLE['PRED_TARGET_POINT'] =='M+4']['YM'].unique()))

empty_dict = {'M+1' : [empty_ym_m1, m1_montly_perform]
             , 'M+4' : [empty_ym_m4, m4_montly_perform]}

"""
#####################################
#   4.  미적재 일자 성능 적재       #
#####################################
"""
for Model_type in empty_dict:
    empty_ym_lst = empty_dict[Model_type][0]
    for empty_ym in tqdm(empty_ym_lst):
        temp_rslt = pd.DataFrame()
        for i in range(3):
            df_temp = empty_dict[Model_type][1].copy()
            loop_temp = df_temp[df_temp['YM'] == empty_ym].copy()
            if Model_type == 'M+1':
                loop_temp['PRED_MONTH'] = (pd.to_datetime(empty_ym) + relativedelta(months = 2+i)).strftime('%Y-%m')
            elif Model_type == 'M+4':
                loop_temp['PRED_MONTH'] = (pd.to_datetime(empty_ym) + relativedelta(months = 5+i)).strftime('%Y-%m')
            temp_rslt = temp_rslt.append(loop_temp)

        temp_rslt['TREND_SCORE'] = (1+temp_rslt['CORR'])/2
        temp_rslt['ACCR_SCORE'] = 100 - temp_rslt['MAPE']
        temp_rslt['MSE'] = temp_rslt['RMSE']**2
        temp_rslt['PRED_TARGET_POINT'] = Model_type
        
        df_tmp = temp_rslt[["PRED_TARGET_POINT","YM", "MAE", "MSE", "RMSE","CORR", "RMSLE", "MAPE", "DIR","PRED_MONTH", "TREND_SCORE", "ACCR_SCORE"]].copy()
        
        if df_tmp.shape[0] == 0:
            continue
        dbh.save_data(df_tmp, "PERFORMANCE_MONTHLY_TABLE", target_db, 20)
    print(f'{Model_type} DONE \n')
