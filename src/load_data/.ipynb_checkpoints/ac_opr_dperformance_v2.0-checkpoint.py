# -*- coding: utf-8 -*-
"""
############################
#   1. 라이브러리 임포트   #
############################
"""

import dlp
import pandas as pd
import numpy as np
from datetime import datetime
from pandas.tseries.offsets import BDay
from tqdm import tqdm

## 환경변수 추가
import sys
sys.path.append('./src/common')

import DBHelper_AC as dbh
import ac_preprocess_util as prep

"""
###########################
#   2. 활용 함수 정의     #
###########################
"""

def assess_model(result, correct, today, cmb_flag = 0):
    target = dbh.select_data('TARGET', 1)
    target.set_index('DATE',inplace = True)
    target = pd.DataFrame(target.loc[:,'USDKRW'])
    
    result = result[result.CORRECT_YN == correct]
    result['key'] = result['PRED_DATE'] + result['PRED_TARGET_POINT'] + result['PRED_TARGET_DATE']
    result.drop_duplicates('key', keep = 'last', inplace = True)
    
    m1_day = str(pd.date_range(end=today, periods=21, freq='b')[0])[:10]
    m4_day = str(pd.date_range(end=today, periods=81, freq='b')[0])[:10]
    
    result_m1 = result[(result.PRED_TARGET_POINT == 'M+1')&(result.PRED_DATE <= m1_day)]
    result_m4 = result[(result.PRED_TARGET_POINT == 'M+4')&(result.PRED_DATE <= m4_day)]
    
    if cmb_flag == 1:
        result_m4 = result.copy()
        
    stair_m1 = prep.make_stair(result_m1)
    stair_m4 = prep.make_stair(result_m4)
    accr_m1 = prep.get_daily_accr(stair_m1,target)
    accr_m4 = prep.get_daily_accr(stair_m4,target)
    dir_m1 = prep.get_dir_accr(stair_m1,target)
    dir_m4 = prep.get_dir_accr(stair_m4,target)
    
    return stair_m1, accr_m4, accr_m1, dir_m4, dir_m1, stair_m4

"""
########################################
#   3. 시스템 경로 및 주요 인자 설정   #
#        >  날짜                       #
#        >  모델 종류                  #
#        >  날짜                       #
#        >  운영계/개발계              #
#        >  DB 경로                    #
########################################
"""

#today = datetime.now().strftime('%Y-%m-%d')
# today = sys.argv[1]
# target_db = 1 # 운영: 1 / 개발: 0

today = sys.argv[1]   # 실행일자
target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)

model_str_lst = ['DENS', 'DLN', 'DPRO', 'DCMB']
PERFORMANCE_TABLE = dbh.select_data('PERFORMANCE_TABLE', dest=target_db)


for model_str in tqdm(model_str_lst):
    
    empty_date_lst_m1 = list(map(lambda x: str(x)[:10], pd.date_range(start='2020-07-01', end=today, freq='b')[:-20]))
    empty_date_lst_m4 = list(map(lambda x: str(x)[:10], pd.date_range(start='2020-07-01', end=today, freq='b')[:-80]))

    
    if len(PERFORMANCE_TABLE) == 0:
        pass;
    
    elif len(PERFORMANCE_TABLE[PERFORMANCE_TABLE.MODEL_NAME==model_str]) != 0:
        empty_date_lst_m1 = sorted(set(empty_date_lst_m1).difference(
            PERFORMANCE_TABLE[(PERFORMANCE_TABLE.PRED_TARGET_POINT=='M+1')&(PERFORMANCE_TABLE.MODEL_NAME==model_str)].TARGET_DATE_FROM.unique()))
        empty_date_lst_m4 = sorted(set(empty_date_lst_m4).difference(
            PERFORMANCE_TABLE[(PERFORMANCE_TABLE.PRED_TARGET_POINT=='M+4')&(PERFORMANCE_TABLE.MODEL_NAME==model_str)].TARGET_DATE_FROM.unique()))

    df = dbh.select_data(f'{model_str}_PRED_RSLT', dest=target_db)
    df = df.sort_values(['UPDATE_DATE', 'PRED_TARGET_POINT', 'CORRECT_YN', 'PRED_DATE', 'PRED_TARGET_DATE']).drop_duplicates(['PRED_TARGET_POINT', 'CORRECT_YN', 'PRED_DATE', 'PRED_TARGET_DATE'], keep='last')
    
    if model_str in ['PRO', 'INB', 'DENS']:
        stair_m1, accr_m4, accr_m1, dir_m4, dir_m1, stair_m4 = assess_model(df, 1, today)
    elif model_str in ['ENS']:
        stair_m1, accr_m4, accr_m1, dir_m4, dir_m1, stair_m4 = assess_model(df, 0, today)
    elif model_str in ['DLN', 'DPRO']:
        stair_m1, accr_m4, accr_m1, dir_m4, dir_m1, stair_m4 = assess_model(df, 2, today)
    elif model_str in ['CMB']:
        stair_m1, accr_m4, accr_m1, dir_m4, dir_m1, stair_m4 = assess_model(df, 0, today, 1)
    elif model_str in ['DCMB']:
        stair_m1, accr_m4, accr_m1, dir_m4, dir_m1, stair_m4 = assess_model(df, 1, today, 1)
    
    accr_m4 = accr_m4.loc[empty_date_lst_m4]
    accr_m1 = accr_m1.loc[empty_date_lst_m1]
    dir_m4 = dir_m4.loc[empty_date_lst_m4]
    dir_m1 = dir_m1.loc[empty_date_lst_m1]

    accr_m1['DIR'] = dir_m1['DIR'].apply(lambda x: 1 if x==True else 0)
    accr_m4['DIR'] = dir_m4['DIR'].apply(lambda x: 1 if x==True else 0)

    accr_m1['PRED_TARGET_POINT'] = "M+1"
    accr_m4['PRED_TARGET_POINT'] = "M+4"

    accr_m1['TREND_SCORE'] = (accr_m1['CORR']+1)/2
    accr_m4['TREND_SCORE'] = (accr_m4['CORR']+1)/2

    accr_m1['ACCR_SCORE'] = (100 - accr_m1['MAPE'])/100
    accr_m4['ACCR_SCORE'] = (100 - accr_m4['MAPE'])/100

    accr_m1 = accr_m1.reset_index().rename(columns={'index':'TARGET_DATE_FROM'})
    accr_m4 = accr_m4.reset_index().rename(columns={'index':'TARGET_DATE_FROM'})

    accr_m1['TARGET_DATE_TO'] = accr_m1['TARGET_DATE_FROM'].apply(lambda x: str(pd.date_range(start=x, periods=20, freq='b')[-1])[:10])
    accr_m4['TARGET_DATE_TO'] = accr_m4['TARGET_DATE_FROM'].apply(lambda x: str(pd.date_range(start=x, periods=80, freq='b')[-1])[:10])

    accr_m1['PRED_DATE'] = list(map(lambda x: str(pd.to_datetime(x)+BDay(1))[:10], accr_m1['TARGET_DATE_TO'].values))
    accr_m4['PRED_DATE'] = list(map(lambda x: str(pd.to_datetime(x)+BDay(1))[:10], accr_m4['TARGET_DATE_TO'].values))
    accr_m1['MODEL_NAME'] = model_str
    accr_m4['MODEL_NAME'] = model_str
    
    accr_m1 = accr_m1[["MODEL_NAME", "PRED_TARGET_POINT",
                       "PRED_DATE", "TARGET_DATE_FROM",
                       "TARGET_DATE_TO", "RMSE", "MAE",
                       "MAPE", "RMSLE", "CORR", "TREND_SCORE",
                       "ACCR_SCORE", "DIR"]]

    accr_m4 = accr_m4[["MODEL_NAME", "PRED_TARGET_POINT",
                       "PRED_DATE", "TARGET_DATE_FROM",
                       "TARGET_DATE_TO", "RMSE", "MAE",
                       "MAPE", "RMSLE", "CORR", "TREND_SCORE",
                       "ACCR_SCORE", "DIR"]]
    
    dbh.save_data(accr_m1, "PERFORMANCE_TABLE", target_db)
    dbh.save_data(accr_m4, "PERFORMANCE_TABLE", target_db)
