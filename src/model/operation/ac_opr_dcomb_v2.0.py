# -*- coding: utf-8 -*-


"""
#############################################################################
#       0. 기본환경설정                                                     #
#############################################################################
"""


"""
##################################
#    0.1 모델 Package Load       #
##################################
"""
# 공통 Package
import os
from glob import glob
import pandas as pd
import numpy as np
import dlp
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy import stats
from datetime import datetime as dt
from pandas.tseries.offsets import BDay

from datetime import datetime
from datetime import timedelta

## 환경변수 추가
import sys
sys.path.append('./src/common')

import ac_preprocess_util as prep
import DBHelper_AC as dbh





"""
#############################################################################
#       1. 사용자 정의                                                      #
#############################################################################
"""


"""
#####################################
#       1.1 사용자 정의 함수        #
#####################################
"""
class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

"""
#####################################
#       1.2 사용자 정의 변수        #
#####################################
"""

######## 모델 실행일자 설정 #########
run_date =  sys.argv[1] # 모델 실행일자
target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)


if target_db==1:
    path_AML = dlp.dataset_paths['AML'] +'/data/'
    path_PREP = dlp.dataset_paths['PREP'] +'/data/'
    path_LOG = dlp.dataset_paths['LOG']+'/'
    path_LOG_opr = path_LOG+'opr/'

    path_meta = path_PREP+'meta/'
    path_target = path_PREP+'target/'
    path_fs = path_PREP+'fs/'
else:
    path_AML = dlp.dataset_paths['AML_D'] +'/data/'
    path_PREP = dlp.dataset_paths['PREP_D'] +'/data/'
    path_LOG = dlp.dataset_paths['LOG_D']+'/'
    path_LOG_opr = path_LOG+'opr/'

    path_meta = path_PREP+'meta/'
    path_target = path_PREP+'target/'
    path_fs = path_PREP+'fs/'

args = dotdict()
args.target_name = str('USDKRW') # hardcoded param 

# Target 불러오기
target = dbh.select_data('TARGET', 1)                                         
target = target.set_index('DATE')[args.target_name]
target.index = pd.to_datetime(target.index)

# 예측수행일 기준 예측 결과 저장 Path 생성
path_log_run_date = '{}{}/'.format(path_LOG_opr, run_date)
os.makedirs(path_log_run_date, exist_ok=True)

DENS_PRED_RSLT = dbh.select_data('DENS_PRED_RSLT', dest=target_db)
DENS_PRED_RSLT = DENS_PRED_RSLT.drop(['PRED_RSLT_ID', 'MODEL_ID', 'DPRO_COEF','DLN_COEF'], axis =1)

empty_dates = prep.check_empty_dates('DCMB_PRED_RSLT', run_date, 'M+1', 0, target_db, 20)

NTDcay_ens = DENS_PRED_RSLT[DENS_PRED_RSLT.CORRECT_YN == 0]
TDcay_ens = DENS_PRED_RSLT[DENS_PRED_RSLT.CORRECT_YN == 1]
TDcay_ens_2 = DENS_PRED_RSLT[DENS_PRED_RSLT.CORRECT_YN == 2]

cmb_rslt_df = pd.DataFrame() # 앙상블 값 Combination 결과
print(empty_dates)
for time_decay, m1_m4 in enumerate([NTDcay_ens, TDcay_ens, TDcay_ens_2]):
    
    if time_decay == 1:
        string = "TD"
    elif time_decay == 2:
        string = 'TD_2'
    else:
        string = 'NTD'
        
    m1_m4['key'] = m1_m4['PRED_DATE'] +  m1_m4['PRED_TARGET_DATE'] +  m1_m4['PRED_TARGET_POINT']
    m1_m4 = m1_m4.sort_values(['key', 'UPDATE_DATE']).drop_duplicates('key', keep = 'last')
    m1_m4 = m1_m4.drop(['key', 'UPDATE_DATE'], axis=1)

    m1_df = m1_m4[m1_m4.PRED_TARGET_POINT=='M+1']
    m4_df = m1_m4[m1_m4.PRED_TARGET_POINT=='M+4']
    
    for empty_date in empty_dates:
        m1_df_selected = m1_df[m1_df['PRED_DATE'] == empty_date].copy()
        m4_df_selected = m4_df[m4_df['PRED_DATE'] == empty_date].copy()

        m1_last_value = m1_df_selected['PRED_VAL'].iloc[-1]
        m4_20th_value = m4_df_selected.loc[m4_df_selected['PRED_TARGET_DATE'].isin(m1_df_selected['PRED_TARGET_DATE'].values)]['PRED_VAL'].iloc[-1]
        gap = m1_last_value - m4_20th_value

        sliced_m4_df = m4_df_selected.loc[~m4_df_selected['PRED_TARGET_DATE'].isin(m1_df_selected['PRED_TARGET_DATE'].values)].copy()
        adj_sliced_m4_df = sliced_m4_df.copy()
        adj_sliced_m4_df['PRED_VAL'] = adj_sliced_m4_df['PRED_VAL'] + gap 

        combined_df = m1_df_selected.append(adj_sliced_m4_df).reset_index(drop=True)        

        #Combination 결과값 .csv 저장
        ## save input ans result
        path_log_empty_date = os.path.join(path_log_run_date, empty_date, 'dcmb')
        os.makedirs(path_log_empty_date, exist_ok=True)        
        
        combined_df.to_csv(path_log_empty_date+'/PRED_DAILY_CMB_{}.csv'.format(string))
        m1_df_selected.to_csv(path_log_empty_date+'/INPUT_M1_DF_{}.csv'.format(string)) # 일별 예측 수행시 사용된 Input Data 저장 (Prophet)
        adj_sliced_m4_df.to_csv(path_log_empty_date+'/INPUT_M4_DF_{}.csv'.format(string)) # 일별 예측 수행시 사용된 Input Data 저장 (Informer-BNN)

        # Combination 결과값 DB 저장
        save_db = combined_df.copy()
        save_db['MODEL_ID'] = f'CMB{run_date}'
        save_db = save_db[['MODEL_ID', 'PRED_TARGET_POINT', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL', 'CORRECT_YN']].copy()
        dbh.save_data(save_db, 'DCMB_PRED_RSLT', target_db, cnt=80)