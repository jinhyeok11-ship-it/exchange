# -*- coding: utf-8 -*-
"""
###############################
     1. 라이브러리 임포트
###############################
"""


import os
import glob
import pandas as pd
import numpy as np
import dlp
import sys
from pandas.tseries.offsets import BDay
from datetime import datetime as dt

## 환경변수 추가
import sys
sys.path.append('./src/common')

import ac_preprocess_util as prep
import DBHelper_AC as dbh


"""
#########################################
     2. 일별 Summary 데이터 업데이트
#########################################
"""


df_db = pd.DataFrame(columns = ['VIEW_DATE','TARGET_VAL','TARGET_DOD','TARGET_MOM','PRED_VAL','PRED_RANGE_UPPER','PRED_RANGE_LOWER','PRED_M1_SIG','PRED_M4_SIG','PRED_M1_AVG','PRED_M4_AVG'])

## DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)
target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)

cmb = dbh.select_data('DCMB_PRED_RSLT', target_db)
range_pred_rslt = dbh.select_data('RANGE_PRED_RSLT', target_db)

target = dbh.select_data('TARGET', target_db)
target.set_index('DATE', inplace = True)
target_name = 'USDKRW'

cmb_C1 = cmb[cmb['CORRECT_YN'] == 1].copy().reset_index()
cmb_C1 = cmb_C1.sort_values(['PRED_DATE', 'PRED_TARGET_DATE','UPDATE_DATE'])
cmb_C1 = cmb_C1.drop_duplicates([ 'PRED_DATE', 'PRED_TARGET_DATE'], keep = 'last')

today = sys.argv[1]
#today = date
empty_dates = prep.check_empty_dates('DAILY_SUMM', today, '', '', target_db, check_length = 20, column_name = 'VIEW_DATE')
df_db_daily_sum = pd.DataFrame()



for empty_date in empty_dates:
    
    """
    ########################################################
           2.1) 시점 간 합성 모델 변화 산출 (DoD, MoM)
    ########################################################
    """
    
    day_before = (pd.to_datetime(empty_date) - BDay(1)).strftime('%Y-%m-%d')
    day_before_before = (pd.to_datetime(day_before) - BDay(1)).strftime('%Y-%m-%d')
    
    cmb_today = cmb_C1[cmb_C1.PRED_DATE == empty_date]
    cmb_today_real = cmb_today[cmb_today.PRED_TARGET_DATE == empty_date]
    
    """
    ########################################################
           2.2) Target 변화 산출 (DoD, MoM)
    ########################################################
    """
    
    target_val = target.loc[day_before, target_name]
    range_today = range_pred_rslt[range_pred_rslt.PRED_DATE == empty_date]
    range_today_real = range_today[range_today.PRED_TARGET_DATE == empty_date]
    
    
    target_day_before = target.loc[day_before_before, target_name]
    month_before = (pd.to_datetime(day_before) - BDay(20)).strftime('%Y-%m-%d')
    target_month_before = target.loc[month_before, target_name]
    
    target_dod = (target_val - target_day_before)
    target_mom = (target_val - target_month_before)
    
    """
    ########################################################
           2.3) 당일 신뢰구간 Upper & Lower 산출
    ########################################################
    """
    
    pred_range_upper = range_today_real.PRED_RANGE_UPPER.values[0]
    pred_range_lower = range_today_real.PRED_RANGE_LOWER.values[0]
    pred_val = cmb_today_real.PRED_VAL.values[0]
    
    cmb_today_m1 = cmb_today[cmb_today.PRED_TARGET_POINT == 'M+1']
    cmb_today_m4 = cmb_today[cmb_today.PRED_TARGET_POINT == 'M+4']
    pred_m1_sig = 1 if cmb_today_m1.PRED_VAL.values[-1] > target_val else 0
    pred_m4_sig = 1 if cmb_today.PRED_VAL.values[-1] > target_val else 0
    
    pred_m1_avg = cmb_today_m1.PRED_VAL.mean()
    pred_m4_avg = cmb_today.PRED_VAL.mean()
    df_db = pd.DataFrame([empty_date, target_val, target_dod, target_mom,pred_val,pred_range_upper,pred_range_lower, pred_m1_sig, pred_m4_sig,pred_m1_avg,pred_m4_avg]).T
    df_db.columns = ['VIEW_DATE','TARGET_VAL','TARGET_DOD','TARGET_MOM','PRED_VAL','PRED_RANGE_UPPER','PRED_RANGE_LOWER','PRED_M1_SIG','PRED_M4_SIG','PRED_M1_AVG','PRED_M4_AVG']
    df_db_daily_sum = df_db_daily_sum.append(df_db)

df_db_daily_sum['USDKRW_CV_SCORE'] = 99999.99999
df_db_daily_sum['CV_DOD'] = 99999.99999

print('hello')

if len(df_db_daily_sum) != 0:
    dbh.save_data(df_db_daily_sum, 'DAILY_SUMM', target_db)

else:
    dlp.logger.info('df_db_daily_sum is already fully')

    

# # 이원화 임시 2023-06-21
# Check today's db
# Daily_sum_db = dbh.select_data('DAILY_SUMM',target_db)
# Today_DB = Daily_sum_db[Daily_sum_db['VIEW_DATE'] == today]

# Today_Summary_Values = Today_DB['PRED_VAL'].values
# Today_Pred_Values = cmb_C1[(cmb_C1['PRED_TARGET_DATE'] == today) & (cmb_C1['PRED_DATE'] == today)]['PRED_VAL'].values

# if (len(Today_Summary_Values) > 0) & (Today_Summary_Values != Today_Pred_Values).item():

#     df_db_daily_sum = pd.DataFrame()
#     run_date = today

#     day_before = (pd.to_datetime(run_date) - BDay(1)).strftime('%Y-%m-%d')
#     day_before_before = (pd.to_datetime(day_before) - BDay(1)).strftime('%Y-%m-%d')

#     cmb_today = cmb_C1[cmb_C1.PRED_DATE == run_date]
#     cmb_today_real = cmb_today[cmb_today.PRED_TARGET_DATE == run_date]

#     target_val = target.loc[day_before, target_name]
#     range_today = range_pred_rslt[range_pred_rslt.PRED_DATE == run_date]
#     range_today_real = range_today[range_today.PRED_TARGET_DATE == run_date]


#     target_day_before = target.loc[day_before_before, target_name]
#     month_before = (pd.to_datetime(day_before) - BDay(20)).strftime('%Y-%m-%d')
#     target_month_before = target.loc[month_before, target_name]

#     target_dod = (target_val - target_day_before)
#     target_mom = (target_val - target_month_before)

#     pred_range_upper = range_today_real.PRED_RANGE_UPPER.values[0]
#     pred_range_lower = range_today_real.PRED_RANGE_LOWER.values[0]
#     pred_val = cmb_today_real.PRED_VAL.values[0]

#     cmb_today_m1 = cmb_today[cmb_today.PRED_TARGET_POINT == 'M+1']
#     cmb_today_m4 = cmb_today[cmb_today.PRED_TARGET_POINT == 'M+4']
#     pred_m1_sig = 1 if cmb_today_m1.PRED_VAL.values[-1] > target_val else 0
#     pred_m4_sig = 1 if cmb_today.PRED_VAL.values[-1] > target_val else 0

#     pred_m1_avg = cmb_today_m1.PRED_VAL.mean()
#     pred_m4_avg = cmb_today.PRED_VAL.mean()
#     df_db = pd.DataFrame([run_date, target_val, target_dod, target_mom,pred_val,pred_range_upper,pred_range_lower, pred_m1_sig, pred_m4_sig,pred_m1_avg,pred_m4_avg]).T
#     df_db.columns = ['VIEW_DATE','TARGET_VAL','TARGET_DOD','TARGET_MOM','PRED_VAL','PRED_RANGE_UPPER','PRED_RANGE_LOWER','PRED_M1_SIG','PRED_M4_SIG','PRED_M1_AVG','PRED_M4_AVG']
#     df_db_daily_sum = df_db_daily_sum.append(df_db)

#     dbh.update_data('DAILY_SUMM', target_db, {'TARGET_VAL': df_db_daily_sum['TARGET_VAL'].item()
#                                               , 'TARGET_DOD': df_db_daily_sum['TARGET_DOD'].item()
#                                               , 'TARGET_MOM': df_db_daily_sum['TARGET_MOM'].item()
#                                               , 'PRED_VAL': df_db_daily_sum['PRED_VAL'].item()                                  
#                                               , 'PRED_RANGE_UPPER': df_db_daily_sum['PRED_RANGE_UPPER'].item()
#                                               , 'PRED_RANGE_LOWER' : df_db_daily_sum['PRED_RANGE_LOWER'].item()
#                                               , 'PRED_M1_AVG' : df_db_daily_sum['PRED_M1_AVG'].item()
#                                               , 'PRED_M4_AVG' : df_db_daily_sum['PRED_M4_AVG'].item()
#                                              }, {'VIEW_DATE' : run_date}, '')
#     print('df_db_daily_sum is UPDATE NEW DATA')
#     dlp.logger.info('df_db_daily_sum is UPDATE NEW DATA')

# else :
#     print('df_db_daily_sum is GOOD')
#     dlp.logger.info('df_db_daily_sum is GOOD')
