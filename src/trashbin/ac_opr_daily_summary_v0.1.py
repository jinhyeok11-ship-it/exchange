# -*- coding: utf-8 -*-

import os
import glob
import pandas as pd
import numpy as np
import dlp
import sys
sys.path.append('/project/work/')
from pandas.tseries.offsets import BDay
import ac_preprocess_util as prep
import DBHelper_AC as dbh
from datetime import datetime as dt

df_db = pd.DataFrame(columns = ['VIEW_DATE','TARGET_VAL','TARGET_DOD','TARGET_MOM','PRED_VAL','PRED_RANGE_UPPER','PRED_RANGE_LOWER','PRED_M1_SIG','PRED_M4_SIG','PRED_M1_AVG','PRED_M4_AVG'])

target_db = 1
cmb = dbh.select_data('CMB_PRED_RSLT', target_db)
target = dbh.select_data('TARGET', target_db)
target.set_index('DATE', inplace = True)
target_name = 'USDKRW'

today = sys.argv[1]
empty_dates = prep.check_empty_dates('DAILY_SUMM', today, '', '', target_db, check_length = 20, column_name = 'VIEW_DATE')

df_db_daily_sum = pd.DataFrame()
for empty_date in empty_dates:
    cmb_today = cmb[cmb.PRED_DATE == empty_date]
    cmb_today_real = cmb_today[cmb_today.PRED_TARGET_DATE == empty_date]
    target_val = target.loc[(pd.to_datetime(empty_date) - BDay(1)).strftime('%Y-%m-%d'), target_name] # 전일 종가 수정 (230419)

    day_before = (pd.to_datetime(empty_date) - BDay(2)).strftime('%Y-%m-%d')  # 전전일 ~ 전일 DOD로 수정 (230419)
    target_day_before = target.loc[day_before, target_name]
    month_before = (pd.to_datetime(empty_date) - BDay(21)).strftime('%Y-%m-%d')  # 전일 기준 MOM으로 수정 (230419)
    target_month_before = target.loc[month_before, target_name]
    
    target_dod = (target_val - target_day_before)
    target_mom = (target_val - target_month_before)
    
    pred_range_upper = cmb_today_real.PRED_OUT_RANGE_UPPER.values[0]
    pred_range_lower = cmb_today_real.PRED_OUT_RANGE_LOWER.values[0]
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

df_db_daily_sum['USDKRW_CV_SCORE']=99999.99999
df_db_daily_sum['CV_DOD'] = 99999.99999

dbh.save_data(df_db_daily_sum, 'DAILY_SUMM', target_db)


