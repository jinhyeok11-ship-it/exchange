# -*- coding: utf-8 -*-
import os
import torch
import glob
import pandas as pd
import numpy as np
import dlp
import sys
import matplotlib.pyplot as plt
import datetime

from Drift_Analysis import *
import ac_preprocess_util as prep
import DBHelper_AC as dbh
from datetime import datetime as dt
from pandas.tseries.offsets import BDay
from scipy.stats import pearsonr

# 버전정보 생성
def Version(input_df,table_name,target_db):
    df=input_df.copy()
    
    #열 순서 정의
    col_li=["VERSION"]
    for col in df.columns:
        col_li.append(col)
    #기종 테이블 확인    
    old_df=dbh.select_data(table_name,target_db)
    if  len(old_df)==0:
        df["VERSION"]="V001"
        return(df[col_li])
    else: #기존 버전보다 큰 버전으로 다음 버전 정의
        ver=int(old_df.VERSION.max()[1:])
        if ver<9:
            ver_output="V00"+str(ver+1)
        elif ver<99:
            ver_output="V0"+str(ver+1)
        else:
            ver_output="V"+str(ver+1)
            
        df["VERSION"]=ver_output
        return(df[col_li])    

#데이터 프레임 시간에 따라 정렬
def sort_date(input_df):
    old_df=input_df.copy()
    sort_df=old_df.sort_values(by="DATE")
    sort_df.reset_index(inplace=True,drop=True)
    return(sort_df)



'''
1년 마다 수정 실행
'''
start_dt = '2020-07-01'
end_dt = '2022-12-31'

target_db = 1 #운영계
save_target_db = 1 #운영계

df_meta = dbh.select_data('VAR_META', target_db)
dln = dbh.select_data('DLN_PRED_RSLT', target_db) 
pro = dbh.select_data('DPRO_PRED_RSLT', target_db)
ens = dbh.select_data('DENS_PRED_RSLT', target_db) 
cmb = dbh.select_data('DCMB_PRED_RSLT', target_db) 
target = dbh.select_data('TARGET',target_db)
performance_df=dbh.select_data('PERFORMANCE_TABLE',target_db)

dln['MODEL_NM'] = 'DLN' + ' ' + dln['PRED_TARGET_POINT']
pro['MODEL_NM'] = 'PRO' + ' ' + pro['PRED_TARGET_POINT']
ens['MODEL_NM'] = 'ENS' + ' ' + ens['PRED_TARGET_POINT']
cmb['MODEL_NM'] = 'DCMB' + ' ' + cmb['PRED_TARGET_POINT']

df_dln = dln[(dln.CORRECT_YN==2) & (dln.PRED_DATE >= start_dt) & (dln.PRED_DATE <= end_dt)].drop_duplicates(['PRED_DATE', 'MODEL_NM', 'PRED_TARGET_POINT', 'PRED_TARGET_DATE'], keep='last')[['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL']]
df_pro = pro[(pro.CORRECT_YN==2) & (pro.PRED_DATE >= start_dt) & (pro.PRED_DATE <= end_dt)].drop_duplicates(['PRED_DATE', 'MODEL_NM', 'PRED_TARGET_POINT', 'PRED_TARGET_DATE'], keep='last')[['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL']]
df_ens = ens[(ens.CORRECT_YN==1) & (ens.PRED_DATE >= start_dt) & (ens.PRED_DATE <= end_dt)].drop_duplicates(['PRED_DATE', 'MODEL_NM', 'PRED_TARGET_POINT', 'PRED_TARGET_DATE'], keep='last')[['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL']]
df_cmb = cmb[(cmb.CORRECT_YN==1)].drop_duplicates(['PRED_DATE', 'MODEL_NM', 'PRED_TARGET_POINT', 'PRED_TARGET_DATE'], keep='last')[['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL']]
df_cmb_M1=df_cmb[df_cmb.MODEL_NM=="DCMB M+1"]
df_cmb_M4=df_cmb.copy()
df_cmb_M4.MODEL_NM="DCMB M+4"

pred_df = pd.concat([df_dln, df_pro,df_ens, df_cmb_M1,df_cmb_M4]).sort_values(['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE']).reset_index(drop=True)
pred_df.rename(columns = {'PRED_DATE' : 'DATE'}, inplace = True)
pred_df=pred_df[['DATE','MODEL_NM','PRED_TARGET_DATE','PRED_VAL']]



"""
##################################
#현재 개발계와 운영계가 구분되지 않아 하드 코딩 된 부분
##################################
"""
#중요변수 선정 날

df_input_m1_20_3q = get_input_df('2020-09-30', 'M+1', 'd')
df_input_m1_20_4q = get_input_df('2020-12-31', 'M+1', 'd')
df_input_m1_21_1q = get_input_df('2021-03-31', 'M+1', 'd')
df_input_m1_21_2q = get_input_df('2021-06-30', 'M+1', 'd')
df_input_m1_21_3q = get_input_df('2021-09-30', 'M+1', 'd')
df_input_m1_21_4q = get_input_df('2021-12-31', 'M+1', 'd')
df_input_m1_22_1q = get_input_df('2022-03-31', 'M+1', 'd')
df_input_m1_22_2q = get_input_df('2022-06-30', 'M+1', 'n')
df_input_m1_22_3q = get_input_df('2022-09-30', 'M+1', 'n')
df_input_m1_22_4q = get_input_df('2023-01-05', 'M+1', 'n')


df_input_m4_20_3q = get_input_df('2020-09-30', 'M+4', 'd')
df_input_m4_20_4q = get_input_df('2020-12-31', 'M+4', 'd')
df_input_m4_21_1q = get_input_df('2021-03-31', 'M+4', 'd')
df_input_m4_21_2q = get_input_df('2021-06-30', 'M+4', 'd')
df_input_m4_21_3q = get_input_df('2021-09-30', 'M+4', 'd')
df_input_m4_21_4q = get_input_df('2021-12-31', 'M+4', 'd')
df_input_m4_22_1q = get_input_df('2022-03-31', 'M+4', 'd')
df_input_m4_22_2q = get_input_df('2022-06-30', 'M+4', 'n')
df_input_m4_22_3q = get_input_df('2022-09-30', 'M+4', 'n')
df_input_m4_22_4q = get_input_df('2023-01-05', 'M+4', 'n')

""
#타겟 전처리
target=target.sort_values(["DATE",'UPDATE_DATE'])
target.reset_index(drop=True,inplace=True)
target=target.drop_duplicates(["DATE"], keep='last')
target.reset_index(drop=True,inplace=True)
target_df = target[['DATE', 'USDKRW']]
target_df.columns = ['DATE', 'TARGET']

#성능 전처리
performance_df.sort_values(['MODEL_NAME', 'PRED_DATE', 'UPDATE_DATE'])
performance_df.reset_index(drop=True,inplace=True)
performance_df=performance_df.drop_duplicates(['MODEL_NAME', 'PRED_TARGET_POINT','PRED_DATE','TARGET_DATE_FROM','TARGET_DATE_TO'], keep='last')
performance_df.reset_index(drop=True,inplace=True)
performance_df=performance_df.drop(["PRED_RSLT_ID","PRED_DATE","UPDATE_DATE","DIR"],axis=1)
performance_df["DATE"]=performance_df["TARGET_DATE_FROM"]
performance_df["MODEL_NM"]=performance_df.MODEL_NAME+" "+performance_df.PRED_TARGET_POINT
performance_df=performance_df.drop(["MODEL_NAME","PRED_TARGET_POINT"],axis=1)
performance_df = performance_df[performance_df['DATE']<= end_dt].reset_index(drop=True)
performance_df.MODEL_NM[performance_df.MODEL_NM=='DPRO M+1']='PRO M+1'
performance_df.MODEL_NM[performance_df.MODEL_NM=='DPRO M+4']='PRO M+4'


#Pred. D
df_pro_m1_pred_summary = get_pred_summary(pred_df, 'PRO M+1', start_dt, end_dt)
df_dln_m1_pred_summary = get_pred_summary(pred_df, 'DLN M+1', start_dt, end_dt)
df_pro_m4_pred_summary = get_pred_summary(pred_df, 'PRO M+4', start_dt, end_dt)
df_dln_m4_pred_summary = get_pred_summary(pred_df, 'DLN M+4', start_dt, end_dt)

""
"""
수동 변경 부분
"""
fs_dt_list = ['2020-07-01','2020-10-01',
'2021-01-01','2021-04-01','2021-07-01','2021-10-01',
'2022-01-01','2022-04-01','2022-07-01','2022-10-03']# 중요변수 선정 직전날

#DATA D
print(dt.now().strftime('%Y-%m-%d %H:%M:%S'))
df_data_drift_detail_pro_m1 = get_multi_data_drift_df(df_input_m1_20_3q, df_input_m1_20_4q, 
                                                                                   df_input_m1_21_1q, df_input_m1_21_2q, df_input_m1_21_3q, df_input_m1_21_4q,
                                                                                   df_input_m1_22_1q, df_input_m1_22_2q, df_input_m1_22_3q, df_input_m1_22_4q,
                                                                                   pred_df = pred_df, meta_df = df_meta, mdl_nm = 'PRO M+1', fs_start_dt_list=fs_dt_list, end_dt=end_dt, test_len=20, train_period='D')

df_data_drift_detail_dln_m1 = get_multi_data_drift_df(df_input_m1_20_3q, df_input_m1_20_4q, 
                                                                                   df_input_m1_21_1q, df_input_m1_21_2q, df_input_m1_21_3q, df_input_m1_21_4q,
                                                                                   df_input_m1_22_1q, df_input_m1_22_2q, df_input_m1_22_3q, df_input_m1_22_4q,
                                                                                   pred_df = pred_df, meta_df = df_meta, mdl_nm = 'DLN M+1', fs_start_dt_list=fs_dt_list, end_dt=end_dt, test_len=20, train_period='W')

df_data_drift_detail_pro_m4 = get_multi_data_drift_df(df_input_m4_20_3q, df_input_m4_20_4q, 
                                                                                   df_input_m4_21_1q, df_input_m4_21_2q, df_input_m4_21_3q, df_input_m4_21_4q,
                                                                                   df_input_m4_22_1q, df_input_m4_22_2q, df_input_m4_22_3q, df_input_m4_22_4q,
                                                                                   pred_df = pred_df, meta_df = df_meta, mdl_nm = 'PRO M+4', fs_start_dt_list=fs_dt_list, end_dt=end_dt, test_len=80, train_period='D')

df_data_drift_detail_dln_m4 = get_multi_data_drift_df(df_input_m4_20_3q, df_input_m4_20_4q, 
                                                                                   df_input_m4_21_1q, df_input_m4_21_2q, df_input_m4_21_3q, df_input_m4_21_4q,
                                                                                   df_input_m4_22_1q, df_input_m4_22_2q, df_input_m4_22_3q, df_input_m4_22_4q,
                                                                                   pred_df = pred_df, meta_df = df_meta, mdl_nm = 'DLN M+4', fs_start_dt_list=fs_dt_list, end_dt=end_dt, test_len=80, train_period='W')

""
print(dt.now().strftime('%Y-%m-%d %H:%M:%S'))

print(dt.now().strftime('%Y-%m-%d %H:%M:%S'))
#pred. data Drift 결과 요양
df_pro_m1_data_summary = get_data_drift_summary(df_data_drift_detail_pro_m1, 'PRO M+1', test_len = 20)
df_dln_m1_data_summary = get_data_drift_summary(df_data_drift_detail_dln_m1, 'DLN M+1', test_len = 20)
df_pro_m4_data_summary = get_data_drift_summary(df_data_drift_detail_pro_m4, 'PRO M+4', test_len = 80)
df_dln_m4_data_summary = get_data_drift_summary(df_data_drift_detail_dln_m4, 'DLN M+4', test_len = 80)
print(dt.now().strftime('%Y-%m-%d %H:%M:%S'))

#Perf. D
print(dt.now().strftime('%Y-%m-%d %H:%M:%S'))
df_pro_m1_perf_summary = get_perf_drift(target_df, performance_df, 'PRO M+1', start_dt = start_dt, end_dt = end_dt, seq_len = 20)
df_dln_m1_perf_summary = get_perf_drift(target_df, performance_df, 'DLN M+1', start_dt = start_dt, end_dt = end_dt, seq_len = 20)
df_ens_m1_perf_summary = get_perf_drift(target_df, performance_df, 'DENS M+1', start_dt = start_dt, end_dt = end_dt, seq_len = 20)
df_cmb_m1_perf_summary = get_perf_drift(target_df, performance_df, 'DCMB M+1', start_dt = start_dt, end_dt = end_dt, seq_len = 20)

df_pro_m4_perf_summary = get_perf_drift(target_df, performance_df, 'PRO M+4', start_dt = start_dt, end_dt = end_dt, seq_len = 80)
df_dln_m4_perf_summary = get_perf_drift(target_df, performance_df, 'DLN M+4', start_dt = start_dt, end_dt = end_dt, seq_len = 80)
df_ens_m4_perf_summary = get_perf_drift(target_df, performance_df, 'DENS M+4', start_dt = start_dt, end_dt = end_dt, seq_len = 80)
print(dt.now().strftime('%Y-%m-%d %H:%M:%S'))
df_cmb_m4_perf_summary = get_perf_drift(target_df, performance_df, 'DCMB M+4', start_dt = start_dt, end_dt = end_dt, seq_len = 80)

#Dataset Cut-off
print(dt.now().strftime('%Y-%m-%d %H:%M:%S'))
df_data_drift_pro_m1, dataset_cutoff_default_pro_m1 = view_data_drift(df_pro_m1_pred_summary, df_pro_m1_data_summary, 'PRO M+1')
df_data_drift_dln_m1, dataset_cutoff_default_dln_m1 = view_data_drift(df_dln_m1_pred_summary, df_dln_m1_data_summary, 'DLN M+1')
df_data_drift_pro_m4, dataset_cutoff_default_pro_m4 = view_data_drift(df_pro_m4_pred_summary, df_pro_m4_data_summary, 'PRO M+4')
df_data_drift_dln_m4, dataset_cutoff_default_dln_m4 = view_data_drift(df_dln_m4_pred_summary, df_dln_m4_data_summary, 'DLN M+4')
print(dt.now().strftime('%Y-%m-%d %H:%M:%S'))



# Cutoff 테이블 생성
print(dt.now().strftime('%Y-%m-%d %H:%M:%S'))
df_cutoff_pro_m1 = get_cutoff_df(df_pro_m1_pred_summary, df_pro_m1_perf_summary, 'PRO M+1', start_dt, end_dt, dataset_cutoff = dataset_cutoff_default_pro_m1, alpha = 0.95, ens_cmb_yn = 'N') 
df_cutoff_dln_m1 = get_cutoff_df(df_dln_m1_pred_summary, df_dln_m1_perf_summary, 'DLN M+1', start_dt, end_dt, dataset_cutoff = dataset_cutoff_default_dln_m1, alpha = 0.95, ens_cmb_yn = 'N')
df_cutoff_pro_m4 = get_cutoff_df(df_pro_m4_pred_summary, df_pro_m4_perf_summary, 'PRO M+4', start_dt, end_dt, dataset_cutoff = dataset_cutoff_default_pro_m4, alpha = 0.95, ens_cmb_yn = 'N')
df_cutoff_dln_m4 = get_cutoff_df(df_dln_m4_pred_summary, df_dln_m4_perf_summary, 'DLN M+4', start_dt, end_dt, dataset_cutoff = dataset_cutoff_default_dln_m4, alpha = 0.95, ens_cmb_yn = 'N')

df_cutoff_ens_m1 = get_cutoff_df(None, df_ens_m1_perf_summary, 'DENS M+1', start_dt, end_dt, dataset_cutoff = None, alpha = 0.95, ens_cmb_yn = 'Y')
df_cutoff_ens_m4 = get_cutoff_df(None, df_cmb_m1_perf_summary, 'DENS M+4', start_dt, end_dt, dataset_cutoff = None, alpha = 0.95, ens_cmb_yn = 'Y')

df_cutoff_cmb_m1 = get_cutoff_df(None, df_ens_m1_perf_summary, 'DCMB M+1', start_dt, end_dt, dataset_cutoff = None, alpha = 0.95, ens_cmb_yn = 'Y')
df_cutoff_cmb_m4 = get_cutoff_df(None, df_cmb_m4_perf_summary, 'DCMB M+4', start_dt, end_dt, dataset_cutoff = None, alpha = 0.95, ens_cmb_yn = 'Y')


print(dt.now().strftime('%Y-%m-%d %H:%M:%S'))

#Cutoff 테이블 종합
df_cutoff = pd.concat([df_cutoff_pro_m1
,df_cutoff_dln_m1
,df_cutoff_pro_m4
,df_cutoff_dln_m4
,df_cutoff_ens_m1
,df_cutoff_ens_m4
,df_cutoff_cmb_m1
,df_cutoff_cmb_m4]).reset_index(drop=True)


df_cutoff=Version(df_cutoff, 'DRIFT_ALL_CUTOFF',save_target_db)

dbh.save_data(df_cutoff,   'DRIFT_ALL_CUTOFF',1)

