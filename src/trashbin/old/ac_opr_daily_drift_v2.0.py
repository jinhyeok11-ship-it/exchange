# -*- coding: utf-8 -*-
import os
import torch
import glob
import pandas as pd
import numpy as np
import dlp
import matplotlib.pyplot as plt
import datetime
from pandas.tseries.offsets import BDay
from scipy.stats import pearsonr


## 환경변수 추가
import sys
sys.path.append('./src/common')
sys.path.append('./src/drift')

from Drift_Analysis import *
import ac_preprocess_util as prep
import DBHelper_AC as dbh


#데이터 프레임 시간에 따라 정렬
def sort_date(input_df):
    old_df=input_df.copy()
    sort_df=old_df.sort_values(by="DATE")
    sort_df.reset_index(inplace=True,drop=True)
    return(sort_df)

#새로 생성된 new df에서 기존 생성된 old df 존재 시점을 제외한 필요 구역만 추출
def addition_df(old,new):
    old_M1=old[old.MODEL_NM.str.contains("1")]
    old_M4=old[old.MODEL_NM.str.contains("4")]
    new_M1=new[new.MODEL_NM.str.contains("1")]
    new_M4=new[new.MODEL_NM.str.contains("4")]
    
    old_M1=sort_date(old_M1)
    old_M4=sort_date(old_M4)
    new_M1=sort_date(new_M1)
    new_M4=sort_date(new_M4)
    
    addition_M1=new_M1[new_M1.DATE>old_M1.DATE.max()]
    addition_M4=new_M4[new_M4.DATE>old_M4.DATE.max()]
    addition=pd.concat([addition_M1, addition_M4]).sort_values(['MODEL_NM','DATE']).reset_index(drop=True)
    addition=sort_date(addition)
    
    return(addition)

#버전 정보 추가
def Version_check(input_df,VERSION_max):
    df=input_df.copy()
    # 열순서 정의
    col_li=["VERSION"]
    for col in df.columns:
        col_li.append(col)
    #버전 정보 생성
    df["VERSION"]=VERSION_max

    return(df[col_li]) 




print("dail_drift")

target_db = 1 #운영계
save_target_db = 1 #운영계

df_cutoff=dbh.select_data('DRIFT_ALL_CUTOFF',save_target_db) 
df_pd_result_old=dbh.select_data('DRIFT_PRDT_SUMMARY',save_target_db) 
df_pd_detail_old=dbh.select_data('DRIFT_PRDT_DETAIL',save_target_db) 
df_perf_result_old =dbh.select_data('DRIFT_PERF_SUMMARY',save_target_db) 
df_perf_detail_old=dbh.select_data('DRIFT_PERF_DETAIL',save_target_db) 

#수동적 적재시 버전 정보 확인 후 조정 필요
VERSION_max=df_cutoff.VERSION.max()


#버전 일치 테이블 선택
df_cutoff=df_cutoff[df_cutoff.VERSION==VERSION_max]
df_pd_result_old=df_pd_result_old[df_pd_result_old.VERSION==VERSION_max]
df_pd_detail_old=df_pd_detail_old[df_pd_detail_old.VERSION==VERSION_max]
df_perf_result_old=df_perf_result_old[df_perf_result_old.VERSION==VERSION_max]
df_perf_detail_old=df_perf_detail_old[df_perf_detail_old.VERSION==VERSION_max]

#성능에 대한 M+4 버전 정보 일치 테이블 선택
df_perf_result_old_M4=df_perf_result_old[(df_perf_result_old.VERSION==VERSION_max)&(df_perf_result_old.MODEL_NM=="DENS M+4")]
df_perf_detail_old_M4=df_perf_detail_old[(df_perf_detail_old.VERSION==VERSION_max)&(df_perf_detail_old.MODEL_NM=="DENS M+4")]

# 테이블이 비엇을 경우 버전 정보를 무시하고 테이블 들고옴
if len(df_pd_result_old)==0 :
    df_pd_result_old=dbh.select_data('DRIFT_PRDT_SUMMARY',save_target_db) 
if len(df_pd_detail_old)==0 :
    df_pd_detail_old=dbh.select_data('DRIFT_PRDT_DETAIL',save_target_db) 

if len(df_perf_result_old)==0 :
    df_perf_result_old=dbh.select_data('DRIFT_PERF_SUMMARY',save_target_db) 
elif len(df_perf_result_old_M4)==0 :
    df_perf_result_old=dbh.select_data('DRIFT_PERF_SUMMARY',save_target_db)

if len(df_perf_detail_old)==0 :
    df_perf_detail_old=dbh.select_data('DRIFT_PERF_DETAIL',save_target_db) 
elif len(df_perf_detail_old_M4)==0 :    
    df_perf_detail_old=dbh.select_data('DRIFT_PERF_DETAIL',save_target_db) 



df_cutoff = df_cutoff.drop_duplicates(['VERSION','MODEL_NM', 'START_DT', 'END_DT', 'L1', 'L2'], keep='last')
df_cutoff.drop(["UPDATE_DT","VERSION"],axis=1,inplace=True)
df_pd_result_old.drop(["UPDATE_DT","VERSION"],axis=1,inplace=True)
df_pd_detail_old.drop(["UPDATE_DT","VERSION"],axis=1,inplace=True)
df_perf_result_old.drop(["UPDATE_DT","VERSION"],axis=1,inplace=True)
df_perf_detail_old.drop(["UPDATE_DT","VERSION"],axis=1,inplace=True)





fs_dt = sys.argv[1] # 모델 실행일자    


df_meta = dbh.select_data('VAR_META', target_db)
dln = dbh.select_data('DLN_PRED_RSLT', target_db) 
pro = dbh.select_data('DPRO_PRED_RSLT', target_db)
ens = dbh.select_data('DENS_PRED_RSLT', target_db)
cmb = dbh.select_data('DCMB_PRED_RSLT', target_db) 
target = dbh.select_data('TARGET',target_db)
pred_old = dbh.select_data('DRIFT_PRED_APPLY',target_db)
performance_df=dbh.select_data('PERFORMANCE_TABLE',dest=target_db)



# Import Prediction Data
dln['MODEL_NM'] = 'DLN' + ' ' + dln['PRED_TARGET_POINT']
pro['MODEL_NM'] = 'PRO' + ' ' + pro['PRED_TARGET_POINT']
ens['MODEL_NM'] = 'DENS' + ' ' + ens['PRED_TARGET_POINT']
cmb['MODEL_NM'] = 'DCMB' + ' ' + cmb['PRED_TARGET_POINT']

df_dln = dln[(dln.CORRECT_YN==2)].drop_duplicates(['PRED_DATE', 'MODEL_NM', 'PRED_TARGET_POINT', 'PRED_TARGET_DATE'], keep='last')[['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL']]
df_pro = pro[(pro.CORRECT_YN==2)].drop_duplicates(['PRED_DATE', 'MODEL_NM', 'PRED_TARGET_POINT', 'PRED_TARGET_DATE'], keep='last')[['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL']]
df_ens = ens[(ens.CORRECT_YN==1)].drop_duplicates(['PRED_DATE', 'MODEL_NM', 'PRED_TARGET_POINT', 'PRED_TARGET_DATE'], keep='last')[['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL']]
df_cmb = cmb[(cmb.CORRECT_YN==1)].drop_duplicates(['PRED_DATE', 'MODEL_NM', 'PRED_TARGET_POINT', 'PRED_TARGET_DATE'], keep='last')[['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE', 'PRED_VAL']]

df_cmb_M1=df_cmb[df_cmb.MODEL_NM=="DCMB M+1"]
df_cmb_M4=df_cmb.copy()
df_cmb_M4.MODEL_NM="DCMB M+4"

pred_df = pd.concat([df_dln, df_pro,df_ens, df_cmb_M1,df_cmb_M4]).sort_values(['MODEL_NM', 'PRED_DATE', 'PRED_TARGET_DATE']).reset_index(drop=True)
pred_df.rename(columns = {'PRED_DATE' : 'DATE'}, inplace = True)
pred_df=pred_df[['DATE','MODEL_NM','PRED_TARGET_DATE','PRED_VAL']]


#예측값 저장
if len(pred_old)==0:
    addition_pred=pred_df[pred_df.DATE>="2020-07-01"]
else:
    addition_pred=pred_df[pred_df.DATE>pred_old.DATE.max()]
if len(addition_pred)!=0:
    dbh.save_data(addition_pred,'DRIFT_PRED_APPLY' , 1)


#타겟 전처리
target=target.sort_values(["DATE",'UPDATE_DATE'])
target.reset_index(drop=True,inplace=True)
target=target.drop_duplicates(["DATE"], keep='last')
target.reset_index(drop=True,inplace=True)
target_df = target[['DATE', 'USDKRW']]
target_df.columns = ['DATE', 'TARGET']


#성능 전처리
performance_df=performance_df.sort_values(['MODEL_NAME', 'PRED_DATE', 'UPDATE_DATE'])
performance_df.reset_index(drop=True,inplace=True)
performance_df=performance_df.drop_duplicates(['MODEL_NAME', 'PRED_TARGET_POINT','PRED_DATE','TARGET_DATE_FROM','TARGET_DATE_TO'], keep='last')
performance_df.reset_index(drop=True,inplace=True)
performance_df=performance_df.drop(["PRED_RSLT_ID","PRED_DATE","UPDATE_DATE","DIR"],axis=1)
performance_df["DATE"]=performance_df["TARGET_DATE_FROM"]
performance_df["MODEL_NM"]=performance_df.MODEL_NAME+" "+performance_df.PRED_TARGET_POINT
performance_df=performance_df.drop(["MODEL_NAME"],axis=1)

performance_df.MODEL_NM[performance_df.MODEL_NM=='DPRO M+1']='PRO M+1'
performance_df.MODEL_NM[performance_df.MODEL_NM=='DPRO M+4']='PRO M+4'

performance_df = performance_df[performance_df['TARGET_DATE_TO'] < fs_dt].reset_index(drop=True)

perf_end_dt_m1 = performance_df[performance_df['PRED_TARGET_POINT'] == 'M+1'].DATE.max()
perf_end_dt_m4 = performance_df[performance_df['PRED_TARGET_POINT'] == 'M+4'].DATE.max()


print('M+1', perf_end_dt_m1)
print('M+4', perf_end_dt_m4)






# Pred., Data Drift 실행

#현재 시점까지의 결과 일괄 처리
pred_start_dt=min(df_pd_result_old.DATE.max(),df_pd_detail_old.DATE.max())
date_li=pred_df.DATE.unique()[(pred_df.DATE.unique()>"2023-05-31")&
                              (pred_df.DATE.unique()>=pred_start_dt)&
                              (pred_df.DATE.unique()<=fs_dt)]
for day in date_li:
    try:
        #데이터 참조
        df_input_m1 = get_input_df(day, 'M+1', 'n')
        df_input_m4 = get_input_df(day, 'M+4', 'n')
    except:
        print(day)
        continue

    params_dln_m1 = {
          'META_DF': df_meta
        , 'TB_DRIFT_PRED_RAW_APPLY': pred_df
        , 'TB_DRIFT_DATA_RAW_APPLY': df_input_m1
        , 'TB_DRIFT_TARGET_RAW_APPLY': target_df
        , 'TB_DRIFT_PERF_RAW_APPLY': performance_df
        , 'TB_DRIFT_ALL_CUTOFF_RESULT': df_cutoff
        , 'TB_DRIFT_PRDT_SUMMARY_RESULT': df_pd_result_old
        , 'TB_DRIFT_PRDT_DETAIL_RESULT': df_pd_detail_old
        , 'TB_DRIFT_PERF_SUMMARY_RESULT' : df_perf_result_old
        , 'MODEL_NM': 'DLN M+1'
        , 'PRED_END_DT': day
        , 'PERF_END_DT': perf_end_dt_m1
        , 'SEQ_LEN': 20
        , 'TEST_LEN' : 20
        , 'TRAIN_PERIOD': 'W' 
    }

    params_pro_m1 = {
          'META_DF': df_meta
        , 'TB_DRIFT_PRED_RAW_APPLY': pred_df
        , 'TB_DRIFT_DATA_RAW_APPLY': df_input_m1
        , 'TB_DRIFT_TARGET_RAW_APPLY': target_df
        , 'TB_DRIFT_PERF_RAW_APPLY': performance_df
        , 'TB_DRIFT_ALL_CUTOFF_RESULT': df_cutoff
        , 'TB_DRIFT_PRDT_SUMMARY_RESULT': df_pd_result_old
        , 'TB_DRIFT_PRDT_DETAIL_RESULT': df_pd_detail_old
        , 'TB_DRIFT_PERF_SUMMARY_RESULT' : df_perf_result_old
        , 'MODEL_NM': 'PRO M+1'
        , 'PRED_END_DT': day
        , 'PERF_END_DT': perf_end_dt_m1
        , 'SEQ_LEN': 20
        , 'TEST_LEN' : 20
        , 'TRAIN_PERIOD': 'D'
    }

    params_dln_m4 = {
          'META_DF': df_meta
        , 'TB_DRIFT_PRED_RAW_APPLY': pred_df
        , 'TB_DRIFT_DATA_RAW_APPLY': df_input_m4
        , 'TB_DRIFT_TARGET_RAW_APPLY': target_df
        , 'TB_DRIFT_PERF_RAW_APPLY': performance_df
        , 'TB_DRIFT_ALL_CUTOFF_RESULT': df_cutoff
        , 'TB_DRIFT_PRDT_SUMMARY_RESULT': df_pd_result_old
        , 'TB_DRIFT_PRDT_DETAIL_RESULT': df_pd_detail_old
        , 'TB_DRIFT_PERF_SUMMARY_RESULT' : df_perf_result_old
        , 'MODEL_NM': 'DLN M+4'
        , 'PRED_END_DT': day
        , 'PERF_END_DT': perf_end_dt_m4
        , 'SEQ_LEN': 80
        , 'TEST_LEN' : 80
        , 'TRAIN_PERIOD': 'W'
    }

    params_pro_m4 = {
          'META_DF': df_meta
        , 'TB_DRIFT_PRED_RAW_APPLY': pred_df
        , 'TB_DRIFT_DATA_RAW_APPLY': df_input_m4
        , 'TB_DRIFT_TARGET_RAW_APPLY': target_df
        , 'TB_DRIFT_PERF_RAW_APPLY': performance_df
        , 'TB_DRIFT_ALL_CUTOFF_RESULT': df_cutoff
        , 'TB_DRIFT_PRDT_SUMMARY_RESULT': df_pd_result_old
        , 'TB_DRIFT_PRDT_DETAIL_RESULT': df_pd_detail_old
        , 'TB_DRIFT_PERF_SUMMARY_RESULT' : df_perf_result_old
        , 'MODEL_NM': 'PRO M+4'
        , 'PRED_END_DT': day
        , 'PERF_END_DT': perf_end_dt_m4
        , 'SEQ_LEN': 80
        , 'TEST_LEN' : 80
        , 'TRAIN_PERIOD': 'D'
    }



    # Drift 결과
    df_pd_result_dln_m1, df_pd_detail_dln_m1 = get_daily_drift_pd_df(params_dln_m1)
    df_pd_result_pro_m1, df_pd_detail_pro_m1 = get_daily_drift_pd_df(params_pro_m1)
    df_pd_result_dln_m4, df_pd_detail_dln_m4 = get_daily_drift_pd_df(params_dln_m4)
    df_pd_result_pro_m4, df_pd_detail_pro_m4 = get_daily_drift_pd_df(params_pro_m4)
    
    # 요약 결과
    df_pd_result_total = pd.concat([
        df_pd_result_dln_m1
        ,df_pd_result_pro_m1
        ,df_pd_result_dln_m4
        ,df_pd_result_pro_m4]).reset_index(drop=True)
    
    # 세부 결과
    df_pd_detail_total = pd.concat([
        df_pd_detail_dln_m1
        ,df_pd_detail_pro_m1
        ,df_pd_detail_dln_m4
        ,df_pd_detail_pro_m4]).reset_index(drop=True)
    
    #  DB 적재부분만 추출
    df_pd_result_addition=addition_df(df_pd_result_old,df_pd_result_total)
    df_pd_detail_addition=addition_df(df_pd_detail_old,df_pd_detail_total)
    
    # for문 참조 데이터 경신
    df_pd_result_old=df_pd_result_total
    df_pd_detail_old=df_pd_detail_total
    
    #버전정보 기록
    df_pd_result_addition=Version_check(df_pd_result_addition,VERSION_max)
    df_pd_detail_addition=Version_check(df_pd_detail_addition,VERSION_max)
    
    #저장
    if len(df_pd_result_addition)!=0:
        dbh.save_data(df_pd_result_addition,'DRIFT_PRDT_SUMMARY', save_target_db)
    if len(df_pd_detail_addition)!=0:
        dbh.save_data(df_pd_detail_addition,'DRIFT_PRDT_DETAIL', save_target_db)


# perf Drift 실행

m1_mdl_list = ['DLN M+1', 'PRO M+1'] 
params_ens_m1 = {
      'META_DF': df_meta
    , 'TB_DRIFT_TARGET_RAW_APPLY': target_df
    , 'TB_DRIFT_PERF_RAW_APPLY': performance_df
    , 'TB_DRIFT_ALL_CUTOFF_RESULT': df_cutoff
    , 'TB_DRIFT_PERF_SUMMARY_RESULT' : df_perf_result_old
    , 'TB_DRIFT_PERF_DETAIL_RESULT' : df_perf_detail_old
    , 'MODEL_NM': 'DENS M+1'
    , 'PERF_END_DT': perf_end_dt_m1
    , 'SEQ_LEN': 20
    , 'TEST_LEN' : 20
    , 'SUB_MODEL_LIST' : m1_mdl_list
}

m4_mdl_list = ['DLN M+4', 'PRO M+4'] 
params_ens_m4 = {
      'META_DF': df_meta
    , 'TB_DRIFT_TARGET_RAW_APPLY': target_df
    , 'TB_DRIFT_PERF_RAW_APPLY': performance_df
    , 'TB_DRIFT_ALL_CUTOFF_RESULT': df_cutoff
    , 'TB_DRIFT_PERF_SUMMARY_RESULT' : df_perf_result_old
    , 'TB_DRIFT_PERF_DETAIL_RESULT' : df_perf_detail_old
    , 'MODEL_NM': 'DENS M+4'
    , 'PERF_END_DT': perf_end_dt_m4
    , 'SEQ_LEN': 80
    , 'TEST_LEN' : 80
    , 'SUB_MODEL_LIST' : m4_mdl_list
}

m1_mdl_list = ['DLN M+1', 'PRO M+1'] 
params_cmb_m1 = {
      'META_DF': df_meta
    , 'TB_DRIFT_TARGET_RAW_APPLY': target_df
    , 'TB_DRIFT_PERF_RAW_APPLY': performance_df
    , 'TB_DRIFT_ALL_CUTOFF_RESULT': df_cutoff
    , 'TB_DRIFT_PERF_SUMMARY_RESULT' : df_perf_result_old
    , 'TB_DRIFT_PERF_DETAIL_RESULT' : df_perf_detail_old
    , 'MODEL_NM': 'DCMB M+1'
    , 'PERF_END_DT': perf_end_dt_m1
    , 'SEQ_LEN': 20
    , 'TEST_LEN' : 20
    , 'SUB_MODEL_LIST' : m1_mdl_list
}

m4_mdl_list = ['DLN M+4', 'PRO M+4'] 
params_cmb_m4 = {
      'META_DF': df_meta
    , 'TB_DRIFT_TARGET_RAW_APPLY': target_df
    , 'TB_DRIFT_PERF_RAW_APPLY': performance_df
    , 'TB_DRIFT_ALL_CUTOFF_RESULT': df_cutoff
    , 'TB_DRIFT_PERF_SUMMARY_RESULT' : df_perf_result_old
    , 'TB_DRIFT_PERF_DETAIL_RESULT' : df_perf_detail_old
    , 'MODEL_NM': 'DCMB M+4'
    , 'PERF_END_DT': perf_end_dt_m4
    , 'SEQ_LEN': 80
    , 'TEST_LEN' : 80
    , 'SUB_MODEL_LIST' : m4_mdl_list
}

#Perf Drift 결과
df_perf_result_dln_m1 = get_daily_drift_perf_df(params_dln_m1)
df_perf_result_pro_m1 = get_daily_drift_perf_df(params_pro_m1)
df_perf_result_ens_m1 = get_daily_drift_perf_df(params_ens_m1)
df_perf_result_dln_m4 = get_daily_drift_perf_df(params_dln_m4)
df_perf_result_pro_m4 = get_daily_drift_perf_df(params_pro_m4)
df_perf_result_ens_m4 = get_daily_drift_perf_df(params_ens_m4)

df_perf_result_CMB_m1 = get_daily_drift_perf_df(params_cmb_m1)
df_perf_result_CMB_m4 = get_daily_drift_perf_df(params_cmb_m4)

#Perf 결과 요약
df_perf_result_total = pd.concat([
         df_perf_result_dln_m1
        ,df_perf_result_pro_m1
        ,df_perf_result_ens_m1
        ,df_perf_result_dln_m4
        ,df_perf_result_pro_m4
        ,df_perf_result_ens_m4
        ,df_perf_result_CMB_m1
        ,df_perf_result_CMB_m4
    ]).reset_index(drop=True)

# 세부 결과
df_perf_detail_ens_m1 = get_daily_drift_perf_detail_df(df_perf_result_total, params_ens_m1)
df_perf_detail_ens_m4 = get_daily_drift_perf_detail_df(df_perf_result_total, params_ens_m4)

df_perf_detail_cmb_m1 = get_daily_drift_perf_detail_df(df_perf_result_total, params_cmb_m1)
df_perf_detail_cmb_m4 = get_daily_drift_perf_detail_df(df_perf_result_total, params_cmb_m4)
df_perf_detail_total = pd.concat([df_perf_detail_ens_m1, df_perf_detail_ens_m4,
                                  df_perf_detail_cmb_m1, df_perf_detail_cmb_m4
                                 ]).reset_index(drop=True)



#   DB 적재부부만 추출
df_perf_result_addition=addition_df(df_perf_result_old,df_perf_result_total)
df_perf_detail_addition=addition_df(df_perf_detail_old,df_perf_detail_total)

#   버전 정보 추가
df_perf_result_addition=Version_check(df_perf_result_addition,VERSION_max)
df_perf_detail_addition=Version_check(df_perf_detail_addition,VERSION_max)

#저장
if len(df_perf_result_addition)!=0:
    dbh.save_data(df_perf_result_addition, 'DRIFT_PERF_SUMMARY', save_target_db)
if len(df_perf_detail_addition)!=0:
    dbh.save_data(df_perf_detail_addition, 'DRIFT_PERF_DETAIL', save_target_db)    


