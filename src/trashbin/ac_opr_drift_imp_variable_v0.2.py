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
from dateutil.relativedelta import *
sys.path.append('/'.join(os.getcwd().split('/')[:-1]))
from Drift_Analysis import *
import ac_preprocess_util as prep
import DBHelper_AC as dbh
from pandas.tseries.offsets import BDay
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
from IPython.display import clear_output 


save_target_db = 1 #운영계

path_RAW=dlp.dataset_paths['RAW']+'/data/'
VAR_META=dbh.select_data("VAR_META",save_target_db)
IMP_VAR_META=dbh.select_data("IMP_VAR_META",save_target_db)
DRIFT_VARIABLE_M1=dbh.select_data('DRIFT_VARIABLE_M1',save_target_db)
DRIFT_VARIABLE_M4=dbh.select_data('DRIFT_VARIABLE_M4',save_target_db)
DRIFT_VARIABLE_META=dbh.select_data('DRIFT_VARIABLE_META',save_target_db)

today = sys.argv[1]

#원장에서 표현 변수 추출
def ledger_expression_variables(df):
    column_li=[]
    for col in df.VAR_NAME:
        if "VOLTON" in col:
            column_li.append(col.split("^")[0]+"_ARTVOL")
        elif "VOLPOL" in col:
            column_li.append(col.split("^")[0]+"_ARTVOL")
        elif "POLTON" in col: #TONPOL --> POLTON으로 변경 20240102 서형석
            column_li.append(col.split("^")[0]+"_POLARITY")
        else:
            column_li.append(col.split("^")[0])
    return(column_li)

# 전처리 할 원장 목록
## 2024-04-09 update: MV_D, MV_M 제거
raw_file_name_list = ['INV_BONDS','INV_CERTIFICATES','INV_COMMODITIES','INV_CURRENCIES','INV_ETFS','INV_FUNDS','INV_FXFUTURES','INV_INDICES','INV_STOCKS','FRED_D','FRED_W','FRED_M','FRED_Q','GDELT_GKG_D','EIA_D','BOK_D','BOK_M','INFO_D']


# 가격예측 원장의 COMMON/KOREX
src1s = list(map(lambda x : x.split('_')[0], raw_file_name_list))
file_source_list = ['COMMON' if s not in ['BOK','INFO','INT'] else 'CRACK' if s =='INT' else 'KOREX'  for s in src1s]

#없는 날짜부터 생성
if len(DRIFT_VARIABLE_META)==0 or len(DRIFT_VARIABLE_M1)==0  or  len(DRIFT_VARIABLE_M4)==0 :
    date_li=IMP_VAR_META.VERSION_DATE.unique()[IMP_VAR_META.VERSION_DATE.unique()<=today]
else:
    start_dt=min(DRIFT_VARIABLE_META[IMP_VAR_META.VERSION_DATE<=today].VERSION_DATE.max(),DRIFT_VARIABLE_M1.VERSION_DATE.max(),DRIFT_VARIABLE_M4.VERSION_DATE.max())
    date_li=IMP_VAR_META.VERSION_DATE.unique()[(IMP_VAR_META.VERSION_DATE.unique()<=today)&(IMP_VAR_META.VERSION_DATE.unique()>start_dt)]

for day in date_li:
    print(day)

    IMP_VAR_META_day=IMP_VAR_META[IMP_VAR_META.VERSION_DATE==day].reset_index(drop=True)
    IMP_VAR_META_day.drop(['VIX_SCORE_ID','UPDATE_DATE'],axis=1,inplace=True)
    IMP_VAR_META_day['VAR_NUMBER']="V"+IMP_VAR_META_day['VAR_NUMBER'].astype(str)


    #파생변수 제거 중요변수 목록
    ac_features=[]
    for i in range(0,len(IMP_VAR_META_day.VAR_NAME)):
        s=IMP_VAR_META_day.VAR_NAME.iloc[i]
        s=s.split("_")[0]
        s=s.split("^")[0]
        ac_features.append(s)

    #중요변수 상세 정보 생성
    ac_features_desc=[]
    for ac in ac_features:
        ac_features_desc.append(VAR_META[VAR_META.VAR_NAME==ac].VAR_DESC.iloc[0])
    IMP_VAR_META_day['VAR_DESC']=ac_features_desc

    # 모델 구분
    M1_model=IMP_VAR_META_day[IMP_VAR_META_day.PRED_TARGET_POINT=="M+1"]
    M4_model=IMP_VAR_META_day[IMP_VAR_META_day.PRED_TARGET_POINT=="M+4"]

    #원장에서 표현 변수
    M1_columns_li=ledger_expression_variables(M1_model)
    M4_columns_li=ledger_expression_variables(M4_model)
    column_li=M1_columns_li+M4_columns_li
    a=0
    skipped = []
    
    #변수 추출
    for i,raw_file_name in enumerate (raw_file_name_list):
        ## 24.01.15 수정
        ## raw Version 가져오는 코드 추가
        path_RAW_TARGET = '{}{}/'.format(path_RAW,file_source_list[i])
        raw_ver = 'v'+prep.get_raw_ver(path_RAW_TARGET, raw_file_name, today)
        
        path_bulk = '{}{}/{}/BULK/'.format(path_RAW, file_source_list[i], raw_ver)
        path_file = '{}BULK_{}_{}.csv'.format(path_bulk, raw_file_name, raw_ver)   
        print(f"{raw_file_name}'s raw_version : {raw_ver} // empty_date : {day}")
        
        #path_file='{}{}/v{}/BULK/BULK_{}_v{}.csv'.format(path_RAW,file_source_list[i],day,raw_file_name,day )
        if raw_file_name == 'INFO_D':
            df_raw = pd.read_csv(path_file, encoding = 'cp949')
        else:
            df_raw = pd.read_csv(path_file)
        if 'Unnamed: 0' in df_raw.columns:
            dlp.logger.info(path_file+' : Unnamed column detected!')
            df_raw.rename(columns  = {'Unnamed: 0':'DATE'}, inplace = True)
        df_raw.rename(columns  = {'DATE':'Date'}, inplace = True)

        features_filt =[c for c in df_raw.columns if c in column_li]

        if len(features_filt) == 0:
            print('skip ',raw_file_name)
            skipped.append(raw_file_name)
        else:
            features_filt = ['Date']+features_filt
            df_raw= df_raw.loc[:,features_filt]
            temp_df=prep.data_proc(df_raw)

            for j,col in enumerate (M1_columns_li):
                try :
                    globals()["M1_V"+str(j)]=temp_df[[col]]
                except:
                    pass

            for j,col in enumerate (M4_columns_li):
                try:
                    globals()["M4_V"+str(j)]=temp_df[[col]]
                except:
                    pass
    #변수 셋 집합
    VARIABLE_M1=pd.concat([globals()["M1_V"+str(i)] for i in range(0,len(M1_columns_li))],axis = 1,join = 'outer')
    VARIABLE_M4=pd.concat([globals()["M4_V"+str(i)] for i in range(0,len(M4_columns_li))],axis = 1,join = 'outer')

    #변수 명 수정
    VARIABLE_M1.columns=["V"+str(i) for i in range(0,len(M1_columns_li))]
    VARIABLE_M1["VERSION_DATE"]=day
    VARIABLE_M1["DATE"]=VARIABLE_M1.index
    columns_sorted_M1=["VERSION_DATE","DATE"]+["V"+str(i) for i in range(0,len(M1_columns_li))]
    VARIABLE_M1=VARIABLE_M1[columns_sorted_M1]

    VARIABLE_M4.columns=["V"+str(i) for i in range(0,len(M4_columns_li))]
    VARIABLE_M4["VERSION_DATE"]=day
    VARIABLE_M4["DATE"]=VARIABLE_M4.index
    columns_sorted_M4=["VERSION_DATE","DATE"]+["V"+str(i) for i in range(0,len(M4_columns_li))]
    VARIABLE_M4=VARIABLE_M4[columns_sorted_M4]

    #1년 치 데이터만 선택
    from_date=pd.to_datetime(pd.to_datetime(day)-relativedelta(years=1)).strftime('%Y-%m-%d')
    VARIABLE_M1=VARIABLE_M1[VARIABLE_M1.index>=from_date]
    VARIABLE_M4=VARIABLE_M4[VARIABLE_M4.index>=from_date]
    VARIABLE_M1.fillna(-99999.9999, inplace=True)
    VARIABLE_M4.fillna(-99999.9999, inplace=True)
    
    VARIABLE_M1=VARIABLE_M1.loc[pd.date_range(VARIABLE_M1.DATE.min(),VARIABLE_M1.DATE.max() ,freq="B").strftime('%Y-%m-%d')]
    VARIABLE_M4=VARIABLE_M4.loc[pd.date_range(VARIABLE_M4.DATE.min(),VARIABLE_M4.DATE.max() ,freq="B").strftime('%Y-%m-%d')]
    
    #없는 일자 저장해서 채워넣음
    TEMP_VARIABLE_M1=dbh.select_data('DRIFT_VARIABLE_M1',save_target_db)
    TEMP_VARIABLE_M4=dbh.select_data('DRIFT_VARIABLE_M4',save_target_db)
    TEMP_VARIABLE_META=dbh.select_data('DRIFT_VARIABLE_META',save_target_db)

    if len(TEMP_VARIABLE_M1[TEMP_VARIABLE_M1.VERSION_DATE==day])==0:
        dbh.save_data(VARIABLE_M1,'DRIFT_VARIABLE_M1',save_target_db)
    if len(TEMP_VARIABLE_M4[TEMP_VARIABLE_M4.VERSION_DATE==day])==0:
        dbh.save_data(VARIABLE_M4,'DRIFT_VARIABLE_M4',save_target_db)
    if len(TEMP_VARIABLE_META[TEMP_VARIABLE_META.VERSION_DATE==day])==0:
        dbh.save_data(IMP_VAR_META_day,'DRIFT_VARIABLE_META',save_target_db)