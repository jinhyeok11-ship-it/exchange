# -*- coding: utf-8 -*-
"""
###############################
0. 라이브러리 임포트
###############################
"""
import os
import glob
import pandas as pd
import numpy as np
import dlp
import time
import re
from datetime import datetime


## 환경변수 추가
import sys
sys.path.append('./src/common')
import DBHelper_AC as dbh
import ac_preprocess_util as prep


'''
##########################################################################################
# USDKRW TREND Plot DB적재 -- 클릭용 데이터 마트
# - 화면조회일(VIEW_DATE)를 기준으로 과거 20일의 실제 환율값과
# - 콤비네이션 모델(DCMB : M+1, M+4모델이 합성된)의 예측값 80SEQ를 병합하여 적재하는 코드
# * 예측값 조회 조건 : CORRECT_YN = 0 or 1
#   --> CORRECT_YN = 0 : TIMEDECAY 미적용 / CORRECT_YN = 1 : TIMEDECAY 적용
##########################################################################################
'''

"""
###########################################
1. 시스템 경로 및 주요 인자 설정
  - 날짜, 운영계/개발계, DB Import
###########################################
"""
#run_date = datetime.now().strftime('%Y-%m-%d')
# run_date = sys.argv[1]
run_date = sys.argv[1]   # 실행일자

##### 개발계/운영계 선택
## DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)
# target_db = 1 
target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)

if target_db == 1:
    chemvix_meta_path = sorted(glob.glob(dlp.dataset_paths['AML'] + '/ChemVIX_ABS/PRE/ChemVIX_ALL_META*'))[-1]
    df_input_path = sorted(glob.glob(dlp.dataset_paths['PREP'] + '/data/prep/*'))[-1]
    log_path = dlp.dataset_paths['LOG']
else:
    chemvix_meta_path = sorted(glob.glob(dlp.dataset_paths['AML_D'] + '/ChemVIX_ABS/PRE/ChemVIX_ALL_META*'))[-1]
    df_input_path = sorted(glob.glob(dlp.dataset_paths['PREP_D'] + '/data/prep/*'))[-1]
    log_path = dlp.dataset_paths['LOG_D']
    


####### 콤비네이션 모델 예측값 Import
DCMB_PRED_RSLT = dbh.select_data('DCMB_PRED_RSLT', target_db)
DCMB_PRED_RSLT = DCMB_PRED_RSLT.sort_values(['CORRECT_YN', 'PRED_DATE','PRED_TARGET_DATE','UPDATE_DATE'])
DCMB_PRED_RSLT = DCMB_PRED_RSLT.drop_duplicates(['CORRECT_YN', 'PRED_DATE','PRED_TARGET_DATE'],keep = 'last')

####### Target(원달러 환율 종가)값 Import
TARGET_DF = dbh.select_data('TARGET', 1)  
TARGET_DF = TARGET_DF.set_index('DATE')['USDKRW']


"""
###########################################
2. DB간 빈 데이터 확인 및 적재
###########################################
"""
####### 'USDKRW_TREND' 테이블의 빈 데이트 확인(수행일 확인)
USDKRW_TREND = dbh.select_data('USDKRW_TREND', target_db)
if USDKRW_TREND.shape[0] == 0:
    empty_dates = sorted(set(DCMB_PRED_RSLT['PRED_DATE']))
else:
    empty_dates = DCMB_PRED_RSLT[~DCMB_PRED_RSLT['PRED_DATE'].isin(USDKRW_TREND['VIEW_DATE'].drop_duplicates().values)]
    empty_dates = sorted(set(empty_dates['PRED_DATE']))

####### 테이블 적재
print(empty_dates)
CORRECT_YN_GUBUN = [2,1]
for correct_num in CORRECT_YN_GUBUN:
    print(f" CORRECT : {correct_num} Start")
    for loop_date in empty_dates:
        print(f"VIEW_DATE : {loop_date}")
        save_correct_yn = 0 if correct_num == 2 else 1
        VIEW_DATE = loop_date
        
        ## 조회일 기준 D-1일 까지 실제 환율 20SEQ 가져오기
        TARGET_PAST = TARGET_DF.loc[[x for x in TARGET_DF.index if x < VIEW_DATE]].iloc[-20:].reset_index() 
        TARGET_PAST['PRED_INDICATOR'] = 0
        
        ## 조회일 기준 예측값 80SEQ 가져오기
        PRED_RSLT_TEMP = DCMB_PRED_RSLT[(DCMB_PRED_RSLT['CORRECT_YN'] == correct_num) & (DCMB_PRED_RSLT['PRED_DATE'] == VIEW_DATE)].copy()
        PRED_RSLT_TEMP = PRED_RSLT_TEMP[['PRED_TARGET_DATE', 'PRED_VAL']]
        PRED_RSLT_TEMP['PRED_INDICATOR'] = 1
        
        ## Data Join
        JOIN_RSLT = pd.DataFrame(np.append(TARGET_PAST.values, PRED_RSLT_TEMP.values, axis = 0))
        JOIN_RSLT.columns = ['DATE','POINTS','PRED_INDICATOR']
        JOIN_RSLT['CORRECT_YN'] = save_correct_yn
        JOIN_RSLT['VIEW_DATE'] = VIEW_DATE
        JOIN_RSLT = JOIN_RSLT[['VIEW_DATE', 'CORRECT_YN', 'PRED_INDICATOR', 'DATE', 'POINTS']]
        
        ## Join된 데이터 적재
        dbh.save_data(JOIN_RSLT,'USDKRW_TREND', target_db, 20)
    print(f" CORRECT : {correct_num} DONE \n")
print("USDKRW TREND PLOT COM \n")


"""
######################################################
3. DQ 환율 중요변수 & 켐빅스 변수 모니터링 리스트 일배치
######################################################
"""

## CHEMVIX META 중에서 가장 최신 버전
# chemvix_meta_path = sorted(glob.glob(dlp.dataset_paths['AML'] + '/ChemVIX_ABS/PRE/ChemVIX_ALL_META*'))[-1]
chemvix_meta = pd.read_csv(chemvix_meta_path, index_col = 0)

## 이름 변경(CLOSE, VALUE 추가)
chemvix_meta['VAR_NAME_SEARCH'] = np.where((chemvix_meta['SRC'] == 'INFO_D')&(chemvix_meta['VAR_NAME'].str.contains('INFO\$CDS')), chemvix_meta['VAR_NAME'], 
                                     np.where(chemvix_meta['SRC'].isin(['INFO_D',  'INV_BONDS', 'INV_COMMODITIES', 'INV_CURRENCIES', 'INV_ETFS', 'INV_INDICES']), chemvix_meta['VAR_NAME'].str[:] + '_CLOSE', 
                                        np.where(chemvix_meta['SRC'].isin(['BOK_D', 'INT_DAILY', 'INT_DMPT']), chemvix_meta['VAR_NAME'], 
                                           np.where(chemvix_meta['SRC'].isin(['EIA_D', 'FRED_D', 'FRED_M']), chemvix_meta['VAR_NAME'].str[:] + '_VALUE', np.nan))))

dq_chemvix_list = chemvix_meta[(chemvix_meta['USE_YN']=='Y')&(chemvix_meta['VAR_NAME_SEARCH'].notnull())]

comp = re.compile('\_')
dq_chemvix_list['SITE'] = dq_chemvix_list['SRC'].apply(lambda x: comp.split(x)[0])
dq_chemvix_list['GUBUN'] = 'CHEMVIX'

## 인도 CDS 제외(241204)
dq_chemvix_list = dq_chemvix_list[dq_chemvix_list['VAR_NAME_SEARCH'] != 'INFO$CDS$IN']

## 영국 VIX는 존재하지 않으므로 제외(250408)
dq_chemvix_list = dq_chemvix_list[dq_chemvix_list['VAR_NAME_SEARCH'] != 'INV$VFTSE_CLOSE']

varmeta = dbh.select_data('VAR_META', 1)

## df_input 중에서 가장 최신 버전
# df_input_path = sorted(glob.glob(dlp.dataset_paths['PREP'] + '/data/prep/*'))[-1]
df_input_m1_path = sorted(glob.glob(df_input_path + '/df_input_M+1*'))[-1]
df_input_m4_path = sorted(glob.glob(df_input_path + '/df_input_M+4*'))[-1]
df_input_m1 = pd.read_csv(df_input_m1_path, index_col = 0)
df_input_m4 = pd.read_csv(df_input_m4_path, index_col = 0)



comp = re.compile('\^')

## dq_input_m1 만들기
dq_input_m1 = pd.DataFrame()
for col in df_input_m1.columns.tolist():
    tmp_dict = {}
    tmp_dict['GUBUN'] = 'M+1'
    
    if 'GDELT' in col:
        col_name = comp.split(col)[0]
        
        if '^VOLTON' in col:
            tmp_dict['VAR_NAME_SEARCH'] = [col_name + '_ARTVOL', col_name + '_TONE']
            tmp_dict['SITE'] = ['GDELT', 'GDELT']
            tmp_dict['FREQ'] = ['D', 'D']
            
        elif '^POLTON' in col:
            tmp_dict['VAR_NAME_SEARCH'] = [col_name + '_POLARITY', col_name + '_TONE']
            tmp_dict['SITE'] = ['GDELT', 'GDELT']
            tmp_dict['FREQ'] = ['D', 'D']

        elif '^VOLPOL' in col:
            tmp_dict['VAR_NAME_SEARCH'] = [col_name + '_ARTVOL', col_name + '_POLARITY']
            tmp_dict['SITE'] = ['GDELT', 'GDELT']
            tmp_dict['FREQ'] = ['D', 'D']
            
        else:
            tmp_dict['VAR_NAME_SEARCH'] = [col]
            tmp_dict['SITE'] = ['GDELT']
            tmp_dict['FREQ'] = ['D']
        
        dq_input_m1 = pd.concat([dq_input_m1, pd.DataFrame(tmp_dict, columns=tmp_dict.keys())])
        
    else:
        col_name = comp.split(col)[0]
        tmp_dict['VAR_NAME_SEARCH'] = col_name

        tmp_dict['SITE'] = varmeta.loc[varmeta['VAR_NAME'] == re.split('\_', col_name)[0], 'SRC1'].values[0]
        tmp_dict['FREQ'] = varmeta.loc[varmeta['VAR_NAME'] == re.split('\_', col_name)[0], 'FREQ'].values[0]

        dq_input_m1 = pd.concat([dq_input_m1, pd.DataFrame([tmp_dict], columns=tmp_dict.keys())])

dq_input_m1 = dq_input_m1.reset_index(drop=True)


## dq_input_m1 만들기
dq_input_m4 = pd.DataFrame()
for col in df_input_m4.columns.tolist():
    tmp_dict = {}
    tmp_dict['GUBUN'] = 'M+4'
    
    if 'GDELT' in col:
        col_name = comp.split(col)[0]
        
        if '^VOLTON' in col:
            tmp_dict['VAR_NAME_SEARCH'] = [col_name + '_ARTVOL', col_name + '_TONE']
            tmp_dict['SITE'] = ['GDELT', 'GDELT']
            tmp_dict['FREQ'] = ['D', 'D']
            
        elif '^POLTON' in col:
            tmp_dict['VAR_NAME_SEARCH'] = [col_name + '_POLARITY', col_name + '_TONE']
            tmp_dict['SITE'] = ['GDELT', 'GDELT']
            tmp_dict['FREQ'] = ['D', 'D']

        elif '^VOLPOL' in col:
            tmp_dict['VAR_NAME_SEARCH'] = [col_name + '_ARTVOL', col_name + '_POLARITY']
            tmp_dict['SITE'] = ['GDELT', 'GDELT']
            tmp_dict['FREQ'] = ['D', 'D']
            
        else:
            tmp_dict['VAR_NAME_SEARCH'] = [col]
            tmp_dict['SITE'] = ['GDELT']
            tmp_dict['FREQ'] = ['D']
        
        dq_input_m4 = pd.concat([dq_input_m4, pd.DataFrame(tmp_dict, columns=tmp_dict.keys())])
        
    else:
        col_name = comp.split(col)[0]
        tmp_dict['VAR_NAME_SEARCH'] = col_name

        tmp_dict['SITE'] = varmeta.loc[varmeta['VAR_NAME'] == re.split('\_', col_name)[0], 'SRC1'].values[0]
        tmp_dict['FREQ'] = varmeta.loc[varmeta['VAR_NAME'] == re.split('\_', col_name)[0], 'FREQ'].values[0]

        dq_input_m4 = pd.concat([dq_input_m4, pd.DataFrame([tmp_dict], columns=tmp_dict.keys())])

dq_input_m4 = dq_input_m4.reset_index(drop=True)

## 저장
dq_final_list = pd.concat([dq_input_m1, dq_input_m4])
dq_final_list = pd.concat([dq_final_list, dq_chemvix_list[['GUBUN', 'VAR_NAME_SEARCH', 'SITE', 'FREQ']]]).reset_index(drop=True)
dq_final_list = dq_final_list.drop_duplicates()
dq_final_list.to_csv(log_path+'/meta/fx_dq_main_variables.csv', encoding='cp949')


# comp = re.compile('\^')

# ## dq_input_m1 만들기
# dq_input_m1 = pd.DataFrame()
# for col in df_input_m1.columns.tolist():
#     tmp_dict = {}
#     col_name = comp.split(col)[0]
    
#     tmp_dict['GUBUN'] = 'M+1'
#     tmp_dict['VAR_NAME_SEARCH'] = col_name
#     tmp_dict['SITE'] = varmeta.loc[varmeta['VAR_NAME'] == re.split('\_', col_name)[0], 'SRC1'].values[0]
#     tmp_dict['FREQ'] = varmeta.loc[varmeta['VAR_NAME'] == re.split('\_', col_name)[0], 'FREQ'].values[0]
    
#     dq_input_m1 = pd.concat([dq_input_m1, pd.DataFrame([tmp_dict], columns=tmp_dict.keys())])

# dq_input_m1 = dq_input_m1.reset_index(drop=True)

# ## dq_input_m4 만들기
# dq_input_m4 = pd.DataFrame()
# for col in df_input_m4.columns.tolist():
#     tmp_dict = {}
#     col_name = comp.split(col)[0]
    
#     tmp_dict['GUBUN'] = 'M+4'
#     tmp_dict['VAR_NAME_SEARCH'] = col_name
#     tmp_dict['SITE'] = varmeta.loc[varmeta['VAR_NAME'] == re.split('\_', col_name)[0], 'SRC1'].values[0]
#     tmp_dict['FREQ'] = varmeta.loc[varmeta['VAR_NAME'] == re.split('\_', col_name)[0], 'FREQ'].values[0]
    
#     dq_input_m4 = pd.concat([dq_input_m4, pd.DataFrame([tmp_dict], columns=tmp_dict.keys())])

# dq_input_m4 = dq_input_m4.reset_index(drop=True)

# ## 저장
# dq_final_list = pd.concat([dq_input_m1, dq_input_m4])
# dq_final_list = pd.concat([dq_final_list, dq_chemvix_list[['GUBUN', 'VAR_NAME_SEARCH', 'SITE', 'FREQ']]]).reset_index(drop=True)
# dq_final_list = dq_final_list.drop_duplicates()
# dq_final_list.to_csv(log_path+'/meta/fx_dq_main_variables.csv', encoding='cp949')
