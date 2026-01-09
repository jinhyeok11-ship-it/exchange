#!/usr/bin/env python
# coding: utf-8

'''
해당 파일은 Crack 가격 예측을 목적으로 활용되는 데이터들을 업데이트 하기 위한 코드다.
이번 과제에서 새로 생성한 CrackFunction.py 파일을 사용한다.
'''

##### 01. package 불러오기
import sys


from datetime import datetime as dt
from datetime import timedelta
from dateutil.relativedelta import relativedelta

from glob import glob
import pandas as pd
import dlp
import os
import shutil
from pathlib import Path
import time
import sys

from crack_packages import DBOpenCrack
from crack_packages import crawling_function_gdelt
from crack_packages.CrackFunction import *
from eyai import util as ut

import multiprocessing
import time

##### 01. 코드 수행일
lastest = sorted(glob.glob(dlp.dataset_paths['BULKDATA']+'/data/COMMON/v*'))[-1]
today = lastest.split('/')[-1].replace('v','')

start = dt.today()


create_daily_dir(TODAY = today)

##### 02. load_crawler : 코드 수행일 전날 BULK Data copy 
load_crawler(TODAY = today)

##### 03. load_rpa : RPA Data 코드 수행일 Update 폴더에 저장
load_rpa(TODAY = today)

##### 04. Internal 데이터 원본과 구분하기 위해서 UPDATE_RAW_INT(원본 파일) / UPDATE_INT(크랙 사용 파일)
####### DMPT(컬럼명이 MOPJS로 되어있어 컬럼명 CRACK에 맞게끔 변경 필요)
dmpt_file_name = f'{dlp.dataset_paths["BULKDATA"]}/data/CRACK/v{today}/UPDATE/UPDATE_RAW_INT_DMPT_v{today}.csv'
dmpt_file_lst = glob.glob(dmpt_file_name)

if len(dmpt_file_lst) > 0:
    raw_dmpt, df_int_dmpt = convert_crack_to_mopj(file_name=dmpt_file_name, source='DMPT')
    df_int_dmpt.to_csv(f'{dlp.dataset_paths["BULKDATA"]}/data/CRACK/v{today}/UPDATE/UPDATE_INT_DMPT_v{today}.csv', index=False, encoding='utf-8-sig')
    print(f">> {dmpt_file_name} 업데이트 완료")
else:
    print(f">> {dmpt_file_name} 업데이트 파일 없음")

####### DAILY
daily_file_name = f'{dlp.dataset_paths["BULKDATA"]}/data/CRACK/v{today}/UPDATE/UPDATE_RAW_INT_DAILY_v{today}.csv'
daily_file_lst = glob.glob(daily_file_name)

if len(daily_file_lst) > 0:
    df_int_daily = pd.read_csv(daily_file_name)
    df_int_daily.to_csv(daily_file_name.replace('UPDATE_RAW_INT','UPDATE_INT'), index=False, encoding='utf-8-sig')
    print(f">> {daily_file_name} 업데이트 완료")
else:
    print(f">> {daily_file_name} 업데이트 파일 없음")
    



##### 05. BULK + UPDATE
raw_list = ['MV_M', 'MV_D',
            'GDELT_GKG_D', 'GDELT_TV_D',
            'EIA_D', 'EIA_W', 'EIA_Q', 'EIA_M',
            'FRED_D', 'FRED_W', 'FRED_M', 'FRED_Q',
            'INV_BONDS', 'INV_CERTIFICATES', 'INV_COMMODITIES', 'INV_CURRENCIES', 'INV_ETFS', 'INV_FUNDS', 'INV_FXFUTURES', 'INV_INDICES', 'INV_STOCKS',
            'PIRA_M', 'SHIP_D',
            'INT_DAILY', 'INT_DMPT'] 

for src in raw_list:
    if src.split('_')[0] in ['EIA','FRED','GDELT','INV','MV']:
        FOLDER = 'COMMON'
    else:
        FOLDER = 'CRACK'
    BULK = pd.read_csv(dlp.dataset_paths['BULKDATA']+f"/data/{FOLDER}/v{today}/BULK/BULK_{src}_v{today}.csv")
    BULK.drop([c for c in BULK.columns if 'Unnamed' in c], axis=1, inplace=True, errors='ignore')
    BULK.rename(columns={'DATE': 'Date'}, inplace=True)
    BULK = filter_meta(src1=src.split('_')[0], src2=src.split('_')[1], df=BULK)
    
    ## internal data 전날 포함하여 불러오기
    if src in ['INT_DAILY', 'INT_DMPT']:
        UPDATE_FILE_LST_INV = glob.glob(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/UPDATE/UPDATE_{src}_v*.csv')
#         UPDATE_FILE_LST_INV = glob.glob(dlp.dataset_paths['BULKDATA']+f'/data/TEST/{FOLDER}/v{today}/UPDATE/UPDATE_{src}_v*.csv') ## TEST용
        inv_min_date = (pd.to_datetime(today) - BDay(1)).strftime('%F')
        UPDATE_FILE_LST_INV = sorted(list(filter(lambda x: x.split('_')[-1].split('.')[0].replace('v','') >= inv_min_date, UPDATE_FILE_LST_INV)))
        print(len(UPDATE_FILE_LST_INV))
        if len(UPDATE_FILE_LST_INV) != 0:
            UPDATE_INV = []
            for inv_file_update_name in UPDATE_FILE_LST_INV:
                print(f"> {inv_file_update_name}")
                update_data_inv = pd.read_csv(inv_file_update_name)
                update_data_inv = update_data_inv[update_data_inv['Date']<=today]
                UPDATE_INV.append(update_data_inv)
            
            if len(UPDATE_INV) >= 2:                            
                df_b_inv = UPDATE_INV[0].copy()
                df_u_inv = UPDATE_INV[1].copy()

                df_u_inv.set_index('Date', inplace = True)
                df_b_inv.set_index('Date', inplace = True)

                df_u_inv.sort_values('Date', inplace = True)
                df_b_inv.sort_values('Date', inplace = True)

                df_b_inv = df_b_inv.loc[df_b_inv.index < today]

                lv_idx_inv = df_b_inv.apply(pd.Series.last_valid_index)
                lv_idx_inv.name = 'last'

                idx_inv = list(range(len(lv_idx_inv)))

                tmp_inv = list(map(lambda i : update_func(df_b_inv, df_b_inv, lv_idx_inv, i), idx_inv))

                date_index_inv = pd.DataFrame({'Date': pd.date_range(UPDATE_INV[0]['Date'].min(), today, freq='D')})
                date_index_inv['Date'] = date_index_inv['Date'].apply(lambda x: x.strftime("%Y-%m-%d"))

                tmp_total_inv = []
                tmp_total_inv.append(date_index_inv)

                tmp_total_inv = tmp_total_inv + tmp_inv

                UPDATE_INV = reduce(lambda left,right: pd.merge(left,right, how = 'left',left_on = 'Date', right_index = True), tmp_total_inv)
            else:
                UPDATE_INV = UPDATE_INV[0]
                
            UPDATE_INV.sort_values('Date', inplace=True)
            UPDATE_INV.to_csv(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/UPDATE/UPDATE_{src}_v{today}.csv', index=False)
            # UPDATE_INV.to_csv(dlp.dataset_paths['BULKDATA']+f'/data/TEST/{FOLDER}/v{today}/UPDATE/UPDATE_{src}_v{today}.csv', index=False) ## TEST용
    UPDATE_FILE_LST = glob.glob(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/UPDATE/UPDATE_{src}_v{today}.csv')
    # UPDATE_FILE_LST = glob.glob(dlp.dataset_paths['BULKDATA']+f'/data/TEST/{FOLDER}/v{today}/UPDATE/UPDATE_{src}_v{today}.csv') ## TEST용
    
    if len(UPDATE_FILE_LST) != 0:
        UPDATE = pd.read_csv(UPDATE_FILE_LST[0])
        
        UPDATE.drop([c for c in UPDATE.columns if 'Unnamed' in c], axis=1, inplace=True, errors='ignore')
        UPDATE.rename(columns={'DATE': 'Date'}, inplace=True)
        
        
        UPDATE = filter_meta(src1=src.split('_')[0], src2=src.split('_')[1], df=UPDATE)
        
        df_b = BULK.copy()
        df_u = UPDATE.copy()

        df_u.set_index('Date', inplace = True)
        df_b.set_index('Date', inplace = True)

        df_u.sort_values('Date', inplace = True)
        df_b.sort_values('Date', inplace = True)

        df_b = df_b.loc[df_b.index < today]

        lv_idx = df_b.apply(pd.Series.last_valid_index)
        lv_idx.name = 'last'

        idx = list(range(len(lv_idx)))

        tmp = list(map(lambda i : update_func(df_b, df_u, lv_idx, i), idx))

        date_index = pd.DataFrame({'Date': pd.date_range(BULK['Date'].min(), today, freq='D')})
        date_index['Date'] = date_index['Date'].apply(lambda x: x.strftime("%Y-%m-%d"))

        tmp_total = []
        tmp_total.append(date_index)

        tmp_total = tmp_total + tmp

        BULK_UPDATE = reduce(lambda left,right: pd.merge(left,right, how = 'left',left_on = 'Date', right_index = True), tmp_total)
        
        BULK_UPDATE.sort_values('Date', inplace=True)
        BULK_UPDATE.drop_duplicates('Date', keep = 'last')
        BULK_UPDATE.to_csv(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/BULK/BULK_{src}_v{today}.csv', encoding='utf-8-sig', index=False)
        print(f'> BULK_{src} Data 업데이트 완료 ---------- {dt.today().strftime("%Y-%m-%d %H:%M:%S")}')
    else:
        print(f'> BULK_{src} Data 업데이트 내역 없음 ----- {dt.today().strftime("%Y-%m-%d %H:%M:%S")}')
        pass

##### 06. Target Data 업데이트
update_target_crack_brent(update=True)

end = dt.today()
print(">>>>>>>>>>> 1-2. 데이터 UPDATE 완료")
print(end - start)

