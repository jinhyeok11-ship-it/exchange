#!/usr/bin/env python
# coding: utf-8

'''
해당 파일은 Crack 가격 예측을 목적으로 활용되는 데이터들을 업데이트 하기 위한 코드다.
이번 과제에서 새로 생성한 CrackFunction.py 파일을 사용한다.
'''

##### 01. package 불러오기
import sys
# sys.path.append('/project/work/CRACK/')
# sys.path.append('/project/work/CRACK/packages')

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

##### 04. Internal 데이터 원본과 구분하기 위해서 UPDATE_RAW_INT(원본 파일) / UPDATE_INT(크랙 사용 파일)
####### DMPT(컬럼명이 MOPJS로 되어있어 컬럼명 CRACK에 맞게끔 변경 필요)
dmpt_file_name = f'{dlp.dataset_paths["BULKDATA"]}/data/CRACK/v*/UPDATE/UPDATE_RAW_INT_DMPT_v*.csv'
dmpt_file_lst = glob.glob(dmpt_file_name)
dmpt_min_date = (pd.to_datetime(today) - BDay(1)).strftime('%F')

dmpt_file_lst = sorted(list(filter(lambda x: x.split('_')[-1].split('.')[0].replace('v','') >= dmpt_min_date and x.split('_')[-1].split('.')[0].replace('v','') <= today, dmpt_file_lst)))
try:
    if len(dmpt_file_lst) > 0:
        df_int_dmpt_lst = []
        for dmpt_file in dmpt_file_lst:
            raw_dmpt, df_int_dmpt = convert_crack_to_mopj(file_name=dmpt_file, source='DMPT')
            df_int_dmpt_lst.append(df_int_dmpt)

        if len(df_int_dmpt_lst) > 1:
            BULK_UPDATE = bulk_update_merge(df_int_dmpt_lst[0], df_int_dmpt_lst[1], today)
            BULK_UPDATE.sort_values('Date', inplace=True)
        else:
            BULK_UPDATE = df_int_dmpt_lst[0]    

        BULK_UPDATE.to_csv(f'{dlp.dataset_paths["BULKDATA"]}/data/CRACK/v{today}/UPDATE/UPDATE_INT_DMPT_v{today}.csv', index=False, encoding='utf-8-sig')
        update_date = ', '.join(list(map(lambda x: x.split('_')[-1].replace('.csv',''), dmpt_file_lst)))
        print(f">> UPDATE_RAW_INT_DMPT {update_date} 업데이트 완료")
    else:
        print(">> UPDATE_RAW_INT_DMPT 업데이트 파일 없음")

except Exception as e:
    print(e) 
###### DAILY
daily_file_name = f'{dlp.dataset_paths["BULKDATA"]}/data/CRACK/v*/UPDATE/UPDATE_RAW_INT_DAILY_v*.csv'
daily_file_lst = glob.glob(daily_file_name)
daily_min_date = (pd.to_datetime(today) - BDay(1)).strftime('%F')

daily_file_lst = sorted(list(filter(lambda x: x.split('_')[-1].split('.')[0].replace('v','') >= daily_min_date and x.split('_')[-1].split('.')[0].replace('v','') <= today, daily_file_lst)))

try:
    if len(daily_file_lst) > 0:
        df_int_daily_lst = []
        for daily_file in daily_file_lst:
            df_int_daily = pd.read_csv(daily_file)
            df_int_daily_lst.append(df_int_daily)

        if len(df_int_daily_lst) > 1:
            BULK_UPDATE = bulk_update_merge(df_int_daily_lst[0], df_int_daily_lst[1], today)
            BULK_UPDATE.sort_values('Date', inplace=True)

        else:
            BULK_UPDATE = df_int_daily_lst[0]    

        BULK_UPDATE.to_csv(f'{dlp.dataset_paths["BULKDATA"]}/data/CRACK/v{today}/UPDATE/UPDATE_INT_DAILY_v{today}.csv', index=False, encoding='utf-8-sig')
        update_date = ', '.join(list(map(lambda x: x.split('_')[-1].replace('.csv',''), daily_file_lst)))
        print(f">> UPDATE_RAW_INT_DAILY {update_date} 업데이트 완료")
    else:
        print(">> UPDATE_RAW_INT_DAILY 업데이트 파일 없음")

except Exception as e:
    print(e) 
##### 05. BULK + UPDATE
raw_list = ['PIRA_M', 'SHIP_D',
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
    
    UPDATE_FILE_LST = glob.glob(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/UPDATE/UPDATE_{src}_v{today}.csv')
    
    if len(UPDATE_FILE_LST) != 0:
        UPDATE = pd.read_csv(UPDATE_FILE_LST[0])
        
        UPDATE.drop([c for c in UPDATE.columns if 'Unnamed' in c], axis=1, inplace=True, errors='ignore')
        UPDATE.rename(columns={'DATE': 'Date'}, inplace=True)
        
        UPDATE = UPDATE[['Date']+list(filter(lambda x: x in BULK.columns.to_list()[1:], UPDATE.columns.to_list()[1:]))]        
        
         # UPDATE 데이터 크롤링 정상 실행 여부 확인
        check_crawling_src(UPDATE,FOLDER,today,src,update=True)       
        
        UPDATE = filter_meta(src1=src.split('_')[0], src2=src.split('_')[1], df=UPDATE)

        BULK_UPDATE = bulk_update_merge(BULK, UPDATE, today)
        
        BULK_UPDATE.sort_values('Date', inplace=True)
        BULK_UPDATE.drop_duplicates('Date', keep = 'last')
        BULK_UPDATE.to_csv(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/BULK/BULK_{src}_v{today}.csv', encoding='utf-8-sig', index=False)

        print(f'> BULK_{src} Data 업데이트 완료 ---------- {dt.today().strftime("%Y-%m-%d %H:%M:%S")}')
    else:
        print(f'> BULK_{src} Data 업데이트 내역 없음 ----- {dt.today().strftime("%Y-%m-%d %H:%M:%S")}')
        pass

##### 06. 중요 변수 수집 결과 확인
df_imp = check_imp_var(today)

##### 07. Target Data 업데이트
update_target_crack_brent_2(update=True)

end = dt.today()
print(">>>>>>>>>>> 1-2. 데이터 UPDATE 완료")
print(end - start)

 