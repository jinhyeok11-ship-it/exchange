#!/usr/bin/env python
# coding: utf-8

'''
해당 파일은 Crack 가격 예측을 목적으로 활용되는 데이터들을 수집하기 위한 코드다.
이번 과제에서 새로 생성한 CrackFunction.py 파일을 사용한다.
'''

import socket
print("IP Address(Internal) : ",socket.gethostbyname(socket.gethostname()))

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
##### 01. 폴더 생성
today = dt.today().strftime("%Y-%m-%d") ## 필요시 지정
create_daily_dir(TODAY = today)

start = dt.today()
pool = multiprocessing.Pool()

args_input_FRED = {'src1' : 'FRED', 'TODAY' : today}
args_input_EIA = {'src1' : 'EIA', 'TODAY' : today}
args_input_GDELT = {'src1' : 'GDELT', 'TODAY' : today}

ret1 = pool.map(multiprocessing_crawler, [args_input_FRED, args_input_EIA])
pool.close()
pool.join()

multiprocessing_crawler(args_input_GDELT)

end = dt.today()

print(">>>>>>>>>>> 1-1. 데이터 수집 완료")
print(end - start)


##### 02. BULK + UPDATE
start = dt.today()

##### 02-1. load_crawler : 코드 수행일 전날 BULK Data copy 
load_crawler(TODAY = today)

##### 02-2. load_rpa : RPA Data 코드 수행일 Update 폴더에 저장
load_rpa(TODAY = today)
##
raw_list = ['MV_M', 'MV_D',
            'GDELT_GKG_D', 'GDELT_TV_D',
            'EIA_D', 'EIA_W', 'EIA_Q', 'EIA_M',
            'FRED_D', 'FRED_W', 'FRED_M', 'FRED_Q',
            'INV_BONDS', 'INV_CERTIFICATES', 'INV_COMMODITIES', 'INV_CURRENCIES', 'INV_ETFS', 'INV_FUNDS', 'INV_FXFUTURES', 'INV_INDICES', 'INV_STOCKS',
            'PIRA_M', 'SHIP_D']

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
        
        if src != 'MV_M':
            BULK_UPDATE = bulk_update_merge(BULK, UPDATE, today)
        else:
            BULK_UPDATE = pd.concat([BULK, UPDATE], axis=0)
            BULK_UPDATE.sort_values('Date', inplace=True)
            BULK_UPDATE.reset_index(drop = True, inplace=True)

            date_index = pd.DataFrame({'Date': pd.date_range(BULK_UPDATE['Date'].min(), today, freq='D')})
            date_index['Date'] = date_index['Date'].apply(lambda x: x.strftime("%Y-%m-%d"))            
            
            BULK_UPDATE['Date'] = BULK_UPDATE['Date'].apply(lambda x: x[0:7]+'-01')
            
            bulk_update_lst = []
            bulk_update_lst.append(date_index)
            
            bulk_update_lst_col = list(map(lambda x : BULK_UPDATE[['Date', x]].dropna().drop_duplicates('Date', keep = 'last'), BULK_UPDATE.columns.to_list()[1:]))
            bulk_update_lst = bulk_update_lst + bulk_update_lst_col
            
            BULK_UPDATE = reduce(lambda left,right: pd.merge(left,right, how = 'left',left_on = 'Date', right_on = 'Date'), bulk_update_lst)
                    
        BULK_UPDATE.sort_values('Date', inplace=True)
        BULK_UPDATE.drop_duplicates('Date', keep = 'last', inplace=True)
        BULK_UPDATE.to_csv(dlp.dataset_paths['BULKDATA']+f'/data/{FOLDER}/v{today}/BULK/BULK_{src}_v{today}.csv', encoding='utf-8-sig', index=False)

        print(f'> BULK_{src} Data 업데이트 완료 ---------- {dt.today().strftime("%Y-%m-%d %H:%M:%S")}')
    else:
        print(f'> BULK_{src} Data 업데이트 내역 없음 ----- {dt.today().strftime("%Y-%m-%d %H:%M:%S")}')
        pass

end = dt.today()

print(">>>>>>>>>>> 1-2. BULK + UPDATE 완료")
print(end - start)

    
