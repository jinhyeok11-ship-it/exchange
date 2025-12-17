# -*- coding: utf-8 -*-
import sys
import dlp
import pandas as pd
import datetime as dt 
from functools import reduce

import time
import os
import csv
import glob

import requests
from bs4 import BeautifulSoup 
import json
from urllib.request import urlopen
import warnings
warnings.filterwarnings(action='ignore')

sys.path.append('./src/common')
import DBHelper_AC as dbh


dt_format = '%Y-%m-%d'
dt_format_short = "%Y%m%d"

### Path 및 Date 선언
today = dt.datetime.today().strftime(dt_format) #'2022-11-22' 
END_DATE = dt.datetime.today().strftime(dt_format_short) #'20221122' 
START_DATE = (dt.datetime.today() - dt.timedelta(days=40)).strftime(dt_format_short) #'20221122'기준 40일 전 
END_MONTH = dt.datetime.today().strftime("%Y%m") #'202211'
START_MONTH = (dt.datetime.today() - dt.timedelta(days=40)).strftime("%Y%m") #'202210'


path_RAW = dlp.dataset_paths['RAW']+'/data/'
path_KOREX = f'{path_RAW}KOREX/' #raw data file storage

key = 'MVDFXN36OYZO1ZZCF3G5' # 최진혁책임

### BOK Function
# 변수명으로 api호출
def GetEcosDataBySearchName(search, Begdate, Enddate):
    params=search.split('$')
    
    if len(params) > 3:
        stat_code = params[0]
        item_code = '/'.join(params[1:-1])
        freq = params[-1]
    else:
        stat_code = params[0]
        item_code = params[1]
        freq = params[2]
    column_nm = 'BOK$' + search
    url='http://ecos.bok.or.kr/api/StatisticSearch/MVDFXN36OYZO1ZZCF3G5/xml/kr/1/100000/%s/%s/%s/%s/%s' %(stat_code,freq, Begdate, Enddate,item_code)   #113Y001/DD/20210101/20211231/"
    #url='http://ecos.bok.or.kr/api/StatisticSearch/{key}/xml/kr/1/100000/%s/%s/%s/%s/%s' %(stat_code,freq, Begdate, Enddate,item_code)   #113Y001/DD/20210101/20211231/"
    df_result = pd.DataFrame()
    response = requests.get(url)
    
    if response.status_code==200:
        start = time.time()
        try:            
            xml = BeautifulSoup(response.text, 'xml')
            ecos = xml.find_all("row")
            df_result = ValueParser(ecos)
            # 데이터 시계열 수집
            df_result = df_result.rename(columns = {'TIME': 'DATE','DATA_VALUE':column_nm}, inplace = False)
            time.sleep(1)
        except Exception as e:
            print(str(e))
        end = time.time()
        print(f"GetEcosData : {end - start:.5f} sec")
        
    return df_result    

def ValueParser(Contents):
    raw = []
    for node in Contents:       
        n_date = node.find("TIME").text
        n_value = node.find("DATA_VALUE").text  
        raw.append({"TIME":n_date ,"DATA_VALUE":n_value})
    
    df_result=pd.DataFrame(raw, columns=["TIME" ,"DATA_VALUE"])
    
    return df_result

# 변수목록 가져와서 원장별 수집
def GetEcosData(codes, start_date, end_date):
    df_list = list()

    start = time.time()
    for i in codes.index:    
         
        df_merge = pd.DataFrame()
        search=codes['VAR_NAME_SEARCH'][i]        
        
        df_tmp = GetEcosDataBySearchName(search,start_date,end_date) 
        df_list.append(df_tmp)
    end = time.time()
    print(f"GetEcosData : {end - start:.5f} sec")
    
    return df_list

### Save Function
def bulk_update_merge(BULK, UPDATE, today):
    df_b = BULK.copy()
    df_u = UPDATE.copy()

    df_b = df_b.loc[df_b.index < today]

    lv_idx = df_b.apply(pd.Series.last_valid_index)
    lv_idx.name = 'last'

    # last_dates 계산 전에 미래값은 전부 제거해야함
    rslt = pd.DataFrame()
    for i in range(len(lv_idx)):
        var_name = lv_idx.index[i]
        ld = lv_idx.values[i]
        upd = None
        if var_name in df_u.columns:
            if len(df_u[var_name].dropna()) == 0:
                prev = df_b[var_name][:]
            else:              
                if ld != None and df_u[var_name].dropna().index.min() <= ld:
                    index_date = list(df_u[var_name].dropna().index)
                    ld_next_date = list(filter(lambda x: x >= ld, index_date))
                    if len(ld_next_date) != 0:
                        ld_next_date = index_date.index(min(ld_next_date))
                    else:
                        ld_next_date = 0
                else:
                    ld_next_date = 0
                upd = df_u[var_name].dropna().iloc[ld_next_date:]
                prev = df_b[var_name][:ld].dropna()
        else:
            upd = None
            prev = df_b[var_name][:].dropna()

        merge = pd.concat([prev, upd], axis = 0)
        merge = merge[~merge.index.duplicated(keep = 'last')]
        merge.dropna(inplace = True)
        merge.name = var_name
        rslt = pd.merge(rslt, merge, how = 'outer',left_index = True, right_index = True)
    return rslt

def create_daily_dir(path_korex, today):    
    cur_ver = 'v'+today
    upd_path = os.path.join(path_korex, cur_ver+'/UPDATE')
    bul_path = os.path.join(path_korex, cur_ver+'/BULK')
    if not os.path.exists(upd_path):
        os.makedirs(upd_path)
    if not os.path.exists(bul_path):
        os.makedirs(bul_path)

def create_daily_bok_bulk(path_korex, today):
    cur_ver = 'v'+today

    path_today = os.path.join(path_korex, cur_ver)    

    versions = [f.split("/v")[-1] for f in glob.glob(path_korex+"/v*")]  
    
    update_dict = {}
    update_file_names = sorted([f.split(cur_ver+"/UPDATE/")[1].split('UPDATE_')[1].split('_v')[0] for f in glob.glob(path_today + "/UPDATE/UPDATE*.csv")])
    update_path_names = sorted([f.split(cur_ver+"/UPDATE/")[1] for f in glob.glob(path_today + "/UPDATE/UPDATE*.csv")])
    
    # 가장 최근 Bulk 파일을 찾아 Update 파일과 매칭
    bulk_path_names = list()
    for i in range(len(update_file_names)):
        file_name = update_file_names[i]
        file_list = sorted(glob.glob(path_korex+'*/BULK/BULK_{}_v*.csv'.format(file_name)),reverse=True) 
        if len(file_list)>0:
            bulk_path_names.append(file_list[0])   
        update_dict[update_file_names[i]] = [bulk_path_names[i], update_path_names[i]] # [BOK_D , Bulk_Path, Update_file_name]       
 
    # Update File이 존재하는 목록만 Bulk생성
    for k in update_dict:    
        bulk_path= update_dict[k][0]
        update_path= update_dict[k][1]
        prev = pd.read_csv(bulk_path)
        prev = prev.rename(columns={'Date':'DATE'}, inplace=False)
        prev.sort_values('DATE', inplace = True)
        prev = prev.set_index('DATE')

        update = pd.read_csv(path_today+'/UPDATE/'+update_path)
        update.sort_values('DATE', inplace = True)
        if 'Unnamed: 0' in update.columns :
            update.drop('Unnamed: 0', axis = 1, inplace =True) 
        update = update.set_index('DATE')

        merge = bulk_update_merge(prev, update,today)         
            
        print(path_today+'/BULK/BULK_'+k+'_v'+today+'.csv')
        merge.to_csv(path_today+'/BULK/BULK_'+k+'_v'+today+'.csv', encoding= "CP949")    

var_meta = dbh.select_data('VAR_META', 1)

bok_meta = var_meta[var_meta.SRC1 == 'BOK']
bok_d = bok_meta.loc[bok_meta.SRC2 == 'D']
bok_d = bok_d.reset_index(drop=True) 
bok_m = bok_meta.loc[bok_meta.SRC2 == 'M']
bok_m = bok_m.reset_index(drop=True) 

### Set Business dates list
df_dd_all = pd.DataFrame()
dd_list = pd.date_range(start = START_DATE, end = END_DATE, freq = 'B')
df_dd_all['DATE'] = dd_list.strftime(dt_format_short)

df_mm_all = pd.DataFrame()
mm_list = pd.date_range(start = START_MONTH+'01', end = END_DATE, freq = 'BMS')
df_mm_all['yyyymmdd'] = mm_list.strftime(dt_format_short) ## merge 이후 Date 컬럼
df_mm_all['DATE'] = mm_list.strftime("%Y%m")   

# ## 검색명으로 당일 데이터 가져오기
# ## 검색명 : Stat_code + Item_code(s) + Frequency 

# 일별별 데이터는 검색조건 YYYYMMDD으로 조회
df_list = GetEcosData(bok_d, START_DATE, END_DATE)
df_dd = [ df for df in df_list if len(df) != 0 ]

df_dd_temp = reduce(lambda df1, df2: pd.merge(df1, df2, on='DATE', how='outer'), df_dd)
df_dd_all =  pd.merge(df_dd_all, df_dd_temp, on='DATE', how='outer')
df_dd_all.DATE = pd.to_datetime(df_dd_all.DATE, format = dt_format)
df_dd_all = df_dd_all.sort_values(by='DATE')
df_dd_all.set_index('DATE')

# 월별 데이터는 검색조건 YYYYMM으로 조회
df_list = GetEcosData(bok_m, START_MONTH, END_MONTH)
df_mm = [ df for df in df_list if len(df) != 0 ]

df_all_temp = reduce(lambda df1,df2: pd.merge(df1, df2, on='DATE', how='outer'), df_mm)
df_mm_all =  pd.merge(df_mm_all, df_all_temp, on='DATE', how='outer')
df_mm_all.drop('DATE', axis = 1, inplace =True) 
df_mm_all = df_mm_all.rename(columns = {'yyyymmdd': 'DATE'}, inplace = False)
df_mm_all.DATE = pd.to_datetime(df_mm_all.DATE, format = dt_format)
df_mm_all = df_mm_all.sort_values(by='DATE')
df_mm_all.set_index('DATE')


### Save Crawling Datas
create_daily_dir(path_KOREX, today)

UPDATE_PATH = path_KOREX+"v"+str(today)

df_mm_all.to_csv(UPDATE_PATH+'/UPDATE/UPDATE_BOK_M_v'+today+'.csv', encoding = "CP949")
df_dd_all.to_csv(UPDATE_PATH+'/UPDATE/UPDATE_BOK_D_v'+today+'.csv', encoding = "CP949")

create_daily_bok_bulk(path_KOREX, today)
