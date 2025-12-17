# -*- coding: utf-8 -*-
import sys
import dlp
import pandas as pd
import datetime as dt 
import time
import os
import csv
import glob
import warnings
warnings.filterwarnings(action='ignore')

sys.path.append('./src/common')
import DBHelper_AC as dbh


dt_format = '%Y-%m-%d'
dt_format_short = "%Y%m%d"
### Path 및 Date 선언
today = dt.datetime.today().strftime(dt_format)
today_short =dt.datetime.today().strftime(dt_format_short)

path_RAW = dlp.dataset_paths['RAW'] + '/data/'
path_KOREX = path_RAW+'KOREX/' #raw data file storage
path_RPA = dlp.dataset_paths['RPA']+'/data/'

### Define Function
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

def merge_data(df_bulk, df_update):    
    
    df_update.sort_values('DATE', inplace = True)
    df_bulk.sort_values('DATE', inplace = True)
    df_bulk = df_bulk.loc[df_bulk.index < VAR_VER]  
    d_list = pd.date_range(start = '20150101', end = TODAY)
    
    lv_idx = df_bulk.apply(pd.Series.last_valid_index)
    lv_idx.name = 'last'
    
    # last_dates 계산 전에 미래값은 전부 제거해야함
    df_list = list()   
 
    for i in range(len(lv_idx)):
        rslt = pd.DataFrame(index=d_list)
        var_name = lv_idx.index[i]
        ld = lv_idx.values[i]    
        bul = df_bulk[var_name][:ld]
        
        if var_name in df_update.columns :
            upd = df_update[var_name][ld:]     
            merge = pd.concat([bul, upd], axis = 0)   
        else :
            merge = bul       
        merge = merge.drop_duplicates()   
        rslt.loc[merge.index,var_name] = merge.values       
        
        df_list.append(rslt)

    df_rslt = pd.concat(df_list, axis=1)
    df_rslt.index.name='DATE'
    return df_rslt

### Get Bulk data
# ex. BULK_INFO_D_v2022-06-30.csv
file_list = sorted(glob.glob(path_KOREX+'*/BULK/BULK_INFO_D_v*.csv'),reverse=True)

if len(file_list)>0:
    bulk_path_name = file_list[0]  

bulk = pd.read_csv(bulk_path_name, encoding = 'cp949')

bulk = bulk.set_index('DATE')

### Create Today Directory
create_daily_dir(path_KOREX, today)

### Merge Data
cur_ver = 'v'+today

BULK_PATH = os.path.join(path_KOREX, cur_ver)
# RPA 데이터셋의 update 파일 목록 load
update_path_names = sorted(glob.glob(path_RPA+'*UPDATE_RAW_INFOMAX_*_{}.csv'.format(cur_ver)),reverse=True)
# bulk와 병합
try:
    bulk_tmp = bulk.copy()
    
    for i in range(len(update_path_names)):
        update_file = update_path_names[i]
        update = pd.read_csv(update_file, encoding = 'cp949')
        update = update.rename(columns={'Date':'DATE'}, inplace=False)
        update.sort_values('DATE', inplace = True)
        if 'Unnamed: 0' in update.columns :
            update.drop('Unnamed: 0', axis = 1, inplace =True) 
        update = update.set_index('DATE')       
        bulk_tmp = bulk_update_merge(bulk_tmp, update, today)
        print("Update File : "+update_file)
        
    bulk = bulk_tmp
except Exception as e:
        print("Merge Data Error : "+str(e))

### Save Data
print(BULK_PATH+'/BULK/BULK_INFO_D_'+cur_ver+'.csv')
bulk.to_csv(BULK_PATH+'/BULK/BULK_INFO_D_'+cur_ver+'.csv', encoding= "CP949")  
