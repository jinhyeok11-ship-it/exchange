# -*- coding: utf-8 -*-
import os
import torch
import glob
import pandas as pd
import numpy as np
import dlp
from datetime import datetime
from pandas.tseries.offsets import BDay
from scipy.stats import norm

## 환경변수 추가
import sys
sys.path.append('./src/common')

import ac_preprocess_util as prep
import DBHelper_AC as dbh
from Var_func import calculate, rule, corr_df_calc, anomy_replace, estimate, sampling, sampling_2, assess_model

today_real = datetime.today().strftime("%Y-%m-%d")
today =  sys.argv[1]
target_db = int(sys.argv[2])

if target_db == 1:
    ## data import path from bulk
    path_RAW = dlp.dataset_paths['RAW']+'/data/'               # datasets : 환율 target
    path_prep = dlp.dataset_paths['PREP']+'/data/'

    ## target Log path
    path_LOG_opr = dlp.dataset_paths['LOG'] +'/opr/'
    path_LOG_today =path_LOG_opr+ today_real+'/'
    path_LOG_opr_today = '{}{}/'.format(path_LOG_today,today)
    path_LOG_opr_today_target = '{}target/'.format(path_LOG_opr_today)

    os.makedirs(path_LOG_today, exist_ok = True)
    os.makedirs(path_LOG_opr_today, exist_ok = True)
    os.makedirs(path_LOG_opr_today_target, exist_ok = True)

    ## Dtarget path
    dtarget_path = dlp.dataset_paths['AML']+f'/data/opr/{today}'
    os.makedirs(dtarget_path, exist_ok = True)
    
else:
    ## data import path from bulk
    path_RAW = dlp.dataset_paths['RAW']+'/data/'               # datasets : 환율 target
    path_prep = dlp.dataset_paths['PREP_D']+'/data/'

    ## target Log path
    path_LOG_opr = dlp.dataset_paths['LOG_D'] +'/opr/'
    path_LOG_today =path_LOG_opr+ today_real+'/'
    path_LOG_opr_today = '{}{}/'.format(path_LOG_today,today)
    path_LOG_opr_today_target = '{}target/'.format(path_LOG_opr_today)

    os.makedirs(path_LOG_today, exist_ok = True)
    os.makedirs(path_LOG_opr_today, exist_ok = True)
    os.makedirs(path_LOG_opr_today_target, exist_ok = True)

    ## Dtarget path
    dtarget_path = dlp.dataset_paths['AML_D']+f'/data/opr/{today}'
    os.makedirs(dtarget_path, exist_ok = True)
        

'''
################################################
## 환율 종가 적재
################################################
'''

target_name_org = 'BOK$731Y003$0000003$D'
target_name = 'USDKRW'
## 최신 bulk 찾아오도록

latest = sorted(glob.glob(path_RAW+'KOREX/v{}/BULK/BULK_BOK_D_v{}.csv'.format('*','*')))[-1]
latest_ver = latest.split('_v')[-1].split('.')[0]

target_prep = pd.read_csv(latest,index_col = 0).loc[:,target_name_org]
date_index = pd.DataFrame(index = pd.date_range(start = target_prep.index[0], end = today_real, freq = 'b').strftime('%Y-%m-%d'))
target = pd.merge(date_index, target_prep, left_index = True, right_index = True, how = 'left')
target = target.interpolate(how = 'cubic')
target = target.bfill()
target = target.ffill()
target.columns = [target_name]

shift_len = [20,80]
for shift in shift_len:
    target[f'{target_name}_CHGRAT{shift}'] = target[target_name].shift(shift)
    target[f'{target_name}_CHGRAT{shift}'] = list(map(lambda x, y: (x - y) / y, target[target_name].values,  target[f'{target_name}_CHGRAT{shift}'].values))


target = prep.get_macd(target)
target['MACD_SIGNAL'] = list(map(lambda x, y: 0 if x==y else 1, target.MACD_POSITION, target.MACD_POSITION.shift(1).bfill()))

target = target.loc[:,['USDKRW', 'USDKRW_CHGRAT20', 'USDKRW_CHGRAT80', 'MACD_OSC','MACD_SIGNAL']]
target = target.bfill()
target = target.ffill()

target.index.name = 'DATE'
target.reset_index(inplace = True)

target_for_log = dbh.select_data('TARGET', target_db)
target_for_log.to_csv('{}TB_TARGET_{}.csv'.format(path_LOG_opr_today_target,today_real))

dbh.truncate_data('TARGET',target_db)
dbh.save_data(target,'TARGET',target_db)

'''
################################################
## 매매기준율 적재
################################################
'''

base_rate_name = 'BOK$731Y001$0000001$D'
base_rate = pd.read_csv(latest,index_col = 0)[[base_rate_name]]
date_index = pd.DataFrame(index = pd.date_range(start = target_prep.index[0], end = today_real, freq = 'b').strftime('%Y-%m-%d'))
base_rate = pd.merge(date_index, base_rate, left_index = True, right_index = True, how = 'left')
base_rate = base_rate.interpolate(how = 'cubic')
base_rate = base_rate.bfill()
base_rate = base_rate.ffill()
base_rate = base_rate.reset_index().rename(columns = {base_rate_name:'USDKRW_RATE' , 'index':'DATE'})
base_rate = pd.merge(base_rate, target, how = 'inner',  on  ='DATE')

base_rate['VIEW_MONTH'] = [pd.to_datetime(x).strftime('%Y-%m') for x in base_rate['DATE']]
base_rate['USDKRW_20MEAN'] = base_rate['USDKRW'].rolling(20).mean()
base_rate['USDKRW_20STD'] = base_rate['USDKRW'].rolling(20).std()

base_rate.index = base_rate['DATE'].values

p_val_lst = []
for date in base_rate.loc['2017-01-01':].index:
    try:
        df_bs = pd.DataFrame()
        daily_df_std_train = base_rate['USDKRW_20STD'].loc[:date].iloc[:-20]
        daily_df_std_train = daily_df_std_train.dropna()
        daily_df_std_test = base_rate['USDKRW_20STD'].loc[daily_df_std_train.index[-1]:].iloc[1:21]
        df_bs = sampling(daily_df_std_train)

        mu = np.mean(df_bs)
        sigma = np.std(df_bs)

        p_val = norm.cdf(daily_df_std_test.std(), loc=mu, scale=sigma)
        p_val_lst.append(round((1-p_val)*100, 2))
    except:
        p_val = np.nan
        p_val_lst.append(round((1-p_val)*100, 2))
        print('except run')
base_rate = base_rate.loc['2017-01-01':]
base_rate['USDKRW_20POS'] = p_val_lst

base_rate = base_rate[["DATE", "VIEW_MONTH","USDKRW_RATE", "USDKRW", "USDKRW_20MEAN", "USDKRW_20STD", "USDKRW_20POS"]]
base_rate = base_rate.reset_index(drop=True)

dbh.select_data("DTARGET", dest = target_db).to_csv(dtarget_path + '/DTARGET.csv')
dbh.truncate_data('DTARGET', dest = target_db)

if len(dbh.select_data('DTARGET', dest = target_db)) == 0:
    dbh.save_data(base_rate, 'DTARGET', dest = target_db)
else:
    for date in sorted(set(base_rate.DATE).difference(dbh.select_data('DTARGET', dest = target_db).DATE)):
        dbh.save_data(base_rate[base_rate.DATE == e], 'DTARGET', dest = target_db)
