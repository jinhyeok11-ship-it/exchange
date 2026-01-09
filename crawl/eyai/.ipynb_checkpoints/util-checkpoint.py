# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime as dt 
from functools import reduce


def filterSpecial(df):
    df.replace("[.,-]","", regex =True, inplace = True)
    df_new = pd.to_numeric(df)
    return df_new

def extract_series_by_list(varset, varlist):
    date_col = ['Date']
    varlist  = date_col+varlist
    df = varset.loc[:,varset.columns.isin(varlist)]
    df.reset_index()
    return df 

def mergeDataFrames(df_list):
    whole = reduce(lambda left, right : pd.merge(left , right, on=['Date'], how='outer'), df_list)
    return whole 

def mergeDataFramesDP(dflist):
    size = len(dflist)
    if size <= 2:
        return mergeDataFrames(dflist)
    else:
        mid = round(size/2)
        l = mergeDataFramesDP(dflist[:mid])
        r = mergeDataFramesDP(dflist[mid:])
        return mergeDataFrames([l, r])

def dateParser(dateToParse):
    parseDate = datetime.datetime.strptime(dateToParse, "%Y-%m-%d").date()
    return parseDate

def ranksum_unique_var (df, meta) :
    #파생변수 slicing
    df['varname'] = df['Field'].str.split('^').str[0]
    #varname -> varname_sch 변환
    df['varname_sch'] = df['varname']
    df['varname_sch'] = df['varname_sch'].str.replace('_value|_Volume|_Close_x','')
    df['varname_sch'] = df['varname_sch'].str.replace('_Close','')
    df['varname_sch'] = df['varname_sch'].str.replace('_','$')
    df.loc[df['varname_sch'].str.contains('0293|000554'),'varname_sch'] = df[df['varname_sch'].str.contains('0293|000554')]['varname_sch'].str.replace('0','') 
    df = pd.merge(df, meta, how='left', left_on ='varname_sch', right_on='VAR_NAME_SEARCH')
    df.drop('VAR_NAME',axis=1,inplace = True)
    unique_df = df.drop_duplicates(subset=['varname_sch'])
    return df, unique_df

'''
datetime master와 y 값을 생성한다.
input : df: date를 포함한 y값 원시계열
        str_date: start date
        end_date: end date
        target_var: y값 (ex. MOPJ_M+1 등)
        shift_len: shift 길이
        target_raw: (default) MOPJ
'''
def date_target_slice (df, str_date, end_date, target_var, shift_len, target_raw = 'MOPJ') :
    # date slice
    if 'date' in df.columns :
        df.rename(columns={'date':'Date'}, inplace=True)
    df['Date']= df['Date'].astype('datetime64')
    # date_shift 생성
    df_mopj = df.copy()
    df_mopj[target_var] = df_mopj[target_raw]
    for i in range(0, len(df_mopj)) :
        if (i+shift_len)<len(df_mopj) :
            df_mopj[target_var].iloc[i] = df_mopj[target_raw].iloc[i+shift_len]
    df_mopj = df_mopj[(df_mopj['Date']>=dt.strptime(str_date, '%Y-%m-%d')) & (df_mopj['Date']<=dt.strptime(end_date, '%Y-%m-%d'))]
    df_mopj.drop(target_raw, axis=1, inplace=True)
    df_mopj.reset_index(inplace=True, drop=True)
    df_mopj[target_var] = df_mopj[target_var].apply(pd.to_numeric)
    df = df[(df['Date']>=dt.strptime(str_date, '%Y-%m-%d')) & (df['Date']<=dt.strptime(end_date, '%Y-%m-%d'))]
    df = pd.DataFrame(df.loc[:,'Date'])
    df.reset_index(inplace=True, drop=True)
    
    return df, df_mopj

'''
input 시계열을 변화율로 변환한다.
input : shfit_len: (int) 변화율 기준일 ex. 20, 40
        df: (DataFrame, numeric) 변환할 시계열
'''

def chgrat_target (shift_len, df) :
    ts_tmp = pd.DataFrame()
    for j in range(0, len(df.columns)) :
        ts = df.iloc[:,j]
        target_raw = ts.name
        target_var = ts.name+'_chgrat'+str(shift_len)
        if (ts.astype(str).str.contains(',', regex=False).any()) :
            ts = ts.str.replace(',','')
        ts = ts.astype('float')
        ts_tmp[target_var] = ts
        for i in range(0, len(ts_tmp)) :
            if (i+shift_len)<len(ts_tmp) :
                ts_tmp[target_var][i] = float(ts_tmp[target_var][i])
                ts_tmp[target_var][i+shift_len] = float(ts_tmp[target_var][i+shift_len])
                ts_tmp = ts_tmp.astype({target_var:'float'})
                if ts[i] == 0:
                    ts_tmp[target_var][i+shift_len] = np.inf
                else:
                    ts_tmp[target_var][i+shift_len] = float(ts_tmp[target_var][i+shift_len]-ts[i]) / float(ts[i])
    return ts_tmp.iloc[shift_len:,:]


def merge_col_by_col(today, ROOT_PATH, file_source, keep_last):
    
    VAR_VER = 'v'+today

    VAR_PATH = os.path.join(ROOT_PATH, VAR_VER)
    BULK_PATH = os.path.join(VAR_PATH, 'BULK')
    UPDATE_PATH = os.path.join(VAR_PATH, 'UPDATE')

    versions = [f.split("/v")[-1] for f in glob.glob(ROOT_PATH+"/v*")]

    date_versions = [str_to_datetime(v) for v in versions]
    date_versions = remove_none_from_list(date_versions)
    date_versions.sort()

    prev_date = date_versions[date_versions.index(today) -1]
    prev_ver = 'v'+prev_date
    PREV_VER_PATH = os.path.join(ROOT_PATH, prev_ver)
    PREV_VER_BULK_PATH = os.path.join(PREV_VER_PATH, 'BULK')
    
    bulk_dict = {}
    update_dict = {}
    bulk_file_names = sorted([f.split(prev_ver+"/BULK/")[1].split('_RAW_')[1].split('_v')[0] for f in glob.glob(PREV_VER_BULK_PATH + "/*.csv")])
    bulk_path_names = sorted([f.split(prev_ver+"/BULK/")[1] for f in glob.glob(PREV_VER_BULK_PATH + "/*.csv")])
    update_file_names = sorted([f.split(VAR_VER+"/UPDATE/")[1].split('_RAW_')[1].split('_v')[0] for f in glob.glob(UPDATE_PATH + "/*.csv")])
    update_path_names = sorted([f.split(VAR_VER+"/UPDATE/")[1] for f in glob.glob(UPDATE_PATH + "/*.csv")])

    for fs, kl in zip(file_source, keep_last):
        print(f'merge_col_by_col {fs}, {kl}')
        if fs in update_file_names:
            df_b = pd.read_csv(PREV_VER_BULK_PATH+'/BULK_RAW_'+fs+'_'+prev_ver+'.csv', index_col = 0)
            df_u = pd.read_csv(UPDATE_PATH+'/UPDATE_RAW_'+fs+'_v'+today+'.csv',index_col = 0)

            df_u.sort_values('Date', inplace = True)
            df_b.sort_values('Date', inplace = True)

            df_b = df_b.loc[df_b.index < today]

            lv_idx = df_b.apply(pd.Series.last_valid_index)
            lv_idx.name = 'last'

            idx = list(range(len(lv_idx)))
            tmp = list(map(lambda i : update_func(df_b, df_u, lv_idx, i, kl), idx))
            # last_dates 계산 전에 미래값은 전부 제거해야함

            date_index = pd.DataFrame({'Date': pd.date_range(df_b.index.min(), today, freq='D')})
            date_index['Date'] = date_index['Date'].apply(lambda x: x.strftime("%Y-%m-%d"))

            tmp_total = []
            tmp_total.append(date_index)

            tmp_total = tmp_total + tmp

            rslt = reduce(lambda left,right: pd.merge(left, right, how = 'left',left_on = 'Date', right_index = True), tmp_total)
            rslt.set_index('Date', inplace = True)
        else:
            rslt = pd.read_csv(PREV_VER_BULK_PATH+'/BULK_RAW_'+fs+'_'+prev_ver+'.csv', index_col = 0)
        rslt.to_csv(BULK_PATH+'/BULK_RAW_'+fs+'_v'+today+'.csv')
