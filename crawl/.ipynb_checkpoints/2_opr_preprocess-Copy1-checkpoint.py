# -*- coding: utf-8 -*-

import subprocess
def install(name):
    subprocess.call(['pip', 'install', name])
install('pycaret')
install('openpyxl')
install('gluonts==0.11.4')

import pandas as pd
import numpy as np
import dlp
import os
import gc
import xgboost as xgb
import math

from pandas.tseries.offsets import BDay
from calendar import monthrange
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from tqdm import tqdm, tqdm_notebook
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import f_regression
from sklearn.preprocessing import MaxAbsScaler
from sklearn.linear_model import Lasso
from functools import reduce
from sklearn.cluster import AgglomerativeClustering

from crack_packages import DBOpenCrack
from eyai import technical_indicator
from glob import glob
import re

TA = technical_indicator.TA()

dbh = DBOpenCrack.DBOpenCrack(True, 'RECENT')

def latest_file_reader(seperator, raw_name):
    # seperator = 'CRACK' or 'COMMON'
    path = dlp.dataset_paths['BULKDATA'] + f'/data/{seperator}/'
    date_list = sorted([l.replace(path,'').replace('/BULK','') for l in glob(f'{path}*/BULK')],reverse=True)

    i = 0
    while True:

        if len([l for l in os.listdir(f'{path}{date_list[i]}/BULK/') if (f'_{raw_name}_' in l)]) != 0:
            break
        i+=1

    file_name = [l for l in os.listdir(f'{path}{date_list[i]}/BULK/') if (f'_{raw_name}_' in l)][0]
    df = pd.read_csv(f'{path}{date_list[i]}/BULK/{file_name}')
    return df, date_list[i], file_name

def select_feat_generator(df, version, name, path):
    if df.columns[0]=='DATE':
        df.rename(columns={"DATE":"Date"},inplace=True)
    
    df = df.set_index('Date')[df.index.notnull()]
#     df = df[df.index.notnull()]
    src = name.split('BULK_')[-1].split('_v')[0]
    df.index = pd.to_datetime(df.index)
    select_feat = pd.DataFrame({'VAR_NAME': df.columns, 'DIR': f'{path}{version}/BULK/{name}', 'SRC': src})
    select_feat['SRC1'] = select_feat.SRC.str.split('_').apply(lambda x: x[0])
    select_feat['SRC2'] = select_feat.SRC.str.split('_').apply(lambda x: x[1])
    
    return df, select_feat

def data_preprocessing_operation(df, param):
    df_result, eda = preprocess_operation(df, param)    
    return df_result, eda


def preprocess_operation(df, params):
    from datetime import datetime

#     raw_file_name = params['raw_file_name'] # 데이터 원장 명
    freq = params['freq'] # 데이터 원장 주기
    obs_start_date = params['obs_start_date'] # 시계열 시작일
    obs_end_date = params['obs_end_date'] # 시계열 종료일
    obs_min_date_miss =params['obs_min_date_miss'] # 결측치 계산 기간 시작일
    obs_max_date_miss = params['obs_max_date_miss'] # 결측치 계산 기간 종료일
    obs_min_date = params['obs_min_date'] # 데이터 필수 가용기간 시작일
    obs_max_date = params['obs_max_date'] # 데이터 필수 가용기간 종료일
    corr_start_date = params['corr_start_date'] # 상관계수 계산 기간 시작일
    corr_end_date = params['corr_end_date'] # 상관계수 계산 기간 종료일
    mod =params['mod'] # 최빈값 비중 cutoff
    miss = params['miss'] # 결측치 비중 cutoff
    corr_threshold = params['corr_threshold'] # 다중공선성 제거 상관계수 cutoff
    anomaly_fraction = params['anomaly_fraction'] # 이상치 처리 비중
    anom_model_name_list = params['anom_model_name_list'] # 이상치 처리 모델 목록

    # 날짜 중복 제거
    df = data_proc(df)

    # bday 기준 날짜 표준화
    df = sync_date(df, obs_start_date, obs_end_date, freq)
    df.index.name = 'Date'
    df = df.reset_index().groupby('Date').mean()
    denom = biz_cnt(obs_min_date_miss, obs_max_date_miss) # 원장 주기 별 데이터 최대 point 수
    # EDA

    eda = EDA(df, freq, obs_min_date, obs_max_date, obs_min_date_miss, obs_max_date_miss, denom, obs_start_date)
    # 보간
    df = remove_missing(df)
    df.index.name = 'Date'
    df = df.reset_index()
    eda.index.name = 'Index'
    eda = eda.reset_index()
    
    df_anom_removed, out_changed, outliers = original_outlier2(df, eda)
    print(f'after original outlier2 shape: {df_anom_removed.shape}')

    return df_anom_removed, eda


def data_proc(df):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    if df.index.name == 'Date':
        df.reset_index(inplace = True)
    if  'Unnamed: 0' in df.columns:
        df.drop(['Unnamed: 0'], axis = 1, inplace = True)
    df.sort_values("Date",  inplace = True)
    
    for col in list(df.columns):
        if df[col].astype(str).str.contains("-").any():
            df[col] = [np.nan if x=='-' else x for x in df[col]]
        if df[col].astype(str).str.contains('%').any():
            df[col] = [float(str(x).rstrip('%').replace(',','')) / 100 if '%' in str(x) else x for x in df[col]]
        elif df[col].astype(str).str.contains(',').any():
            try:
                df[col] = [float(x.replace(',','')) if ',' in str(x) else x for x in df[col]]
            except Exception as err:
                df[col] = [x.replace(',','') if ',' in str(x) else x for x in df[col]]
                df[col] = df[col].apply(value_to_float)
                print(err)
        if df[col].astype(str).str.contains("K|M|B").any():
            df[col] = df[col].apply(value_to_float)
        if df[col].astype(str).str.contains("-").any():
            df[col] = [np.nan if x=='-' else x for x in df[col]]
        if df[col].astype(str).str.contains("-").any():
            df[col] = [np.nan if x=='--' else x for x in df[col]]
        if df[col].astype(str).str.contains("X").any():
            df[col] = [np.nan if x=='X' else x for x in df[col]]
        if df[col].astype(str).str.contains(".").any():
            df[col] = [np.nan if x=='.' else x for x in df[col]]
        if df[col].astype(str).str.contains(".").any():
            df[col] = [np.nan if x=='.' else x for x in df[col]]
        if df[col].astype(str).str.contains(" ").any():
            df[col] = [np.nan if x==' ' else x for x in df[col]]
        if df[col].astype(str).str.contains("w").any():
            df[col] = [np.nan if x=='w' else x for x in df[col]]
        if df[col].astype(str).str.contains("W").any():
            df[col] = [np.nan if x=='W' else x for x in df[col]]
        if df[col].astype(str).str.contains("-").any():
            df[col] = [np.nan if x=='- -' else x for x in df[col]]
             
    df.set_index("Date", drop = True, inplace = True)
    
    try:
        df = df.apply(pd.to_numeric)
    except Exception as err:
        print(err)
        for c in df.columns:
            df[c] = [re.sub('[-=+,#/\?:^$@*\"※~&%ㆍ!』\\‘|\(\)\[\]\<\>`\'…》]','', x) if type(x) == str else x for x in df[c].values]
            df[c] = [' ' if x == ' ' else x for x in df[c].values]
        df = df.apply(pd.to_numeric)
    df = df.T.drop_duplicates().T # 중복 변수 제거
    
    return df


def remove_var_zero(df):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    print(f'shape of input df (def remove_var_zero): {df.shape}')
    # 분산 0 제거 
    df = df.loc[:, df.columns[df.var() != 0]]
    return df

def sync_date(df, start_date, end_date, freq):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    print(f'shape of input df (def sync_date): {df.shape}')
    
    if freq != 'D':
        df.index = [(pd.to_datetime(d) +BDay(0)).strftime('%Y-%m-%d') for d in df.index]
        first= df.index.drop_duplicates()[0]
        last = df.index.drop_duplicates()[-1]
        df_join = pd.DataFrame(index = pd.date_range(start = first, end = last, freq ='b'))

        for i in range(len(df.columns)):
            df_slice = pd.DataFrame(df.iloc[:,i].dropna())
            df_merge = pd.DataFrame(index = pd.date_range(start = first, end = last, freq ='b').strftime('%Y-%m-%d'))

            df_merge = pd.merge(df_merge, df_slice, left_index = True, right_index =True, how = 'left' )
            df_join = pd.concat([df_join, df_merge], axis =1)
        df = df_join
    else:
        pass
    date = pd.DataFrame(index= pd.date_range(start = start_date , end = end_date, freq = 'b'))
    ret = pd.merge(date, df, left_index = True, right_index = True, how = 'left')
    return ret


def biz_cnt(start_date, end_date) :
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    denom = {}
    delta = datetime.strptime(end_date,'%Y-%m-%d') - datetime.strptime(start_date,'%Y-%m-%d')
    denom['A'] = int(delta.days/260)
    denom['SA'] = int(np.busday_count(start_date, end_date)/120) 
    denom['Q'] = int(np.busday_count(start_date, end_date)/60)
    denom['M'] = int(np.busday_count(start_date, end_date)/20)
    denom['BW'] = int(np.busday_count(start_date, end_date)/10)
    denom['W'] = int(np.busday_count(start_date, end_date)/5)
    denom['D'] = int(np.busday_count(start_date, end_date))
    
    return denom

def EDA(data_full, freq = "D", obs_min_date="2015-01-01", obs_max_date="2021-01-01", 
        obs_min_date_miss = "2017-01-01", obs_max_date_miss = "2021-01-01", denom={}, obs_str_date="2015-01-01"):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    fix_col = data_full.columns.tolist()
    
    #최소 관측 기간 전후의 관측값이 존재하는 변수만 선택
    data = data_full.loc[data_full.index >= obs_str_date]

    # 결측율 계산용 dataframe
    data_missing = data[(obs_min_date_miss <= data.index) & (data.index < obs_max_date_miss)]
    print(f'3. data_missing.shape: {data_missing.shape}')
    # 기존 df column 순으로 정렬
    data = data.filter(fix_col)
#     try:
    # 기본 요약 통계량 산출
    data_desc = data.describe(include = "all").transpose().reset_index(drop = False)

    # 변수 type, 결측, 이상치 개수 등 산출
    eda = pd.DataFrame({"type":data.dtypes, 
                        "n_outliers": data.apply(get_num_outliers_IQR, axis = 0),
#                         'n_mode':[(data[x]==data[x].mode()[0]).sum() for x in data] # 일배치 - 결측 최빈 미사용
                       }).reset_index(drop = False)
    eda['freq'] = freq
    # skew, kurt 추가
    skew = pd.DataFrame.skew(data, axis = 0, numeric_only= True); skew.name = "skew"
    kurt = pd.DataFrame.kurt(data, axis = 0, numeric_only= True); kurt.name = "kurt"
    eda = pd.merge(eda, pd.concat([skew, kurt], axis = 1).reset_index(drop = False), on = "index", how = "left")
    eda = pd.merge(eda, data_desc, on = "index", how = "left")

    data_mis = (1 - (data_missing.count() / denom[freq])) * 100

    data_mis.name= "missing_rate_BIZ"
    eda = pd.merge(eda, pd.DataFrame(data_mis), left_on = "index", right_index=True, how = "left")

    # 이상치 비율 / 최빈값 비중
    eda['outliers_ratio'] =  [a/(b+1e-10) * 100 for a,b in zip(eda.n_outliers, eda["count"])]
#     eda["mode_ratio"] = [a/(b+1e-10) * 100 for a,b in zip(eda.n_mode, eda["count"])]

    eda.index = eda['index']
    eda.drop(['index'], inplace = True, axis = 1)

    # 변수 최초/마지막 관측 일자 
    eda['last_valid'] = data.apply(pd.Series.last_valid_index)
    eda['first_valid'] = data_full.apply(pd.Series.first_valid_index)

    eda = eda.reindex(columns=['type', 'count', 'freq','first_valid','last_valid', 'missing_rate_BIZ', 'n_outliers',
                               'outliers_ratio','mean', 'std', 'skew', 
                               'kurt', 'min', '25%', '50%', '75%', 'max'])
    eda.index.rename = "Index"
    eda = eda[eda.index != 'Date']
    return eda
#     except Exception as e:
#         print(e)


def data_filtering(data: pd.DataFrame, eda, k = 30, t = 80):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    eda_n = eda.loc[eda["missing_rate_BIZ"] < k]
    eda_n = eda_n.loc[eda_n["mode_ratio"] < t]
    data_n = data.loc[:, data.columns.isin(eda_n.index.values)]; print(data_n.shape)
    return data_n, eda_n

def remove_missing(df):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    df = df.interpolate(method = 'cubic') # Error: Expect x to not have duplicates
    # df = df.interpolate(method = 'linear')
    df = df.bfill()
    df = df.ffill()
    return df


def remove_pct_chg(df):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    # searchfor = ["Change Pct"]
    searchfor = ["_CHANGE$PCT"]
    close_column = df.columns[~df.columns.str.contains('|'.join(searchfor), regex=False)]
    df = df.loc[:,close_column]
    return df


def remove_ohl(df):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    # searchfor = ["_Low", "_High", "_Open"]
    searchfor = ["_LOW", "_HIGH", "_OPEN"]
    close_column = df.columns[~df.columns.str.contains('|'.join(searchfor))]
    df = df.loc[:,close_column]
    return df


def get_corr(df, corr_st_date, corr_end_date):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    df = df.loc[(df.index >= corr_st_date) & (df.index < corr_end_date)]
    df_corr = df.corr().abs()
    return df_corr 

def remove_corr(df_corr: pd.DataFrame, data_intp: pd.DataFrame, threshold = 0.95):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    print(f'shape of input df (def remove_corr): {df_corr.shape} (threshold = {threshold})')
    var_list = {}
    columns = np.full((df_corr.shape[0]), True, dtype=bool)
    for i in range(df_corr.shape[0]):
        if df_corr.iloc[i,(i+1):].max() >= threshold:
            if columns[i]:
                columns[i] = False
    result = data_intp.loc[:, data_intp.columns[columns]]
    var_list['corr'+str(threshold)] = list(result.columns.values)
    return var_list, result

def original_outlier2(df, eda, MA_DAYS=2, DAYS=10):
    
    print(f'original_outlier) Input: {df.shape}')

    # 이상치 처리 적용
    # 이상치 존재하는 변수만 추출
    outliers = filter_outliers(df, eda)
    # 이상치 존재하는 변수 EDA 추출
    out_EDA = outliers_EDA(outliers, eda).set_index('Index')
    # 이상치 탐지
    outlier_yn = out_yn(outliers, out_EDA)
    # 이상치 해당일만 ma 계산
    ma = moving_average(outliers, outlier_yn, ma_days=2)
    # 이상치 ma 치환
    out_changed = out_change(outliers, ma, ma_days = 2, days = 10)
    # 이상치 없는 데이터 slicing
    no_outlier = df.iloc[:, ~(df.columns.isin(out_changed.columns.values))]
    # 이상치 처리 완료 + 이상치 없는 데이터 병합 
    outlier_result = pd.merge(no_outlier, out_changed, on = 'Date', how = 'outer')
    # input data와 동일하게 column 순서 정렬
    org_cols = list(df.columns)
    outl_result_sorted = outlier_result[org_cols]

    # Get outlier treated data
    data = outl_result_sorted.copy()
    print(f'original_outlier) Output: {data.shape}')
    
    return data.set_index(['Date']), out_changed, outliers

def moving_average (outliers, outlier_yn, ma_days):
    data_list = outliers.transpose().values.tolist() # DataFrame인 'outliers'를 list로 변환 후 작업
    ma = [[0 for col in range(len(outliers))] for row in range(len(outliers.columns))] # outliers와 같은 크기의 영행렬 생성
    for i in range(len(outliers.columns)):
        for j in range(ma_days, len(outliers) - ma_days):
            if outlier_yn[i][j] == 0:
                pass
            elif outlier_yn[i][j] != 0: # 이상치 발생한 곳에만 (2*days + 1)일치 평균 계산
                ma[i][j] = np.mean(data_list[i][j-ma_days:j+ma_days])
    ma = pd.DataFrame(ma).transpose()
    return ma 

# ======================================================================================================================================
# 5.'outliers'의 이상치 중 해당 일자를 제외하고 앞뒤로 (days)일간 이상치가 발생하지 않은 경우 원 값(이상치)을 MA값으로 대체하고 
# 그 밖의 경우(정상)는 원 값을 유지한 out_changed 생성

def out_change (outliers, ma, ma_days, days):
    out_changed = outliers.copy()
    for i in tqdm(range(0,len(out_changed.columns))):
        for j in range(ma_days, len(out_changed)-ma_days):
            if ma.iloc[j,i] != 0 :
                # if(ma.iloc[j-days, i] )
                if (pd.concat([ma.iloc[j-days:j, i], ma.iloc[j+1:j+days, i]], axis = 0) == 0).all(): # 앞뒤 days일 모두 0(정상)일 경우
                    out_changed.iloc[j,i] = ma.iloc[j,i] # 이상치를 ma로 대체
                else:
                    pass
            
    return out_changed

def value_to_float(x):
    if type(x) == float or type(x) == int:
        return x
    if 'K' in x:
        if len(x) > 1:
            x= x.replace(',','')
            return float(x.replace('K', '')) * 1000
        return 1000.0
    if 'M' in x:
        if len(x) > 1:
            x= x.replace(',','')
            if x == "NM":
                return float('nan')
            else:
                return float(x.replace('M', '')) * 1000000
        return 1000000.0
    if 'B' in x:
        return float(x.replace('B', '')) * 1000000000
    return x


def get_num_outliers_IQR(data: pd.Series):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    if data.dtypes != np.float and data.dtypes != np.int64:
        return np.nan
    if data.isna().sum() == len(data):
        return np.nan
    
    data = data.dropna()
    Q3 = np.quantile(data, 0.75)
    Q1 = np.quantile(data, 0.25)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR 
    upper = Q3 + 1.5 * IQR 
    n_in = data.between(lower, upper).sum()
    return len(data) - n_in



#======================================================================================================================================
# 1. 전체 변수 중 |Skew| > 2.5 or |Kurt| > 8 or outliers_ratio > 0.5 인 변수들(outliers) 추출
#data랑 EDA 변수 순서 동일해야하는거 아닌지 확인필요
def filter_outliers (data, EDA, skew_thres = 2.5, kurt_thres=8, outlier_ratio=5):
    data = data.set_index('Date')
    s_cols = sorted(data.columns)
    data = data[s_cols]
    EDA.sort_values(by = "Index", inplace = True)
    EDA.reset_index(drop = True, inplace = True)
    out_index = EDA[(abs(EDA['skew']) > skew_thres)| (abs(EDA['kurt']) > kurt_thres) | (EDA['outliers_ratio'] > outlier_ratio)].index
    outliers = data.iloc[:,out_index]
    return outliers

# ======================================================================================================================================
# 2. EDA에 IQR, lower, upper 추가 후 outliers_EDA 만 추출

def outliers_EDA (outliers, EDA, skew_thres = 2.5, kurt_thres=8, outlier_ratio=5):
    EDA.sort_values(by = "Index", inplace = True)
    EDA.reset_index(drop = True, inplace = True)
    EDA['IQR'] = EDA['75%'] - EDA['25%']
    EDA['lower'] = EDA['25%'] - 1.5*EDA['IQR']
    EDA['upper'] = EDA['75%'] + 1.5*EDA['IQR']
    out_EDA = EDA[(abs(EDA['skew']) >skew_thres) |(abs(EDA['kurt']) > kurt_thres) | (EDA['outliers_ratio'] > outlier_ratio)]
    out_EDA = out_EDA.reset_index() # index를 reset하여 outliers와 index 맞춰줌
    out_EDA.drop('index', axis = 1, inplace = True) # 기존 index 삭제
    return out_EDA

# ======================================================================================================================================
# 3. outliers 중 IQR 기준 이상치인 값에 1, 정상인 값에 0을 표시하는 리스트 'outlier_yn' 생성

def out_yn (outliers, out_EDA):
    outlier_yn = []
    for e in outliers.columns:
        outlier_yn.append(list(np.where((outliers.loc[:,e] < out_EDA['lower'].loc[e]) | (outliers.loc[:,e] > out_EDA['upper'].loc[e]), 1, 0)))
    return outlier_yn

def merge_dfs(lst, how):
    return reduce(lambda left, right: pd.merge(left, right, left_index=True, right_index=True, how=how), lst)



def derived_var2(df, df_total, df_select_feat):
    
    # shift 아닌 부분
    df_ti = pd.DataFrame(index=df.index)
    # column 별로 돌아가며 파생변수 생성
    lst_col_filter = df.columns
    for ind in tqdm_notebook(range(len(lst_col_filter))):
        col = lst_col_filter[ind]
        try:
            if len(df_select_feat[df_select_feat.VAR_NAME == col].DIR.unique()) == 0:
                print(col)
            filename = df_select_feat[df_select_feat.VAR_NAME == col].DIR.unique()[0]
            
            df_ti_temp = get_ti4(df, col, df_select_feat)
            df_ti = pd.merge(df_ti, df_ti_temp, left_index=True, right_index=True, how='outer')
            del df_ti_temp
            del ind, col, filename
            gc.collect()
        except:
            continue

    df_ti.index = df.index

    # shift 파생변수(+1M , +2M 등) 생성 대상 추출
    print('파생변수 대상 추출')
    data_ti = ti_select4(df, df_total, df_select_feat)
    data_ti.index = df_ti.index
    # shift 파생변수 생성
    df_add7 = ti_add7(data_ti)
    df_add7.index = df_ti.index

    df_ti= df_ti.replace([np.inf, -np.inf], np.nan)
    df_add7 = df_add7.replace([np.inf, -np.inf], np.nan)
    
    # 기존 기술적 파생변수와 shift 파생변수 병합
    ti_only = pd.merge(df_ti, df_add7, left_index=True, right_index=True, how = 'outer')

    return data_ti, df_add7, ti_only

def get_ti4(ohlcv, col, select_feat):
 
    if len(select_feat[select_feat.VAR_NAME == col].DIR) == 0 :
        filename = ''
    else:
        filename = select_feat[select_feat.VAR_NAME == col].DIR.item()

    # if ('_INT_DAILY' in filename) or ('_INT_DMPT' in filename) or ('_FRED_' in filename) or ('_INV_' in filename) or ('_MV_D' in filename) or ('_SHIP_D' in filename) or ('_EIA_' in filename):
    if ('_INT_' in filename) or ('_FRED_D' in filename) or ('_INV_' in filename) or ('_MV_D' in filename) or ('_SHIP_' in filename) or ('_PIRA_' in filename) or ('_EIA_D' in filename):
        # MA
        MA5 = TA.SMA(ohlcv, period = 5, column = col)
        MA10 = TA.SMA(ohlcv, period = 10, column = col)
        MA20 = TA.SMA(ohlcv, period = 20, column = col)

        # EMA
        EMA5 = TA.EMA(ohlcv, period = 5, column = col)
        EMA10 = TA.EMA(ohlcv, period = 10, column = col)

        # diff
        diff5 = TA.DIFF(ohlcv, period = 5, column = col)
        diff10 = TA.DIFF(ohlcv, period = 10, column = col)

        # Percent_change
        # pct_chg5 =  TA.ROC(ohlcv, period = 5, column = col)
        # pct_chg10 = TA.ROC(ohlcv, period = 10, column = col)

        # MACD
        MACD10 = TA.MACD(ohlcv, period_fast = 10,  period_slow = 20, column = col)
        MACD20 = TA.MACD(ohlcv, period_fast = 20,  period_slow = 40, column = col)

        # StochRSI
        StochRSI10 = TA.STOCHRSI(ohlcv, period = 10, column = col)
        StochRSI20 = TA.STOCHRSI(ohlcv, period = 20, column = col)

        # Bollinger
        Bollinger10 = TA.BBANDS(ohlcv, period = 10, column = col)
        Bollinger20 = TA.BBANDS(ohlcv, period = 20, column = col)

        # Envelope
        Envelope10 = TA.Envelope(ohlcv, period = 10, column = col)
        Envelope20 = TA.Envelope(ohlcv, period = 20, column = col)
        
        df_technical = [MA5,
                        MA10,
                        MA20,
                        EMA5,
                        EMA10,
                        diff5,
                        diff10,
                        # pct_chg5,
                        # pct_chg10,
                        MACD10,
                        MACD20,
                        StochRSI10,
                        StochRSI20,
                        Bollinger10, Bollinger20,
                        Envelope10, Envelope20,
                        ]
        
        # exit and free memoryMA5 
        del MA10 
        del MA20 
        
        del EMA5 
        del EMA10
        
        del diff5
        del diff10
        
        # del pct_chg5 
        # del pct_chg10
        
        del MACD10
        del MACD20
        
        del Envelope10
        del Envelope20
        
        del StochRSI10 
        del StochRSI20 
        
        del Bollinger10
        del Bollinger20

    if ('_INV_' in filename) and ('_CLOSE' in col) and ('_VOLUME' in col): # only for features with high/low/volume # 2022-11-22
        
        # Stoch %D %K
        STOCHD10 = TA.STOCHD(ohlcv, stoch_period = 10, column = col)
        STOCH10 = TA.STOCH(ohlcv, period = 10, column = col)
        STOCHD20 = TA.STOCHD(ohlcv, stoch_period = 20, column = col)
        STOCH20 = TA.STOCH(ohlcv, period = 20, column = col)
        
        # DMI
        DMI10 = TA.ADX(ohlcv, period = 10, column = col)
        DMI20 = TA.ADX(ohlcv, period = 20, column = col)

        df_technical.extend([STOCHD10,
                            STOCH10,
                            STOCHD20,
                            STOCH20,
                            DMI10,
                            DMI20])
        
        # exit and free memory
        del STOCHD10
        del STOCH10
        del STOCHD20
        del STOCH20
        del DMI10
        del DMI20
        
        
        if ('_COMMODITIES' in filename) or ('_INDICES' in filename) or ('_STOCKS' in filename) or ('_CURRENCIES' in filename) or ('_ETFS' in filename) or ('_FXFUTURES' in filename):
            OBV = TA.OBV(ohlcv, column = col)
            df_technical.extend([OBV])
            
    if len(df_technical) == 0:
        df_merged = pd.DataFrame()
    else:   
        df_merged = reduce(lambda left, right: pd.merge(left, right, left_index = True, right_index = True, how='outer'), df_technical)
        del df_technical
        
        gc.collect()
        
    return df_merged

# Customized ############################################################################################################################
# 7개 파생변수 추가로 생성할 데이터만 추출
def ti_select4(data_selected, data_full, select_feat):
    ti_cols = []
    for col in (data_selected.columns):
        if len(select_feat[select_feat.VAR_NAME == col].DIR) == 0 :
            filename = ''
        else:
            filename = select_feat[select_feat.VAR_NAME == col].DIR.item()

        if ('_INT_' in filename):
            ti_cols.append(col)
        elif ('_PIRA_' in filename):
            ti_cols.append(col)
        elif ('_FRED_D' in filename):
            ti_cols.append(col)
        elif ('_EIA_D' in filename):
            ti_cols.append(col)
        elif ('_INV_' in filename):
            ti_cols.append(col)
        elif ('_MV_D' in filename):
            ti_cols.append(col)
        elif ('_SHIP_' in filename):
            ti_cols.append(col)
#         elif ('_GDELT_' in filename):
#             ti_cols.append(col)
        
        data_ti = data_full.loc[:,ti_cols]
    return data_ti

def ti_select_gdelt(data_gkg, select_feat):
    ti_cols = []
    filenames = []
    for col in (data_gkg.columns):
        if len(select_feat[select_feat.VAR_NAME == col].DIR) == 0 :
            filename = ''
        else:
            filename = select_feat[select_feat.VAR_NAME == col].DIR.item()
            filenames.append(filename)
        
        if ('_GDELT_GKG' in filename):
            ti_cols.append(col)               
        
        data_ti = data_gkg.loc[:,ti_cols]
    
    filenames = list(set(filenames))  
    return data_ti, filenames

def get_multiply_var_maxabs(df_gkg, col_list):
    
    df_rslt = pd.DataFrame()
    scaler = MaxAbsScaler()
    
    for col in col_list:
        col1 = col+'^VOLTON'
        col2 = col+'^POLTON'
        col3 = col+'^VOLPOL'        
        
        try:
            df_tmp= df_gkg.filter(like=col) 
            x_scaled = scaler.fit_transform(df_tmp)
            df_scaled = pd.DataFrame(x_scaled)
            df_scaled.index = df_tmp.index
            df_scaled.columns = df_tmp.columns

            df_rslt[col1]=df_scaled[col+'_ARTVOL']*df_scaled[col+'_TONE']
            df_rslt[col2]=df_scaled[col+'_POLARITY']*df_scaled[col+'_TONE']  
            df_rslt[col3]=df_scaled[col+'_ARTVOL']*df_scaled[col+'_POLARITY']
        except:
            print(col)
        
    return df_rslt

def generate_gdelt_var(df, df_select_feat): 
    
    # 파생변수 생성 대상 추출
    print('파생변수 대상 추출')
    data_ti, filenames = ti_select_gdelt(df, df_select_feat)
    
    col_list = list()
    for col in data_ti.columns:
        c = col.split('_')
        col_list.append(c[0])    
        
    data_ti.index = df.index  

    df_gkg = pd.read_csv([f for f in filenames if 'GKG' in f][0])
    df_gkg = remove_missing(df_gkg) # 2023-03-09 Choyoonjae
    df_gkg = df_gkg.rename(columns={'Unnamed: 0':'DATE', 'Date': 'DATE'}, inplace = False)
    df_gkg['DATE'] = pd.to_datetime(df_gkg['DATE'])
    df_gkg  = df_gkg.set_index('DATE')
    #df_gkg = df_gkg.loc[df.index, :]
    df_gkg = pd.merge(pd.DataFrame(index=df.index), df_gkg, left_index=True, right_index=True, how='left')
    
    # 파생변수 생성
    df_rslt = get_multiply_var_maxabs(df_gkg, col_list)  # 함수 변경
    print(f'df_rslt.shape: {df_rslt.shape}')
    
    del df_gkg
    gc.collect()
    
    return data_ti, df_rslt



def get_ti_var(df, select_feat):
    data_ti, df_add7, ti_only = derived_var2(df, df, select_feat)
    try:
        gkg_ti, df_gkg = generate_gdelt_var(df, select_feat)
        
        df_ti = reduce(lambda left, right: pd.merge(left, right, left_index=True, right_index=True, how='outer'),
                   [data_ti, ti_only, gkg_ti, df_gkg])
        
        return df_ti
        
    except:
        print('No gkg_ti, df_gkg..')
        
        df_ti = reduce(lambda left, right: pd.merge(left, right, left_index=True, right_index=True, how='outer'),
                   [data_ti, ti_only])
    
        return df_ti

def ti_add7(data):
    shift1 = data[data.columns].shift(20)
    shift2 = data[data.columns].shift(40)
    shift3 = data[data.columns].shift(60)
    shift4 = data[data.columns].shift(80)
    div12 = shift2/shift1
    div23 = shift3/shift2
    div34 = shift4/shift3
    ti_added = pd.concat([shift1, shift2, shift3, shift4, div12, div23, div34], axis = 1)

    # 변수 설명이 추가된 컬럼명으로 변경
    new_cols = [data.columns + "^shift1",
                data.columns + "^shift2",
                data.columns + "^shift3",
                data.columns + "^shift4",
                data.columns + "^div12",
                data.columns + "^div23",
                data.columns + "^div34"]
    import itertools
    new_cols = list(itertools.chain.from_iterable(new_cols))
    ti_added.columns = new_cols
    
    return ti_added

def get_data(df_total, total, top, ti, select_feat_filter):
    # 데이터별 파생변수 목록에 포함되지 않는 변수들
    # ex) FRED$VAPGDPAFH_VALUE > FRED_Q 에 포함
    #     파생변수 목록 생성은 FRED_D ONLY
    #     해당 변수들 포함
    df_total_copy = df_total.copy()
    print(f'get_data.shape: {ti.shape}')
    if ti.shape[1] == 30:
        return ti
    else:
        # print(total.shape, top.shape, ti.shape)
        col = set(top.Field.tolist()).difference(ti.columns)
        # print(col)
        col_gdelt_n = [c for c in col if 'GDELT' not in c]
        col_gdelt_y = [c for c in col if 'GDELT' in c]

        # GDELT가  아닌 변수 중에서 파생변수가 존재할 경우, 원변수 가져오고 파생변수 재생성하기
        col_gdelt_n_ti_n = [c for c in col_gdelt_n if '^' not in c]
        col_gdelt_n_ti_y = [c for c in col_gdelt_n if '^' in c]

        lst_col_ti = []
        if len(col_gdelt_n_ti_y) != 0:
            for q in col_gdelt_n_ti_y:
                lst_col_ti.append(q)
                del q
        df_q = []

        for q in lst_col_ti:
            q_var_name = q.split('^')[0]
            print(f'※ {q_var_name, df_total_copy[q_var_name].to_frame().shape}')
            qq = get_ti_var(df_total_copy[q_var_name].to_frame(), select_feat_filter)
            qq = qq[q]
            df_q.append(qq)
        if len(df_q) != 0:
            df_q = reduce(lambda left, right: pd.merge(left, right, left_index=True, right_index=True, how='outer'), df_q)

        col_gdelt_y_ti_y = [c for c in col_gdelt_y if 'VOLTON' in c or 'POLTON' in c or 'VOLPOL' in c]
        col_gdelt_y_ti_n = list(set(col_gdelt_y).difference(col_gdelt_y_ti_y))

        temp_gdelt_n_ti_n = df_total[col_gdelt_n_ti_n].copy()
        df_gdelt_y_ti_y = get_gdelt_ti_data(df_total.copy(), col_gdelt_y_ti_y)
        temp_gdelt_y_ti_n = df_total[col_gdelt_y_ti_n].copy()

        lst_temp = [pd.DataFrame(index=df_total.index), ti, temp_gdelt_n_ti_n, temp_gdelt_y_ti_n]
        if len(df_gdelt_y_ti_y) != 0:
            lst_temp.append(df_gdelt_y_ti_y)

        if len(df_q) != 0:
            lst_temp.append(df_q)

        temp = reduce(lambda left, right: pd.merge(left, right, left_index=True, right_index=True, how='inner'), lst_temp)
        
        tt = pd.DataFrame({'COL': temp.columns})
        if '_x' in tt.columns or '_y' in tt.columns:
            ValueError('Need to check data.. (def get_data..)')
        return temp


def get_gdelt_ti_data(df_total, lst_col):
    df_total_copy = df_total.copy()

    dfs = []
    for col in lst_col:
        col_var_name = col.split('^')[0]
        col_ti = col.split('^')[1]

        if col_ti == 'VOLTON':
            df_total_copy[col] = df_total_copy[col_var_name+'_ARTVOL'] * df_total_copy[col_var_name+'_TONE']
        if col_ti == 'POLTON':
            df_total_copy[col] = df_total_copy[col_var_name+'_POLARITY']*df_total_copy[col_var_name+'_TONE']  
        elif col_ti == 'VOLPOL':
            df_total_copy[col] = df_total_copy[col_var_name+'_ARTVOL']*df_total_copy[col_var_name+'_POLARITY']
        dfs.append(df_total_copy[[col]])
    if len(dfs) != 0:
        dfs = reduce(lambda left, right: pd.merge(left, right, left_index=True, right_index=True, how='outer'), dfs)
    else:
        dfs = pd.DataFrame()
    return dfs


def log_trans_and_scale_top30(params, df, sl, train_end_date):

    result = log_trans_and_scale(params, df, sl, train_end_date)
#     result.index = df.index.tolist()
#     result.index.name = 'Date'
    
    if df[df.columns.difference(result.columns)].shape[1] != 0:
        col_ind = df.index
        temp = remove_missing(df[df.columns.difference(result.columns)])
        
        result = log_trans_and_scale(params, temp, sl, train_end_date)
        df.index = col_ind
        print(f'result.shape: {result.shape}, df.shape: {df.shape}')

        result = pd.merge(result, df, left_index=True, right_index=True, how='outer')
    return result

def log_trans_and_scale(params, df_merge, shift_len, train_end_date):
    """
    num_type = 'ratio' / 'float' # 변화율 / 절대값
    date_type = 'DAILY' / 'BIWEEKLY' (?)
    """

    scaler_name = 'robust'
    # 원장 주기 별 데이터 최대 point 수 
    denoms = biz_cnt(params['obs_min_date_miss'], params['obs_max_date_miss'])
    print('EDA')
    print(f'df_merge.shape: {df_merge.shape}')

    eda = EDA(data_full=df_merge, freq="D", obs_min_date=params['obs_min_date'], obs_max_date=params['obs_max_date'], 
              obs_min_date_miss=params['obs_min_date_miss'], obs_max_date_miss=params['obs_max_date_miss'], denom=denoms, obs_str_date='2015-01-01')
    
    df_merge = remove_missing(df_merge)
    eda = remove_missing(eda.reset_index()).rename(columns={'index':'Index'})

    df_merge.index.name='Date'
    df_merge.reset_index(inplace=True)
    
    print(f'1. df_merge.shape: {df_merge.shape}')
    df_merge = df_merge[['Date'] + eda['Index'].tolist()]
    print(f'2. df_merge.shape: {df_merge.shape}')
    """eda = eda[eda['Index'].isin(list(set(eda['Index'].tolist()).intersection(df_merge.columns.tolist())))]"""
    df_merge.set_index('Date', inplace=True)

    log_result, skew_tot = log_trans(df_merge, eda, 2.5, 0)
    print(f'log_result.shape: {log_result.shape}')

    # Scaling
    # 'minmax','robust','standard', 'normalizer', 'maxabs' 중 택 1
    if 'Date' in log_result.columns:
        log_result.set_index('Date', inplace=True)
#     df_scaled = scale(log_result, 'robust')
#     if scaler_name != None:
    df_scaled = scale_daily(log_result, train_end_date)
    print(f'df_scaled.shape: {df_scaled.shape}')
    print(f'df_merge.shape: {df_merge.shape}, df_scaled.shape: {df_scaled.shape}')

    return df_scaled

def log_trans(df_raw, df_eda, skew_thres, kurt_thres):
    #get EDA values
    eda_ar = df_eda[['skew','kurt']].values.transpose()
 
    #get index of abs(skew) > skew_threshold
    skew_val = eda_ar[0]
    skew_out = list(np.where(abs(skew_val) > skew_thres)[0])
 
    #get index of abs(kurt) > kurt_threshold
    kurt_val = eda_ar[1]
    kurt_out = list(np.where(abs(kurt_val) > kurt_thres)[0])
 
    #get list of index with skew & kurt within thresholds
    skew_tot = list(set(skew_out) & set(kurt_out))
    skew_tot.sort()
    skew_neg = list(set(skew_tot) & set(list(np.where(skew_val < -skew_thres)[0])))
    skew_pos = list(set(skew_tot) & set(list(np.where(skew_val > skew_thres)[0])))
    df_out = df_raw.copy()
    raw_cols = list(df_raw.columns)
    for i in range(len(skew_tot)):
        # Get Column Info
        skew_col = skew_tot[i]
        val = df_raw.iloc[:,skew_col].values
        col = df_raw.iloc[:,skew_col].name

        # shift values to range between 1 to inf for log trans
        if val.min() < 0 :
            val_scaled1 = val + abs(val.min())
        else :
            val_scaled1 = val
 
        # flip left skewed to right skewed
        if skew_col in skew_neg :
            val2 = -val_scaled1
            val_scaled2 = val2 + (abs(val2.min()))
            #log transformation
            val_x = -(np.log10(val_scaled2 + 1))
            val_x = val_x + abs(val_x.min())
 
        else :
            #log transformation
            val_x = np.log10(val_scaled1 + 1)
                  
        # Update Log Trans values to df
        col_name = raw_cols[skew_col]
        df_out[col_name] = val_x
         
    return df_out, skew_tot


def scale_daily(df : pd.DataFrame, train_end_date = None):
    """
    test_function does blah blah blah.



    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """     


    scaler = RobustScaler()
    x_train = df.loc[:train_end_date]
    x_test = df.loc[train_end_date:]
    
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    x_train_scaled = pd.DataFrame(x_train_scaled, columns = x_train.columns, index = x_train.index)
    x_test_scaled = pd.DataFrame(x_test_scaled, columns = x_test.columns, index = x_test.index)
    
    ret = pd.concat([x_train_scaled,x_test_scaled], axis = 0)
    return ret

def select_index_influence(path_crack_var_data, test_end_date_check, sl):
    '''
    TODO: scores_filtered path 변경하기!!!!
    TODO: meta_new path 변경하기 ????
    
    usage: DASHBOARD_9
    '''
    import dlp
    import pandas as pd

    today = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    sl = str(sl)

    meta_new = dbh.select_from_var_meta()
    meta_new = meta_new[meta_new.USE_CRACK == 1]
    meta_new['ORG'] = meta_new['VAR_NAME'].str.split('$').apply(lambda x: '$'.join(x[1:]))
    meta_new = meta_new[['ORG', 'VAR_SRC', 'VAR_TYPE', 'SRC1', 'SRC2', 'DESC']]
    col_rename = {'VAR_SRC': '대시보드 대분류', 'VAR_TYPE': '대시보드 중분류'}
    meta_new.rename(columns=col_rename, inplace=True)
    del col_rename


    result = pd.read_csv(f'{path_crack_var_data}v{test_end_date_check}/result/scores_filtered_CRACK_{test_end_date_check}_{sl}.csv')
    result = result[['Field', 'Xgb_score_abs']].sort_values(by='Xgb_score_abs', ascending=False, ignore_index=True)
    result.columns = [f.upper() for f in result.columns]
    result.insert(0, 'TARGET_PERIOD', sl)
    result.insert(0, 'DATE', test_end_date_check)
    print(result.shape)
    result['PRED_TARGET_POINT'] = result['TARGET_PERIOD'].map({'20': 'M+1', '40': 'M+2', '60': 'M+3'})
    result['ORG'] = result['FIELD'].str.split('$').apply(lambda x: '$'.join(x[1:]))
    result['ORG'] = result['ORG'].str.split('^').apply(lambda x: x[0])
    result['ORG'] = result['ORG'].str.split('_').apply(lambda x: x[0])
    result = pd.merge(result, meta_new, on='ORG', how='left')
    if len(result[result['대시보드 대분류'].isnull()]) != 0:
        raise ValueError('Need to check data..')
    result['COUNT'] = 1

    ##### 좌측 파이 차트
    # 1. 파이 차트 비율
    pie_chart = result.groupby(['DATE', 'PRED_TARGET_POINT', 'TARGET_PERIOD', '대시보드 대분류'], as_index=False).COUNT.sum()
    pie_chart['TOTAL'] = len(result)
    pie_chart['RATIO'] = pie_chart.COUNT / pie_chart.TOTAL

    # 2. 파이 차트에서 대분류별 TOP1
    pie_chart_top = result.sort_values(by=['대시보드 대분류', 'XGB_SCORE_ABS'], ascending=[True, False]).drop_duplicates(
        ['DATE', 'PRED_TARGET_POINT', 'TARGET_PERIOD', '대시보드 대분류'], keep='first').drop(['ORG', 'COUNT'], axis=1)

    
    col_rename = {'대시보드 대분류': 'VAR_SRC', '대시보드 중분류': 'VAR_TYPE', 'FIELD': 'VAR_NAME'}
    
    # 좌측 파이 차트 (1+2)
    pie = pd.merge(pie_chart, pie_chart_top, on=['DATE', 'PRED_TARGET_POINT', 'TARGET_PERIOD', '대시보드 대분류'], how='outer')
    pie = pie[['DATE', 'PRED_TARGET_POINT', 'TARGET_PERIOD', '대시보드 대분류', '대시보드 중분류', 'FIELD', 'SRC1', 'SRC2', 'DESC', 'RATIO']].rename(columns=col_rename)

    ##### 우측 순위
    # 우측 순위
    rank = result[['DATE', 'PRED_TARGET_POINT', 'TARGET_PERIOD', '대시보드 대분류', '대시보드 중분류', 'FIELD', 'SRC1', 'SRC2', 'DESC']].rename(columns=col_rename)
    rank['RANK'] = rank.index+1

    pie['TARGET_PERIOD'] = pie['TARGET_PERIOD'].astype(int)
    rank['TARGET_PERIOD'] = rank['TARGET_PERIOD'].astype(int)
    
    pie['UPDATE_DATE'] = today
    rank['UPDATE_DATE'] = today
    
    return pie, rank

def feature_selection_train_test_split_predfix(df, pred_size, target_var='MOPJ'):
    """
        input:  df : pd.DataFrame
        output: X_train : pd.DataFrame
                X_test : pd.DataFrame
                y_train : pd.DataFrame
                y_test : pd.DataFrame
        description: 
    """   
 
    X = df[df.columns.difference([target_var])]
    y = df[[target_var]]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=len(X)-pred_size,
                                                        test_size=pred_size, shuffle = False)
   
    return X_train, X_test, y_train, y_test



def xgboost(df,max_depth,eta,num_rounds, X_train, y_train, X_test, y_test):
    """
        input:  df : pd.DataFrame
                maxp_depth : int (20)
                eta : float (0.2)
        output:xgb_result : pd.DataFrame
        description:
    """   
    #학습 데이터 세트와 테스트 데이터를 DMatrix로 변환
    dtrain = xgb.DMatrix(data=X_train, label = y_train)
    dtest = xgb.DMatrix(data=X_test, label=y_test)
    params = {'max_depth' : max_depth,
              'eta' : eta,
              'lambda' : 2.0,
              'alpha' : 1.0,                            
              'eval_metric' : 'rmse',
              'early_stopping':20 }
    num_rounds = num_rounds
    early_stopping_rounds = params['early_stopping']
    # train 데이터 세트는 'train', evaluation(test) 데이터 세트는 'eval' 로 명기
    wlist = [(dtrain, 'train'), (dtest,'eval')]
    # 하이퍼 파라미터와 early stopping 파라미터를 train() 함수의 파라미터로 전달
    # # xgb_model = xgb.train(params = params, dtrain=dtrain, num_boost_round=num_rounds, evals=wlist)
    xgb_model = xgb.train(params=params, dtrain=dtrain, num_boost_round=num_rounds, early_stopping_rounds=early_stopping_rounds, evals=wlist)
    pred_probs = xgb_model.predict(dtest)
    #xgb importancce score 산출
    xgb_importance=xgb_model.get_score(fmap='',importance_type='gain')
    xgb_result=pd.DataFrame(list(xgb_importance.items()),columns=['feature', 'xgb_score'])
    return xgb_result

def lasso(X_train,y_train,alpha):
    """
        input:  X_train : pd.DataFrame
                y_train : pd.DataFrame
                alpha : float (0.01)
        output:lasso_result : pd.DataFrame
        description: 
    """   
    lasso=Lasso(alpha=alpha)
    lasso.fit(X_train,y_train)
    lasso_features=list(X_train.columns.values)
    fieldList = np.array(lasso_features).reshape(-1,1)
    coeffs = np.reshape(np.round(lasso.coef_,5),(-1,1))
    coeffs=np.concatenate((fieldList,coeffs),axis=1)
    coef_df=pd.DataFrame(coeffs,columns=['Field','Coeff'])
    lasso_result=coef_df[coef_df.Coeff != 0 ]
    return lasso_result

def corr_f(df, target_var):
    """
        input:  df : pd.DataFrame
        output:corr_result: pd.DataFrame
        description: 
    """   
    df_corr_new= pd.DataFrame()
    for col in df.columns:
        df_corr_new[col] = [df[col].corr(df[target_var])]
    corr_result=df_corr_new.T
    return corr_result

def ranksum_unique_var2(df, meta) :
    #파생변수 slicing
    df['varname'] = df['Field'].str.split('^').str[0]
    
    df_gdelt_n = df[~df.varname.str.contains('GDELT')].copy()
    df_gdelt_y = df[df.varname.str.contains('GDELT')].copy()
    df_gdelt_y['varname'] = df_gdelt_y.varname.str.rsplit('_').apply(lambda x: x[0])
    df = pd.concat([df_gdelt_n, df_gdelt_y], axis=0).sort_index()
    del df_gdelt_n, df_gdelt_y
    
    #varname -> varname_sch 변환
    df['varname_sch'] = df['varname']
    df['varname_sch'] = df['varname_sch'].str.replace('_value|_Volume|_Close_x','')
    df['varname_sch'] = df['varname_sch'].str.replace('_Close','')
    df['varname_sch'] = df['varname_sch'].str.replace('_','$')
    df.loc[df['varname_sch'].str.contains('0293|000554'),'varname_sch'] = df[df['varname_sch'].str.contains('0293|000554')]['varname_sch'].str.replace('0','') 
    df = pd.merge(df, meta, how='left', left_on ='varname_sch', right_on='VAR_NAME')
    df.drop('VAR_NAME',axis=1,inplace = True)
    unique_df = df.drop_duplicates(subset=['varname_sch'])
    return df, unique_df

def get_set_ver_q(pred_date):
    '''
    특정 예측일에 활용할 모델 버전 리턴
    
        (예측일이 포함되는 분기의 마지막 날로 모델명이 지정되어 있음)
        e.g. 예측일: 2022-12-25 (2022_4Q)--> 사용 모델 버전: v2022-12-31
    
        Args:
            pred_date(str): YYYY-mm-dd (예측 시점)
        Returns:
            str: v{YYYY-mm-dd}
    '''
    year = pred_date.split('-')[0]
    month = int(pred_date.split('-')[1])
    
    if 1 <= month <= 3:
        return f'v{year}-03-31'
    elif 4 <= month <= 6:
        return f'v{year}-06-30'
    elif 7 <= month <= 9:
        return f'v{year}-09-30'
    elif 10<= month <= 12:
        return f'v{year}-12-31'

'''
    1. 변수 재선정 단계에서는 예측하고자 하는 구간의 마지막 날(test_end_date)을 기준으로 +- n개월의 구간에 대하여
    결측/최빈 기준 필터링, 상관관계 산출 후 다중공선성 제거 등을 수행함.
    2. 일배치 전처리 단계에서는 변수 재선정 단계에서 선정된 변수들을 대상으로 이러한 필터링을 수행하지 않음.
    3. 하지만, 일배치와 동일한 전처리를 수행하기 위해 이상치 처리(original outlier2)를 수행해야 하는데
    이 때 재선정 단계에서 사용했던 test_end_date를 사용할 필요가 있음.
    4. 일배치 전처리에서는 바라봐야 하는 파일과 경로를 정의하기 위해 실행일자(test_end_date_check)를 활용함
'''

test_end_date_check = datetime.today().strftime('%Y-%m-%d')
test_end_date_check = '2024-10-20'
# test_end_date_check = crack_set_ver_last.replace('v','')

'''
전처리 기본 경로 설정
'''
# path_AI_COMMON = dlp.dataset_paths['AICOMMON'] +'/data/'
path_crack_var_data = dlp.dataset_paths['CRACK_VAR'] + f'/data/'
# path_crack_var_data = dlp.dataset_paths['CRACK_DEV'] + f'/CRACK_VAR/Xrawscaled_Yratio/'
path_crack_var_meta = dlp.dataset_paths['CRACK_VAR'] + f'/meta/'
path_crack_db_meta = dlp.dataset_paths['CRACK_DB'] + f'/meta/'

'''
3개월 주기로 갱신되는 메타성 정보들 저장하기 위한 경로 추가
'''
path_crack_set_data = dlp.dataset_paths['CRACK_SET'] + f'/data/'
# path_crack_set_data = dlp.dataset_paths['CRACK_DEV'] + f'/CRACK_SET/Xrawscaled_Yratio/'
crack_set_list = [x for x in os.listdir(path_crack_set_data)]
crack_set_list.sort()

# crack_set_ver_last = 'v2021-03-31'

# 변수재선정 & 모델재학습 주기 03-31, 06-30, 09-30, 12-31 같은 특정일 --> 매월 4째주 금요일 주기 변경
# 변수재선정 & 모델재학습 주기 변경으로 인해, 적용 시점 이전에 미리 중요변수와 모델이 생성될 수 있음.
# 따라서, 미리 중요변수와 모델이 생성되더라도 실행 시점에 해당되는 변수와 모델을 바라보기 위해 get_set_ver_q로 리턴해주는 날짜의 폴더, 모델 바라봄.

crack_set_ver_last = get_set_ver_q(test_end_date_check)
path_crack_set_data_last = path_crack_set_data + f'/{crack_set_ver_last}/'

print(f'전처리에 활용되는 crack_set_ver >> {crack_set_ver_last}')


'''
> test_end_date_check = 전처리 실행일
> test_end_date = 3개월동안 고정되는 예측 분기 마지막날
> end_date = 변수재선정을 위해 학습에 활용된 마지막날 (~= train_end_date)
> 나머지 date는 변수재선정 단계에만 필요하고, 일배치에서는 필요없음.
> 일배치에서는 고정된 변수목록을 바라보기 때문에 날짜 기준 등으로 변수를 제외하지 아니함.
'''

test_end_date = crack_set_ver_last.replace('v','')

end_date = (pd.to_datetime(test_end_date) - relativedelta(months=int(3))).strftime('%Y-%m')
end_date = end_date+ '-' + str(monthrange(year=int(end_date.split('-')[0]), month=int(end_date.split('-')[1]))[1])

# miss_min_date = (pd.to_datetime(end_date) - relativedelta(months=int(48))).strftime('%Y-%m-%d')
miss_min_date = (pd.to_datetime(test_end_date_check) - relativedelta(months=int(48))).strftime('%Y-%m-%d')

prev_yrs = (pd.to_datetime(end_date) - relativedelta(months=int(30))).strftime('%Y-%m-01')
prev_half_yr = (pd.to_datetime(end_date) - relativedelta(months=int(9))).strftime('%Y-%m-01')
prev_half_yr = (pd.to_datetime(prev_half_yr) - timedelta(days=1)).strftime('%Y-%m-%d')

params = {
    # 시계열 시작일
    'obs_start_date' : '2015-01-01',
    # 시계열 종료일
    'obs_end_date' : test_end_date_check, #test_end_date,
    # 결측치 계산 기간 시작일
    'obs_min_date_miss' : miss_min_date,
    # 결측치 계산 기간 종료일
    'obs_max_date_miss' : end_date, # '2022-03-21'
    # 데이터 필수 가용기간 시작일
    'obs_min_date' : prev_yrs, # '2017-01-01'
    # 데이터 필수 가용기간 종료일
    'obs_max_date' : prev_half_yr, # '2020-12-31'
    'obs_max_date_var0' : (pd.to_datetime(test_end_date)-relativedelta(years=5, months=0)).strftime("%Y-%m-%d"),
    # 상관계수 계산 기간 시작일
    'corr_start_date' : '2015-01-01',
    # 상관계수 계산 기간 종료일
    'corr_end_date' : prev_half_yr, # '2022-04-01'
    # 최빈값 비중 cutoff
    'mod' : 40,
    # 결측치 비중 cutoff
    'miss' : 30,
    'corr_threshold' : 0.99,
    # 이상치 처리 비중
    'anomaly_fraction' : 0.1,
    # 이상치 탐지 모델 목록
    'anom_model_name_list':['lof'],
}

'''
CRACK_SET경로 > 3개월동안 고정
1. 메타성 정보들은 Q배치에서 생성 후 > CRACK_SET경로에 저장
2. D배치에서는 Q배치 메타들이 위치한 CRACK_SET 경로의 최신 날짜 폴더 바라보면서 전처리 수행
'''

select_feat_filter = pd.read_csv(f'{path_crack_set_data}{crack_set_ver_last}/dataframe/df_select_feat_total.csv')
# meta_concat = pd.read_csv(f'{path_crack_set_data}{crack_set_ver_last}/dataframe/meta_concat.csv')

daily_crack_raw_data_path = dlp.dataset_paths['BULKDATA'] +'/data/CRACK/'
daily_common_raw_data_path = dlp.dataset_paths['BULKDATA'] +'/data/COMMON/'


# 전처리 scope 축소 > 일배치 파이프라인은 분기별 고정된 변수만 바라보면 됨.
var_list = []
for file in [l for l in glob(f'{path_crack_set_data}{crack_set_ver_last}/summary/*') if ('top_300' in l)]:
    var_list.extend(pd.read_csv(file).Field)
var_list = list(set(var_list))
var_list = pd.DataFrame(var_list).rename(columns={0:'VAR'}).VAR.apply(lambda x:x.split('^')[0]).to_list()
var_list = list(set(var_list))

# 가격예측_원장 > CRACK folder에 위치한 원장들 대상 전처리
raw_list = ['PIRA','SHIP','DAILY','DMPT']
freq_list = ['M','D','D','D']

eda_crack = []
df_crack = []
select_feat_crack = []
version_check_crack = pd.DataFrame()

for i, raw in enumerate(raw_list):
    print(raw)
    df_name = raw.lower()
    df, version, filename = latest_file_reader('CRACK', raw)
    
    version_check_crack = pd.concat([version_check_crack ,pd.DataFrame([filename,version]).T],axis=0)
    
    df, select_feat = select_feat_generator(df, version, filename, daily_crack_raw_data_path)
    df = df[df.index.astype(str) >= params['obs_start_date']]
    df = df[df.columns[df.columns.isin(var_list)]]

    if df.shape[1] != 0 :
        params['freq'] = freq_list[i]
        
        df, eda = data_preprocessing_operation(df, params)
        eda_crack.append(eda)
        df_crack.append(df)
        select_feat_crack.append(select_feat)


df_crack_whole = pd.DataFrame(index = df_crack[0].index)
for i in range(len(df_crack)):
    df_crack_whole = pd.merge(df_crack_whole, df_crack[i], left_index = True, right_index = True)

df_sf_crack_whole = pd.DataFrame()
for i in range(len(select_feat_crack)):
    df_sf_crack_whole = pd.concat([df_sf_crack_whole, select_feat_crack[i]],axis=0)

version_check_crack = version_check_crack.rename(columns={0:"RAW_FILE",1:"latest_version"})

# 가격예측_원장 > COMMON folder에 위치한 원장들 대상 전처리
raw_list = ['MV_M','MV_D','GDELT_GKG','GDELT_TV',
           'EIA_D','EIA_W', 'EIA_Q','EIA_M',
           'FRED_D','FRED_W','FRED_M', 'FRED_Q',
           'INV_BONDS','INV_CERTIFICATES','INV_COMMODITIES','INV_CURRENCIES',
           'INV_ETFS','INV_FUNDS','INV_FXFUTURES','INV_INDICES','INV_STOCKS'] #FRED_Q 제외

freq_list = ['M','D','D','D',
             'D','W','Q','M',
             'D','W','M','Q',
             'D','D','D','D',
             'D','D','D','D','D']

df_common = []
select_feat_common = []
version_check_common = pd.DataFrame()

for i, raw in enumerate(raw_list):
    print(raw)
    df_name = raw.lower()
    df, version, filename = latest_file_reader('COMMON', raw)
    
    
    version_check_common = pd.concat([version_check_common ,pd.DataFrame([filename,version]).T],axis=0)
    
    df, select_feat = select_feat_generator(df, version, filename, daily_common_raw_data_path)
    df = df[df.index.astype(str) >= params['obs_start_date']]

    df = df[df.columns[df.columns.isin(var_list)]]

    if df.shape[1] != 0 :
        params['freq'] = freq_list[i]

        df, eda = data_preprocessing_operation(df, params)
        
        df_common.append(df)
        select_feat_common.append(select_feat)


df_common_whole = pd.DataFrame(index = df_common[0].index)
for i in range(len(df_common)):
    df_common_whole = pd.merge(df_common_whole, df_common[i], left_index = True, right_index = True)

df_sf_common_whole = pd.DataFrame()
for i in range(len(select_feat_common)):
    df_sf_common_whole = pd.concat([df_sf_common_whole, select_feat_common[i]],axis=0)

version_check_common = version_check_common.rename(columns={0:"RAW_FILE",1:"latest_version"})

df_select_feat_total = pd.concat([df_sf_crack_whole, df_sf_common_whole], axis=0)
version_check_total = pd.concat([version_check_crack, version_check_common], axis=0)

path = f'{path_crack_var_data}v{test_end_date_check}/Monitoring/'
if not os.path.exists(path):
    os.makedirs(path, exist_ok = True)
version_check_total.to_csv(f'{path}prep_rawdata_version_check.csv')

# 2015-01-01부터 오늘까지의 날짜 리스트를 생성하여, 전처리가 끝난 dataframe 결합 후 빈 값은 보간 처리
df_bizday = pd.DataFrame(index=pd.date_range(start='2015-01-01', end=test_end_date_check, freq='b'))
df_bizday.index.name = 'Date'

df_total = merge_dfs([df_bizday, df_crack_whole, df_common_whole], 'left')
df_total = remove_missing(df_total)
# df_total.dropna(how='all', axis=1, inplace=True) # 변수가 모두 null 값인 경우, dropna

lst_shift_len = range(10, 80, 10)
for sl in lst_shift_len:

    # 기존 방식 TOP30
    top30 = pd.read_csv(f'{path_crack_set_data}v{test_end_date}/summary/top30_CRACK_{end_date}_{sl}.csv').drop(['Unnamed: 0', 'Unnamed: 0.1', 'Unnamed: 0.1.1'], axis=1, errors='ignore')
    top30 = top30[['Field', 'new_rank']]#.sort_values(by=['new_rank'], ignore_index=True)
    # top300 = top300.iloc[:30, :]
    top30['VAR_NAME_ORG'] = top30.Field.str.split('^', n=1).apply(lambda x: x[0])

    # 원장 별 비중 반영 TOP30
    top30_ratio = pd.read_csv(f'{path_crack_set_data}v{test_end_date}/summary/top30_ratio_CRACK_{end_date}_{sl}.csv').drop(['Unnamed: 0', 'Unnamed: 0.1', 'Unnamed: 0.1.1'], axis=1, errors='ignore')
    top30_ratio = top30_ratio[['Field', 'new_rank']]
    top30_ratio['VAR_NAME_ORG'] = top30_ratio.Field.str.split('^', n=1).apply(lambda x: x[0])

    ######## 원변수 시계열 데이터 가져오기
    df_total_top30 = df_total[df_total.columns.intersection(top30.VAR_NAME_ORG.unique())]
    df_total_top30_ratio = df_total[df_total.columns.intersection(top30_ratio.VAR_NAME_ORG.unique())]

    # Interpolation
    df_total_top30 = remove_missing(df_total_top30)
    df_total_top30_ratio = remove_missing(df_total_top30_ratio)

    ######## 파생변수 생성하기
    df_ti_top30 = get_ti_var(df_total_top30, select_feat_filter)
    df_ti_top30_ratio = get_ti_var(df_total_top30_ratio, select_feat_filter)

    ######## TOP30 원변수/파생변수 시계열 데이터 가져오기
    df_ti_top30 = df_ti_top30[df_ti_top30.columns.intersection(top30.Field.tolist())].loc[params['obs_start_date']:test_end_date_check]
    df_ti_top30_ratio = df_ti_top30_ratio[df_ti_top30_ratio.columns.intersection(top30_ratio.Field.tolist())].loc[params['obs_start_date']:test_end_date_check]

    # 원변수에서 못가져온 변수들 가져오기
    df_ti_top30_ = get_data(df_total.copy(), df_total_top30, top30, df_ti_top30, select_feat_filter)
    df_ti_top30_ratio_ = get_data(df_total.copy(), df_total_top30_ratio, top30_ratio, df_ti_top30_ratio, select_feat_filter)

    ######## LOG & SCALE 실행
    df_ti_top30_ = log_trans_and_scale_top30(params,df_ti_top30_, sl, end_date)
    df_ti_top30_ratio_ = log_trans_and_scale_top30(params,df_ti_top30_ratio_, sl, end_date)

    path = f'{path_crack_var_data}v{test_end_date_check}/TRAIN_TEST_SET/'

    if not os.path.exists(path):
            os.makedirs(path, exist_ok = True)

    df_ti_top30_.to_csv(f'{path}X_top30_CRACK_v{test_end_date}_{test_end_date_check}_{sl}.csv')
    df_ti_top30_ratio_.to_csv(f'{path}X_top30_ratio_CRACK_v{test_end_date}_{test_end_date_check}_{sl}.csv')


from crack_packages import DBOpenCrack
dbo = DBOpenCrack.DBOpenCrack(True,'RECENT')
meta_concat = dbo.select_from_var_meta()

'''
대시보드 화면 > 개별인자영향도를 산출하기 위해서는
일별 ranksum 결과물(shift_len = 20, 40, 60)이 필요
해당 결과물을 집계하여 CRACK_DB에 적재
'''

col_target = 'DAILY$CRACK'

for shift_len in range(20,80,20):

    sf_meta = pd.read_csv( f'{path_crack_set_data}v{test_end_date}/summary/top_300_CRACK_{end_date}_{shift_len}.csv') # 해당 분기의 TOP300 변수 호출
    sf_meta = sf_meta.sort_values(by=['new_rank'], ignore_index=True).drop_duplicates(keep='first')
    df_top300 = sf_meta.copy()
    # 파생변수 생성을 위해 GDELT 변수와 GDELT 외 변수를 분리하여 저장 (GDELT의 경우, 파생변수 생성 처리를 위해 원변수_ARTVOL, _TONE 등의 변수를 호출해야 함)
    non_gdelt_ = [u for u in df_top300.Field if ('^VOLTON' not in u) and ('^POLTON' not in u) and ('^VOLPOL' not in u)]
    non_gdelt_ = pd.DataFrame(non_gdelt_).rename(columns={0:'VAR'}).VAR.apply(lambda x:x.split('^')[0])

    gdelt_ = list(set(df_top300.Field.apply(lambda x:x.split('^')[0])) - set(non_gdelt_))

    if len(gdelt_) != 0:
        gdelt_temp = []
        for var in ['_ARTVOL','_TONE','_POLARITY','_ART']:
            gdelt_temp.extend([t+var for t in gdelt_])
        col_list = set(non_gdelt_) | set(gdelt_temp)
    else:
        col_list = set(non_gdelt_)

    '''TOP300 파생변수 생성'''
    ti_total = df_total[df_total.columns[df_total.columns.isin(col_list)]]

    df_src = pd.DataFrame({'COL': ti_total.columns})
    df_src['SRC'] = df_src.COL.str.split('$', n=1).apply(lambda x: x[0])

    data_ti, df_add7, ti_only = derived_var2(ti_total, ti_total, select_feat_filter)

    gdelt_input = ti_total
    gdelt_input = gdelt_input[gdelt_input.columns.intersection(df_src[df_src.SRC=='GDELT'].COL.tolist())].copy()
    gdelt_input.index.name = 'DATE'
    gkg_ti, df_gkg = generate_gdelt_var(gdelt_input, select_feat_filter)

    dropped_col = list(set(ti_total.columns) - set(data_ti.columns))
    '''
    GDELT 외 변수 > 파생 생성 대상 원 변수목록(data_ti) 및 해당 변수들의 파생목록(ti_only)
    GDELT 변수 > TV파생, GKG파생, 원변수
    ti_total[dropped_col] > 파생 생성 대상에 해당되지 않아 변수 목록에 포함되지 못한 TOP300 변수
    위의 변수 목록 모두 merge하여 df_ti_total 생성
    '''
    df_ti_total = reduce(lambda left, right: pd.merge(left, right, left_index=True, right_index=True, how='outer'),
              [data_ti, ti_only, df_gkg, ti_total[dropped_col]])

    pred_size = 1

    # TOP300 변수 목록으로 filtering
    top300_daily_df = df_ti_total[df_ti_total.columns[df_ti_total.columns.isin(df_top300.Field)]]
    top300_daily_df_log = log_trans_and_scale(params, top300_daily_df, shift_len, end_date) # log 변환
    top300_daily_df_log.sort_index(inplace=True) # 날짜순 정렬

    top300_daily_df_log.drop(col_target, axis=1, inplace=True, errors='ignore')
    top300_daily_df_log = pd.merge(df_bizday, top300_daily_df_log, left_index= True, right_index = True, how='left') # ~ today (business days 기준)으로 filtering
    top300_daily_df_log = remove_missing(top300_daily_df_log) # 빈 값이 있을 경우, 보간

    target = dbh.select_from_target_crack().set_index('DATE')[f'CRACK_CHGRAT{shift_len}'] # ranksum을 수행하기 위해 target 호출
    target = target.to_frame(col_target)
    target = pd.merge(df_bizday, target, left_index= True, right_index = True, how='left')
    target.fillna(method='ffill', inplace=True)
    target.fillna(method='bfill', inplace=True)

    top300_daily_df_log = pd.merge(top300_daily_df_log, target, left_index=True, right_index=True, how='left')

    top300_daily_df_log.fillna(axis=1, method='ffill', inplace=True)
    top300_daily_df_log.fillna(axis=1, method='bfill', inplace=True)

    X_train, X_test, y_train, y_test = feature_selection_train_test_split_predfix(top300_daily_df_log, pred_size+shift_len, col_target)

    # XGBoost parameters
    max_depth = 20
    eta = 0.2
    num_rounds = 100
    alpha = 0

    # Corr / Lasso / XGBoost 개별 스코어 산출
    corr_result = corr_f(top300_daily_df_log, col_target)
    lasso_result = lasso(X_train, y_train, alpha)
    xgb_result = xgboost(top300_daily_df_log, max_depth, eta, num_rounds, X_train, y_train, X_test, y_test)

    # Ranksum
    corr_result.reset_index(inplace = True)
    corr_result.columns = ['feature','0']

    m1 = pd.merge(lasso_result, xgb_result, left_on='Field',right_on='feature', how='left')
    m1.drop('feature', axis =1 , inplace = True)

    ranksum = pd.merge(m1, corr_result, left_on='Field',right_on='feature', how='left')
    ranksum.drop('feature', axis =1 , inplace = True)
    ranksum.loc[:,['Field','xgb_score','Coeff','0']]
    ranksum.columns = ['Field','Xgb_score','Lasso_Coeff','Corr']


    scores = ranksum.loc[:,['Xgb_score','Lasso_Coeff','Corr']].apply(pd.to_numeric)
    scores['Field'] = ranksum['Field']
    scores =scores.loc[:,['Field','Xgb_score','Lasso_Coeff','Corr']]

    xl = list(map(math.fabs,list(scores['Xgb_score'])))
    scores['Xgb_score_abs'] = xl

    lc = list(map(math.fabs,list(scores['Lasso_Coeff'])))
    scores['Lasso_Coeff_abs'] = lc

    corr = list(map(math.fabs,list(scores['Corr'])))
    scores['Corr_abs'] = corr

    xgb_rank_table=pd.DataFrame(sorted(list(set(scores['Xgb_score_abs'].dropna())), reverse = True))
    xgb_rank_table.reset_index(inplace = True)
    xgb_rank_table['index']=xgb_rank_table['index'].apply(lambda x : x+1)
    xgb_rank_table.columns = ['Xgb_score_rank', 'Xgb_score_abs']

    lasso_rank_table=pd.DataFrame(sorted(list(set(scores['Lasso_Coeff_abs'].dropna())), reverse = True))
    lasso_rank_table.reset_index(inplace = True)
    lasso_rank_table['index']=lasso_rank_table['index'].apply(lambda x : x+1)
    lasso_rank_table.columns = ['Lasso_Coeff_rank', 'Lasso_Coeff_abs']

    corr_rank_table=pd.DataFrame(sorted(list(set(scores['Corr_abs'].dropna())), reverse = True))
    corr_rank_table.reset_index(inplace = True)
    corr_rank_table['index']=corr_rank_table['index'].apply(lambda x : x+1)
    corr_rank_table.columns = ['Corr_rank', 'Corr_abs']

    scores = pd.merge(scores, lasso_rank_table, left_on= 'Lasso_Coeff_abs',right_on ='Lasso_Coeff_abs', how = 'left')
    scores = pd.merge(scores, xgb_rank_table, left_on= 'Xgb_score_abs', right_on = 'Xgb_score_abs', how = 'left')
    scores = pd.merge(scores, corr_rank_table, left_on= 'Corr_abs',right_on = 'Corr_abs', how = 'left')

    scores = scores.loc[:, ['Field','Xgb_score','Xgb_score_abs','Xgb_score_rank','Lasso_Coeff','Lasso_Coeff_abs','Lasso_Coeff_rank','Corr','Corr_abs','Corr_rank', ]]

    scores_dropna = scores.dropna(how = 'any')
    scores_filtered = scores_dropna[scores_dropna['Xgb_score_abs']>0]
    scores_filtered = scores_filtered[scores_filtered['Corr_abs']>0]
    scores_filtered['ranksum'] = scores_filtered['Xgb_score_rank'] + scores_filtered['Lasso_Coeff_rank'] + scores_filtered['Corr_rank']
    scores_filtered.sort_values(by='ranksum', ascending=True, inplace=True)

    lst_rank = ['Xgb_score_rank', 'Lasso_Coeff_rank', 'Corr_rank']
    for col in lst_rank:
        col_ind = scores_filtered.columns.tolist().index(col)
        map_rank = dict(zip(sorted(scores_filtered[col]), list(range(1, len(scores_filtered)+1))))
        scores_filtered.insert(col_ind+1, f'{col}1', scores_filtered[col].map(map_rank))
        del col, col_ind, map_rank
    col_ind = scores_filtered.columns.tolist().index('ranksum')
    scores_filtered.insert(col_ind+1, 'ranksum1', scores_filtered[[l+'1' for l in lst_rank]].sum(axis=1))
    scores_filtered.insert(scores_filtered.columns.tolist().index('ranksum1')+1, 'new_rank', list(range(1, len(scores_filtered)+1)))

    remove_ohlcv = scores_filtered.copy()
    remove_ohlcv.insert(0, 'Field_ORG', remove_ohlcv.Field.copy())
    for i in ['_', '$']:
        for s in ['OPEN', 'HIGH', 'LOW', 'CLOSE', 'VOLUME', 'VALUE']:
            remove_ohlcv.Field = remove_ohlcv.Field.str.replace(i+s, '', regex=False)
            del s

    sf_meta , sf_meta_uniq = ranksum_unique_var2(remove_ohlcv, meta_concat)

    sf_meta = sf_meta.drop(['Field'], axis=1).rename(columns={'Field_ORG': 'Field'})
    sf_meta_uniq = sf_meta_uniq.drop(['Field'], axis=1).rename(columns={'Field_ORG': 'Field'})

    path = f'{path_crack_var_data}v{test_end_date_check}/result/'
    if not os.path.exists(path):
        os.makedirs(path, exist_ok = True)

    scores_filtered.to_csv(f'{path}scores_filtered_CRACK_{test_end_date_check}_{shift_len}.csv', encoding='utf-8-sig')
    sf_meta.to_csv(f'{path}sf_meta_CRACK_{test_end_date_check}_{shift_len}.csv')
    sf_meta_uniq.to_csv(f'{path}sf_meta_CRACK_uniq_{test_end_date_check}_{shift_len}.csv')

# ranksum 결과 활용하여 개별인자영향도(pie, rank) 산출 및 DB 적재
df_pie = pd.DataFrame()
df_rank = pd.DataFrame()

for shift_len in [20, 40, 60]:
    try:
        pie, rank = select_index_influence(path_crack_var_data, test_end_date_check, shift_len)
        df_pie = pd.concat([df_pie, pie], axis=0, ignore_index=True)
        df_rank = pd.concat([df_rank, rank], axis=0, ignore_index=True)
        del pie, rank
    except Exception as err:
        print(test_end_date_check, shift_len, err)

dbh.insert_into_crack_index_influence_pie(df_pie)
dbh.insert_into_crack_index_influence_rank(df_rank)
