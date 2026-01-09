# -*- coding: utf-8 -*-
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

from eyai import DBHelper
from eyai import technical_indicator

TA = technical_indicator.TA()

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

def data_preprocessing(df, param):
    df_result, df_eda = preprocess2(df, param)
    if type(df_result) != type(None):
        df_result.index.name = 'DATE'

        src1_name = param['raw_file_name']
        if src1_name == 'PIRA_ENERGY':
            src1_name = 'PIRA_M'
        elif src1_name in ['GDELT_GKG', 'GDELT_TV']:
            src1_name = src1_name + '_' + param['freq']

        df_eda['EDA_FILE_SRC'] = src1_name
    return df_result, df_eda

def preprocess2(df, params):
    
    raw_file_name = params['raw_file_name'] # 데이터 원장 명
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

    print(raw_file_name + ' 처리 시작')
    # cleanse & standardize
    print('data_proc')
    df = data_proc(df) # 날짜 중복 제거
    print(f'after data proc shape: {df.shape}')
    # 분산 0 변수 제거
    print('remove_var_zero')
    df = remove_var_zero(df)
    print(f'after remove_var_zero shape: {df.shape}')

    # bday 기준 날짜 표준화
    print('sync_date')
    df = sync_date(df, obs_start_date, obs_end_date, freq)
    df.index.name = 'Date'
    if df.index.dtype != '<M8[ns]':
        raise ValueError('Need to make index to Date.. (sync_date error)')
    print(f'after sync date shape: {df.shape}')

    print('EDA')
    denom = biz_cnt(obs_min_date_miss, obs_max_date_miss) # 원장 주기 별 데이터 최대 point 수
    # EDA

    eda = EDA(df, freq, obs_min_date, obs_max_date, obs_min_date_miss, obs_max_date_miss, denom, obs_start_date)

    # 결측 최빈 값 기준 필터링
    print('결측 + 최빈')
    df, eda = data_filtering(df, eda, miss, mod)
    print(f'after data_filtering shape: {df.shape}')

    eda.index.name = 'FEATURE'
    
    # 보간
    print('remove_missing')
    df = remove_missing(df)
    print(f'after remove missing shape: {df.shape}')

    if 'INV' in raw_file_name:
        # 변화율 제거
        df_close = remove_pct_chg(df)
        # 시가/고가/저가 제거
        df = remove_ohl(df_close)

    print('Corr')
    # 상관계수 matrix 계산
    df_corr = get_corr(df, corr_start_date, corr_end_date)
    print('remove_corr')
    var_list, df_corr_rm = remove_corr(df_corr, df, corr_threshold) # 동일 원장 내 다중 공선성 제거 (상관계수 0.99 제거)
#     print(f'after remove corr shape: {df_corr_rm.shape}')

#     # 기존 이상치 탐지
    df = df_corr_rm.copy()
    df.index.name = 'Date'
    df = df.reset_index()
    eda.index.name = 'Index'
    eda = eda.reset_index()

    eda = eda[eda.Index.isin(df.columns)]
    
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
        if df[col].astype(str).str.contains('%').any():
            df[col] = df[col].str.rstrip('%')
            df[col] = df[col].str.replace(',','').astype(float) /100
        elif df[col].astype(str).str.contains(',').any():
            try:
                df[col] = df[col].str.replace(',','').astype(float)
            except Exception as err:
                df[col] = df[col].str.replace(',','')
                df[col] = df[col].apply(value_to_float)
                print(err)
        if df[col].astype(str).str.contains("K|M|B").any():
            df[col] = df[col].apply(value_to_float)
        if df[col].astype(str).str.contains("-").any():
            df[col] = [np.nan if x=='-' else x for x in df[col]]
        if df[col].astype(str).str.contains("-").any():
            df[col] = [np.nan if x=='--' else x for x in df[col]]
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
    print(f'1. obs_str_date: {obs_str_date}')
    print(f'1. data.shape: {data.shape}')
    #최소 관측 기간 전후의 관측값이 존재하는 변수만 선택
    data = data.loc[:, get_valid(data, obs_min_date, obs_max_date)]
    print(f'2. obs_min_date: {obs_min_date}')
    print(f'2. obs_max_date: {obs_max_date}')
    print(f'2. data.shape: {data.shape}')
    # 결측율 계산용 dataframe
    data_missing = data[(obs_min_date_miss <= data.index) & (data.index < obs_max_date_miss)]
    print(f'3. data_missing.shape: {data_missing.shape}')
    # 기존 df column 순으로 정렬
    data = data.filter(fix_col)
    try:
    # 기본 요약 통계량 산출
        data_desc = data.describe(include = "all").transpose().reset_index(drop = False)

        # 변수 type, 결측, 이상치 개수 등 산출
        eda = pd.DataFrame({"type":data.dtypes, 
                            "n_outliers": data.apply(get_num_outliers_IQR, axis = 0),
                            'n_mode':[(data[x]==data[x].mode()[0]).sum() for x in data]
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
        eda["mode_ratio"] = [a/(b+1e-10) * 100 for a,b in zip(eda.n_mode, eda["count"])]

        eda.index = eda['index']
        eda.drop(['index'], inplace = True, axis = 1)

        # 변수 최초/마지막 관측 일자 
        eda['last_valid'] = data.apply(pd.Series.last_valid_index)
        eda['first_valid'] = data_full.apply(pd.Series.first_valid_index)

        eda = eda.reindex(columns=['type', 'count', 'freq','first_valid','last_valid', 'missing_rate_BIZ', 'n_outliers',
                                   'outliers_ratio','mean', 'std', "n_mode", "mode_ratio", 'skew', 
                                   'kurt', 'min', '25%', '50%', '75%', 'max'])
        eda.index.rename = "Index"
        eda = eda[eda.index != 'Date']
        return eda
    except Exception as e:
        print(e)
        
        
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

    # # save data
    # dbh.insert_into_set(STEP = 'OUTL_FULL', SET_VER = SET_VER_20, DATA_VER = VAR_VER, DESC = 'SET OUTL full', DF = outl_result_sorted)

    # remove OHL
    outl_result_drop_ohl = remove_ohl(outl_result_sorted)

    # Get outlier treated data
    data = outl_result_drop_ohl.copy()
    print(f'original_outlier) Output: {data.shape}')
    
    return data.set_index(['Date']), out_changed, outliers

def get_valid(data, obs_min_date='2018-01-01', obs_max_date='2021-01-01'):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 

    # first date 시점 이전에 최소 한번 관측 & last_date 시점 이후에 최소 한번 관측된 변수 추출
    first_valid = data.apply(pd.Series.first_valid_index) # 처음으로 nan 아닌 날짜 
    valid_col = first_valid[first_valid < obs_min_date].index.values # 
    
    if obs_max_date != None:
        last_valid = data.apply(pd.Series.last_valid_index)

        valid_col2 = last_valid[last_valid.astype(str) >= obs_max_date].index.values
        valid_col = np.intersect1d(valid_col, valid_col2)     
    return valid_col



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

def gdelt_set_index_date(df):
    if 'DATE' in df.columns:
        df.rename(columns={'DATE': 'Date'}, inplace=True)
        df.set_index('Date', inplace=True)
    elif 'Date' in df.columns:
        df.set_index('Date', inplace=True)
    else:
        df.index.name = 'Date'
    df.index = pd.to_datetime(df.index)
    return df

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

def ag_cluster (clust, dist_th, linkage_) :
    
    model = AgglomerativeClustering(n_clusters=clust, distance_threshold = dist_th, linkage = linkage_)
    return dist_th, linkage_, model

def raw_to_corr_mat(df_raw):
    raw_input = df_raw.iloc[:,1:] # 첫 열 date 제외
    raw_corr_mtrx = raw_input.corr() # covariance matrix 생성
    raw_corr_mtrx_abs = raw_corr_mtrx.abs() # 절대값으로 변환
    return raw_corr_mtrx_abs


def cluster(raw, corr_mat ,clust, dist_th, linkage_):
    dist_th, linkage_, model = ag_cluster(clust, dist_th, linkage_)
    x_mtrx = model.fit(corr_mat)
    x_mtrx_result = pd.DataFrame(x_mtrx.labels_)
    rm_date = raw.iloc[:,1:]
    x_mtrx_result['var_name'] = rm_date.columns
    x_mtrx_result.rename(columns = {0:'cluster_num'}, inplace = True)
    x_mtrx_result.sort_values(by='cluster_num', inplace = True)

    return x_mtrx_result

def get_org_var_name(var_name : str):
    org_var_name = var_name.split('_')[0]
    return org_var_name

def cluster_naph_total(df, var_meta):
    corr_mtrx_abs = raw_to_corr_mat(df)
    print('corr_mtrx_abs done..')
    x_mtrx_result = cluster(df, corr_mtrx_abs, None, 3, 'single')
    print('x_mtrx_result done..')
    x_mtrx_result = x_mtrx_result.loc[:,['var_name', 'cluster_num']]
    x_mtrx_result.columns = ['VAR_NAME_ticker', 'Cluster']
    featname_org = [get_org_var_name(idx) for idx in x_mtrx_result.VAR_NAME_ticker]
    x_mtrx_result['VAR_NAME_META'] = featname_org
    clust_summary = pd.merge(x_mtrx_result, var_meta, left_on = 'VAR_NAME_META', right_on = 'VAR_NAME', how = 'left')
    return clust_summary


def selectKBest_without_shuffle_predfix(datetime, df, target, pred_size):
    """
        input: datetime : pd.DataFrame
                df : pd.DataFrame
                target : pd.DataFrame
        output:selectkbest_result : pd.DataFrame
        description: 
    """

#     target_name = list(target.columns)
    target.index.name = 'Date'
    target = target.reset_index()
    target.Date = pd.to_datetime(target.Date)
    target_name = list(target.columns)[1] 
    merge_date = pd.merge(datetime, df, left_on='Date',right_on='Date', how='left')
    merge_target = pd.merge(merge_date, target, left_on='Date',right_on='Date', how='left')
    merge_target.drop(['Date'],axis=1, inplace = True) # choyoonjae
#     merge_target = merge_target.replace(r'\W+','', regex=True)
#     merge_target.replace('.', np.nan, regex=False, inplace = True)
#     merge_target = merge_target.apply(pd.to_numeric)
#     merge_target.dtypes[merge_target.dtypes != np.float]
    X = merge_target[merge_target.columns.difference([target_name])]
    y = merge_target.loc[:,target_name]
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=len(X)-pred_size,  
                                                        test_size=pred_size, shuffle = False)
    selector = SelectKBest(score_func=f_regression, k='all')
    ## 학습데이터에 fit_transform 
    X_train_selected = selector.fit_transform(X_train, y_train)
    ## 테스트 데이터는 transform
    X_test_selected = selector.transform(X_test)
    #X_train_selected.shape, X_test_selected.shape
    all_names = list(merge_target.columns)
    scores = selector.scores_[selector.get_support()]
    names_scores = list(zip(all_names, scores))
    ns_df = pd.DataFrame(data = names_scores, columns=['Feat_names','F_Scores'])
    selectkbest_result = ns_df.sort_values(['F_Scores','Feat_names'], ascending =[False,True])
    return selectkbest_result


def selectKBest_threshold_cus(selectkbest_result, threshold):
    """
    input: selectkbest_result : pd.DataFrame
    output:selectkbest_ranking : pd.DataFrame
    description: 
    """
    #########
    selectkbest_result = selectkbest_result[selectkbest_result.F_Scores >= 0] # F-Score 가 negative 인것 제외
    remove = selectkbest_result[selectkbest_result.F_Scores > 100000].Feat_names.tolist() # F-Score 가 다른 값에 비해 압도적으로 큰 것 제외 후, 파생변수 생성시 추가
    for i in remove:
        selectkbest_result = selectkbest_result[selectkbest_result.Feat_names != i]
    #########
    selectkbest_result['cum_sum'] = selectkbest_result['F_Scores'].cumsum()
    selectkbest_result['cum_perc'] = 100*selectkbest_result['cum_sum']/selectkbest_result['F_Scores'].sum()
    included = selectkbest_result['cum_perc'] <= threshold
    result = selectkbest_result.loc[included,:]
    return result, remove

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
        pct_chg5 =  TA.ROC(ohlcv, period = 5, column = col)
        pct_chg10 = TA.ROC(ohlcv, period = 10, column = col)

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
                        pct_chg5,
                        pct_chg10,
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
        
        del pct_chg5 
        del pct_chg10
        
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


    
def log_trans_and_scale(params, df_merge, shift_len):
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
    df_scaled = scale(log_result, 'robust')
    if scaler_name != None:
        df_scaled = scale(log_result, scaler_name)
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


def scale(df : pd.DataFrame, scaler_name : str):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """     
    if scaler_name == 'minmax':
        scaler = MinMaxScaler()
        ret = scaler.fit_transform(df)
    elif scaler_name == 'robust':
        scaler = RobustScaler()
        ret = scaler.fit_transform(df)
    elif scaler_name == 'standard':
        scaler = StandardScaler()
        ret = scaler.fit_transform(df)
    elif scaler_name == 'normalizer':
        scaler = Normalizer()
        ret = scaler.fit_transform(df)
    elif scaler_name == 'maxabs':
        scaler = MaxAbsScaler()
        ret = scaler.fit_trainsform(df)
    else:
        print('Error : choose right scaler')
#         dlp.log('Error : choose right scaler')
        return
    ret = pd.DataFrame(ret, columns = df.columns, index = df.index)
    return ret


def merge_dfs(lst, how):
    return reduce(lambda left, right: pd.merge(left, right, left_index=True, right_index=True, how=how), lst)

# def cols_to_numeric(df):
#     col = df.dtypes == object
#     col = col[col==True]
#     if len(col) != 0:
#         print(f'Columns to numeric:\n{col}')

#         for ind in col.index:
#             df[ind] = df[ind].str.replace(',,', '')
#             df[ind] = df[ind].str.replace(',', '')
#             df[ind] = df[ind].str.replace(' ', '')
#             df[ind] = pd.to_numeric(df[ind])
#             del ind
#     return df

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


def feature_selection_train_test_split_predfix(df, pred_size, target_var='MOPJ'):
    """
        input:  df : pd.DataFrame
        output: X_train : pd.DataFrame
                X_test : pd.DataFrame
                y_train : pd.DataFrame
                y_test : pd.DataFrame
        description: 
    """   
 #   del df['Naphtha MOPJ','MOPJ_M_ti_MA5','MOPJ_M_ti_MA10','MOPJ_M_ti_MA20','MOPJ_M_ti_EMA5','MOPJ_M_ti_EMA10','MOPJ_M_ti_DIFF5','MOPJ_M_ti_DIFF10','MOPJ_M_ti_pct_chg5','MOPJ_M_ti_pct_chg10','MOPJ_M_ti_MACD10','MOPJ_M_ti_MACD20','MOPJ_M_ti_StochRSI10','MOPJ_M_ti_StochRSI20','MOPJ_M_ti_BBU10','MOPJ_M_ti_BBL10','MOPJ_M_ti_BBU20','MOPJ_M_ti_BBL20','MOPJ_M_ti_EnvU10','MOPJ_M_ti_EnvL10','MOPJ_M_ti_EnvU20','MOPJ_M_ti_EnvL20','MOPJ_M','MOPJ_M+1','MOPJ_M+2']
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

        # print(f'len(col_gdelt_n_ti_n) : {len(col_gdelt_n_ti_n)}')
        # print(f'len(col_gdelt_n_ti_y) : {len(col_gdelt_n_ti_y)}')
        lst_col_ti = []
        if len(col_gdelt_n_ti_y) != 0:
            for q in col_gdelt_n_ti_y:
                lst_col_ti.append(q)
                del q
        df_q = []
        # print(f'lst_col_ti: {lst_col_ti}')
        # print(f'len(df_q) : {len(df_q)}')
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
        # print(ti.shape, temp_gdelt_n_ti_n.shape, df_gdelt_y_ti_y.shape, temp_gdelt_y_ti_n.shape)
        # print(len(lst_temp))
        if len(df_q) != 0:
            lst_temp.append(df_q)
        # print(len(lst_temp))

        temp = reduce(lambda left, right: pd.merge(left, right, left_index=True, right_index=True, how='inner'),
                      lst_temp)
        # print(temp.shape)
        
        tt = pd.DataFrame({'COL': temp.columns})
        if '_x' in tt.columns or '_y' in tt.columns:
            ValueError('Need to check data.. (def get_data..)')
        return temp


def log_trans_and_scale_top30(params, df, sl):

    result = log_trans_and_scale(params, df, sl)
    result.index = df.index.tolist()
    result.index.name = 'Date'
    
    if df[df.columns.difference(result.columns)].shape[1] != 0:
        col_ind = df.index
        temp = remove_missing(df[df.columns.difference(result.columns)])
        
        result = log_trans_and_scale(params, temp, sl)
        df.index = col_ind
        print(f'result.shape: {result.shape}, df.shape: {df.shape}')

        result = pd.merge(result, df, left_index=True, right_index=True, how='outer')
    return result

def pred_split_train_test_data(target, df, num_type, sl, start_date, end_date, test_end_date):

    end_date_plus_one = (pd.to_datetime(end_date) + timedelta(1)).strftime('%Y-%m-%d')

    df = pd.merge(df, target, left_index=True, right_index=True, how='left')
    df.interpolate('linear', inplace=True)
    df.fillna(method='bfill', inplace=True)
    df.fillna(method='ffill', inplace=True)

    X = df.drop(['DAILY$NAPH$ASIA$NAPH$CRACK$DOLLARPERMT'], axis=1, errors='ignore')
    y = target[['DAILY$NAPH$ASIA$NAPH$CRACK$DOLLARPERMT']]

    X = pd.concat([X.loc[start_date:end_date, :], X.loc[end_date_plus_one:test_end_date, :]], axis=0)
    y = pd.concat([y.loc[start_date:end_date, :], y.loc[end_date_plus_one:test_end_date, :]], axis=0)

    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=X.loc[start_date:end_date, :].shape[0], test_size=X.loc[end_date_plus_one:, :].shape[0], shuffle = False)
    return X_train, X_test, y_train, y_test

def export_pickle(df, file_name):
    import gzip
    import pickle
    print(f'Exporting {file_name}')
    with gzip.open(file_name, 'wb') as f:
        pickle.dump(df, f)

def import_pickle(file_name):
    import gzip
    import pickle
    print(f'Importing {file_name}')
    with gzip.open(file_name, 'rb') as f:
        df = pickle.load(f)
    return df

def df_target(target=None, target_end_date=None):
    '''
    usage: DASHBOARD_1_2_7
    '''
    import DBHelperCrack
    import pandas as pd
    import numpy as np
    from functools import reduce
    from datetime import datetime
    
    if target_end_date == None:
        # target 데이터에서 end_date 지정하기
        raise ValueError('define target_end_date.. (YYYY-MM-DD)')
    else:
        target_end_date = str(target_end_date)
    
    target_var = f'{target}_VAL'
    
    dbh = DBHelperCrack.DBHelperCrack(False)
    df = pd.DataFrame()
    if target == 'CRACK':
        df = pd.concat([df, dbh.select_from_target_crack()], axis=0, ignore_index=True)
    elif target == 'BRENT':
        df = pd.concat([df, dbh.select_from_target_brent()], axis=0, ignore_index=True)
    else:
        raise ValueError("Need to choose target between 'CRACK' and 'BRENT'..")
    
    # check date duplicates
    dup = df[df.duplicated(['DATE'], keep=False)].copy()
    if len(dup) != 0:
        raise ValueError(f'There are duplicates in DATE column.. {dup.DATE.unique()}')
    else:
        del dup
    
    # Business day 날짜 동일한지 확인
    len_bizday = pd.date_range(start=df.DATE.min(), end=df.DATE.max(), freq='b').strftime('%F')
    if len(df) != len(len_bizday):
        set_biz = set(len_bizday)
        set_target = set(df)
        missing_biz = sorted(set_biz.difference(set_target), index=set_biz.index)
        raise ValueError(f'There are missing business days in DATE column.. {dup.DATE.unique()}')
    else:
        del len_bizday
    
    # Business Days 기준 )
    # DB 내 target 데이터의 [최근 날짜] 와 [조회시점 (target_end_date)] 사이에 데이터가 없을 경우,
    # 1. target 에서 [최근 날짜] 로 [조회시점 (today)] 까지 forward fill 실행
    # 2. CHGRAT 재산출
    missing_dates = pd.date_range(start=df.DATE.max(), end=target_end_date, freq='b',
                                  closed='right').strftime('%F').tolist() # >> closed:'right' > start 날짜 미포함
    if len(missing_dates) != 0:
        print(f'Missing data in the following business days:\n>> {list(missing_dates)}')
        df_miss = pd.DataFrame({'DATE': missing_dates})
        df_miss[target_var] = np.nan
        
        col_update_date = df[['UPDATE_DATE']].copy()
        df = pd.concat([df[['DATE', target_var]], df_miss], axis=0, ignore_index=True).fillna(method='ffill').set_index('DATE')
        del df_miss
        
        result = [df]
        for shift_len in range(10, 80, 10):
            df_daily = df.copy()
            df_daily[f'{target}_CHGVAL{shift_len}'] = df_daily[target_var] - df_daily[target_var].shift(shift_len)
            df_daily[f'{target}_CHGRAT{shift_len}'] = df_daily[f'{target}_CHGVAL{shift_len}'] / abs(df_daily[target_var].shift(shift_len))
            df_daily.drop([f'{target}_CHGVAL{shift_len}', target_var], axis=1, inplace=True)
            df_daily[f'{target}_CHGRAT{shift_len}'].fillna(method='bfill', inplace=True)
            result.append(df_daily)
            del shift_len, df_daily
        print('CHGRAT 재산출 완료!')
        result = reduce(lambda left, right: pd.merge(left, right, left_index=True, right_index=True, how='outer'), result).reset_index()
        result = pd.concat([result, col_update_date], axis=1)
        result.UPDATE_DATE = result.UPDATE_DATE.fillna(datetime.today().strftime('%Y-%m-%d %H:%M:%S'))
        return result
    else:
        del missing_dates
        return df
    
    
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

def outlier_six_sigma(df):
    
    col_basket = []
    lower_basket = []
    upper_basket = []
    
    for col in df.columns:
        basket = df[col]
        basket = [l for l in basket.to_list() if (math.isnan(l)==False) and (math.isinf(l)==False)]
        mean = pd.DataFrame(basket).mean()
        std = pd.DataFrame(basket).std()
        lower = mean - 6*std
        upper = mean + 6*std
        col_basket.append(col)
        lower_basket.append(lower)
        upper_basket.append(upper)
        
    return col_basket, lower_basket, upper_basket

def MA_for_six_sigma_outlier(df,col,low,up):
    six_sigma_EDA = pd.concat([pd.DataFrame(col),pd.DataFrame(low),pd.DataFrame(up)],axis=1)
    six_sigma_EDA.columns = ['VAR','lower_val','upper_val']


    sig_out_yn = []

    for col in df.columns:
        sig_out_yn.append(list(np.where((df[col] < six_sigma_EDA[six_sigma_EDA.VAR == col].lower_val.item())|(df[col] > six_sigma_EDA[six_sigma_EDA.VAR == col].upper_val.item()),1,0)))
    sig_out_yn = pd.DataFrame(sig_out_yn).T
    sig_out_yn.columns = df.columns
    sig_out_yn.index = df.index
    
    print('6-sigma-outlier_filtering..')
    for i in tqdm(df.columns):

        for k,j in enumerate(df[i].index):

            if (sig_out_yn[i].loc[j]==1).any():

                df[i].iloc[k] = df[i].iloc[k-5:k].mean()
    

    return df



export_df = True


test_end_date = '2022-09-30'

date = '2022-09-30'
date_pira = '2022-09-30'
date_ship = '2022-09-30'

META_SD_VER= 0.1

miss_min_date = (pd.to_datetime(test_end_date) - relativedelta(months=int(48))).strftime('%Y-%m-%d')

end_date = (pd.to_datetime(test_end_date) - relativedelta(months=int(3))).strftime('%Y-%m')
end_date = end_date+ '-' + str(monthrange(year=int(end_date.split('-')[0]), month=int(end_date.split('-')[1]))[1])

train_end_date = (pd.to_datetime(end_date) - relativedelta(months=int(3))).strftime('%Y-%m')
train_end_date = train_end_date+ '-' + str(monthrange(year=int(train_end_date.split('-')[0]), month=int(train_end_date.split('-')[1]))[1])

prev_yrs = (pd.to_datetime(test_end_date) - relativedelta(months=int(30))).strftime('%Y-%m-01')
prev_half_yr = (pd.to_datetime(test_end_date) - relativedelta(months=int(9))).strftime('%Y-%m-01')
prev_half_yr = (pd.to_datetime(prev_half_yr) - timedelta(days=1)).strftime('%Y-%m-%d')
""
path_AI_COMMON = dlp.dataset_paths['AICOMMON'] +'/data/'

if not os.path.exists(dlp.dataset_paths['CRACK_VAR'] + f'/data/TEST60000/'):
    os.makedirs(dlp.dataset_paths['CRACK_VAR'] + f'/data/TEST60000/', exist_ok = True)
    
path_crack_var_data = dlp.dataset_paths['CRACK_VAR'] + f'/data/TEST60000/'
path_crack_var_meta = dlp.dataset_paths['CRACK_VAR'] + f'/meta/'
path_crack_db_meta = dlp.dataset_paths['CRACK_DB'] + f'/meta/'

'''
3개월 주기로 갱신되는 메타성 정보들 저장하기 위한 경로 추가
'''
path_crack_set_data = dlp.dataset_paths['CRACK_SET'] + f'/data/'

lst_new_folder = [f'{path_crack_var_data}BATCH/v{test_end_date}/dataframe/',
                  f'{path_crack_var_data}BATCH/v{test_end_date}/summary_crack/',
                  f'{path_crack_var_data}BATCH/v{test_end_date}/selectkbest/',
                  f'{path_crack_var_data}BATCH/v{test_end_date}/derived_var/',
                  f'{path_crack_var_data}BATCH/v{test_end_date}/result/']

for l in lst_new_folder:
    if not os.path.exists(l):
        os.makedirs(l, exist_ok = True)

lst_new_folder = [f'{path_crack_set_data}v{test_end_date}/dataframe/',
                  f'{path_crack_set_data}v{test_end_date}/summary_crack/',
                  f'{path_crack_set_data}v{test_end_date}/selectkbest/',
                  f'{path_crack_set_data}v{test_end_date}/derived_var/',
                  f'{path_crack_set_data}v{test_end_date}/result/']

for l in lst_new_folder:
    if not os.path.exists(l):
        os.makedirs(l, exist_ok = True)

""
params = {
    # 시계열 시작일
    'obs_start_date' : '2015-01-01',
    # 시계열 종료일
    'obs_end_date' : test_end_date,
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

# BALANCE / DMPT / DAILY / PIRA / 한국해운협회 / GDELT_GKG / GDELT_TV - 보간, EDA 등 전처리 실행
params_BALANCE_D = params.copy()
params_BALANCE_D['raw_file_name'] = 'INT_BALANCE'
params_BALANCE_D['freq'] = 'D'

params_DMPT_D = params.copy()
params_DMPT_D['raw_file_name'] = 'INT_DMPT'
params_DMPT_D['freq'] = 'D'

params_DAILY_D = params.copy()
params_DAILY_D['raw_file_name'] = 'INT_DAILY'
params_DAILY_D['freq'] = 'D'

params_SHIP_D = params.copy()
params_SHIP_D['raw_file_name'] = 'SHIP_D'
params_SHIP_D['freq'] = 'D'

params_PIRA_ENERGY_M = params.copy()
params_PIRA_ENERGY_M['raw_file_name'] = 'PIRA_ENERGY'
params_PIRA_ENERGY_M['freq'] = 'M'

params_MV_D = params.copy()
params_MV_D['raw_file_name'] = 'MV_D'
params_MV_D['freq'] = 'D'

params_MV_M = params.copy()
params_MV_M['raw_file_name'] = 'MV_M'
params_MV_M['freq'] = 'M'

# > 공통 부분
params_GDELT_GKG_D = params.copy()
params_GDELT_GKG_D['raw_file_name'] = 'GDELT_GKG'
params_GDELT_GKG_D['freq'] = 'D'
# params_GDELT_GKG_D['obs_min_date'] = '2017-01-03'

# > 공통 부분
params_GDELT_TV_D = params.copy()
params_GDELT_TV_D['raw_file_name'] = 'GDELT_TV'
params_GDELT_TV_D['freq'] = 'D'
# params_GDELT_TV_D['obs_min_date'] = '2017-01-03'

fix_mainvar_path = dlp.dataset_paths['CRACK_VAR'] + '/data/TEST20000/BATCH/v2021-12-31/main_var/'
main_var_copy = pd.read_csv(f'{fix_mainvar_path}df_main_var_3.csv')


# fix_mainvar = pd.read_csv('/datasets/DTS2022000213/data/TEST34/BATCH/v2022-06-30/main_var/df_main_var_3.csv')
path_meta = path_crack_var_meta+f'META_SD_v{META_SD_VER}.csv'
df_meta = pd.read_csv(path_meta)

# path = path_crack_db_meta

# file_name_bal = f'{path}BULK/BULK_RAW_INT_BALANCE_v{date}.csv'
# file_name_dmpt = f'{path}BULK/BULK_RAW_INT_DMPT_v{date}.csv'
# file_name_daily = f'{path}BULK/BULK_RAW_INT_DAILY_v{date}.csv'

# # src
# src_bal = file_name_bal.split('BULK_RAW_')[-1].split('_v')[0]
# src_dmpt = file_name_dmpt.split('BULK_RAW_')[-1].split('_v')[0]
# src_daily = file_name_daily.split('BULK_RAW_')[-1].split('_v')[0]

# # Internal dataframe
# df_balance = pd.read_csv(file_name_bal).set_index('Date')
# df_dmpt = pd.read_csv(file_name_dmpt).set_index('Date')
# df_daily = pd.read_csv(file_name_daily).set_index('Date')

# df_balance = df_balance[df_balance.index.notnull()]
# df_dmpt = df_dmpt[df_dmpt.index.notnull()]
# df_daily = df_daily[df_daily.index.notnull()]

# df_balance.index = pd.to_datetime(df_balance.index)
# df_dmpt.index = pd.to_datetime(df_dmpt.index)
# df_daily.index = pd.to_datetime(df_daily.index)

# # select_feat
# df_select_feat_balance = pd.DataFrame({'VAR_NAME': df_balance.columns, 'DIR': file_name_bal, 'SRC': src_bal})
# df_select_feat_dmpt = pd.DataFrame({'VAR_NAME': df_dmpt.columns, 'DIR': file_name_dmpt, 'SRC': src_dmpt})
# df_select_feat_daily = pd.DataFrame({'VAR_NAME': df_daily.columns, 'DIR': file_name_daily, 'SRC': src_daily})

# df_select_feat_balance['SRC1'] = df_select_feat_balance.SRC.str.split('_').apply(lambda x: x[0])
# df_select_feat_balance['SRC2'] = df_select_feat_balance.SRC.str.split('_').apply(lambda x: x[1])
# df_select_feat_dmpt['SRC1'] = df_select_feat_dmpt.SRC.str.split('_').apply(lambda x: x[0])
# df_select_feat_dmpt['SRC2'] = df_select_feat_dmpt.SRC.str.split('_').apply(lambda x: x[1])
# df_select_feat_daily['SRC1'] = df_select_feat_daily.SRC.str.split('_').apply(lambda x: x[0])
# df_select_feat_daily['SRC2'] = df_select_feat_daily.SRC.str.split('_').apply(lambda x: x[1])


# # PIRA, 한국해운협회 데이터

# # file_name
# file_name_ship = f'{path}BULK/BULK_RAW_SHIP_D_v{date}.csv'
# file_name_pira = f'{path}BULK/BULK_RAW_PIRA_ENERGY_v{date}.csv'

# # src
# src_ship = file_name_ship.split('BULK_RAW_')[-1].split('_v')[0]
# src_pira = file_name_pira.split('BULK_RAW_')[-1].split('_v')[0]

# # Internal dataframe
# print(f'Reading {file_name_ship}')
# df_ship = pd.read_csv(file_name_ship).set_index('Date')
# print(f'Reading {file_name_pira}')
# df_pira = pd.read_csv(file_name_pira).set_index('Date')

# df_ship = df_ship[df_ship.index.notnull()]
# df_pira = df_pira[df_pira.index.notnull()]

# df_ship.index.name == 'Date'
# df_ship.index = pd.to_datetime(df_ship.index)
# df_pira.index.name == 'Date'
# df_pira.index = pd.to_datetime(df_pira.index)

# # select_feat
# df_select_feat_ship = pd.DataFrame({'VAR_NAME': df_ship.columns, 'DIR': file_name_ship, 'SRC': src_ship})
# df_select_feat_pira = pd.DataFrame({'VAR_NAME': df_pira.columns, 'DIR': file_name_pira, 'SRC': src_pira})

# df_select_feat_ship['SRC1'] = df_select_feat_ship.SRC.str.split('_').apply(lambda x: x[0])
# df_select_feat_ship['SRC2'] = df_select_feat_ship.SRC.str.split('_').apply(lambda x: x[1])
# df_select_feat_pira['SRC1'] = df_select_feat_pira.SRC.str.split('_').apply(lambda x: x[0])
# df_select_feat_pira['SRC2'] = df_select_feat_pira.SRC.str.split('_').apply(lambda x: x[1])
# df_select_feat_pira['SRC2'] = 'M'


# file_name_mv_d = f'{path}BULK/BULK_RAW_MV_D_v{date}.csv'
# file_name_mv_m = f'{path}BULK/BULK_RAW_MV_M_v{date}.csv'

# # src
# src_mv_d = file_name_mv_d.split('BULK_RAW_')[-1].split('_v')[0]
# src_mv_m = file_name_mv_m.split('BULK_RAW_')[-1].split('_v')[0]

# # Internal dataframe
# print(f'Reading {file_name_mv_d}')
# df_mv_d = pd.read_csv(file_name_mv_d).set_index('Date').drop(['Unnamed: 0'], axis=1, errors='ignore')
# print(f'Reading {file_name_mv_m}')
# df_mv_m = pd.read_csv(file_name_mv_m).set_index('Date').drop(['Unnamed: 0'], axis=1, errors='ignore')

# df_mv_d = df_mv_d[df_mv_d.index.notnull()]
# df_mv_m = df_mv_m[df_mv_m.index.notnull()]

# df_mv_d.index = pd.to_datetime(df_mv_d.index)
# df_mv_m.index = pd.to_datetime(df_mv_m.index)

# # select_feat
# df_select_feat_mv_d = pd.DataFrame({'VAR_NAME': df_mv_d.columns, 'DIR': file_name_mv_d, 'SRC': src_mv_d})
# df_select_feat_mv_m = pd.DataFrame({'VAR_NAME': df_mv_m.columns, 'DIR': file_name_mv_m, 'SRC': src_mv_m})

# df_select_feat_mv_d['SRC1'] = df_select_feat_mv_d.SRC.str.split('_').apply(lambda x: x[0])
# df_select_feat_mv_d['SRC2'] = df_select_feat_mv_d.SRC.str.split('_').apply(lambda x: x[1])
# df_select_feat_mv_m['SRC1'] = df_select_feat_mv_m.SRC.str.split('_').apply(lambda x: x[0])
# df_select_feat_mv_m['SRC2'] = df_select_feat_mv_m.SRC.str.split('_').apply(lambda x: x[1])


# file_name_gkg = f'{path_AI_COMMON}BULK_INIT/BULK_RAW_GDELT_GKG.csv'
# file_name_tv = f'{path_AI_COMMON}BULK_INIT/BULK_RAW_GDELT_TV.csv'

# # src
# src_gkg = file_name_gkg.split('BULK_RAW_')[-1].split('.')[0]
# src_tv = file_name_tv.split('BULK_RAW_')[-1].split('.')[0]

# # dataframe
# print(f'Reading {file_name_gkg}')
# df_gdelt_gkg = pd.read_csv(file_name_gkg)
# print(f'Reading {file_name_tv}')
# df_gdelt_tv = pd.read_csv(file_name_tv)

# df_gdelt_gkg = gdelt_set_index_date(df_gdelt_gkg)
# df_gdelt_tv = gdelt_set_index_date(df_gdelt_tv)

# # select_feat
# sf_gkg = pd.DataFrame({'VAR_NAME': df_gdelt_gkg.columns, 'DIR': file_name_gkg, 'SRC': src_gkg})
# sf_tv = pd.DataFrame({'VAR_NAME': df_gdelt_tv.columns, 'DIR': file_name_tv, 'SRC': src_tv})

# df_select_feat_gdelt = pd.concat([sf_gkg, sf_tv], axis=0, ignore_index=True)
# df_select_feat_gdelt['SRC1'] = df_select_feat_gdelt.SRC.str.split('_').apply(lambda x: x[0])
# df_select_feat_gdelt['SRC2'] = df_select_feat_gdelt.SRC.str.split('_').apply(lambda x: x[1])



# df_balance = df_balance[df_balance.columns[df_balance.columns.isin(main_var_copy.VAR_NAME_ticker)]]
# df_dmpt = df_dmpt[df_dmpt.columns[df_dmpt.columns.isin(main_var_copy.VAR_NAME_ticker)]]
# df_daily = df_daily[df_daily.columns[df_daily.columns.isin(main_var_copy.VAR_NAME_ticker)]]
# df_ship = df_ship[df_ship.columns[df_ship.columns.isin(main_var_copy.VAR_NAME_ticker)]]
# df_pira = df_pira[df_pira.columns[df_pira.columns.isin(main_var_copy.VAR_NAME_ticker)]]
# df_mv_d = df_mv_d[df_mv_d.columns[df_mv_d.columns.isin(main_var_copy.VAR_NAME_ticker)]]
# df_mv_m = df_mv_m[df_mv_m.columns[df_mv_m.columns.isin(main_var_copy.VAR_NAME_ticker)]]
# df_gdelt_gkg = df_gdelt_gkg[df_gdelt_gkg.columns[df_gdelt_gkg.columns.isin(main_var_copy.VAR_NAME_ticker)]]
# df_gdelt_tv = df_gdelt_tv[df_gdelt_tv.columns[df_gdelt_tv.columns.isin(main_var_copy.VAR_NAME_ticker)]]

# if len(df_balance.columns) != 0:
#     df_balance, df_eda_balance = data_preprocessing(df_balance, params_BALANCE_D)
# if len(df_dmpt.columns) != 0:
#     df_dmpt, df_eda_dmpt = data_preprocessing(df_dmpt, params_DMPT_D)
# if len(df_daily.columns) != 0:
#     df_daily, df_eda_daily = data_preprocessing(df_daily, params_DAILY_D)
# if len(df_ship.columns) != 0:
#     df_ship, df_eda_ship = data_preprocessing(df_ship, params_SHIP_D)
# if len(df_pira.columns) != 0:
#     df_pira, df_eda_pira = data_preprocessing(df_pira, params_PIRA_ENERGY_M)
# if len(df_mv_d.columns) != 0:
#     df_mv_d, df_eda_mv_d = data_preprocessing(df_mv_d, params_MV_D)
# if len(df_mv_m.columns) != 0:
#     df_mv_m, df_eda_mv_m = data_preprocessing(df_mv_m, params_MV_M)
# if len(df_gdelt_gkg.columns) != 0:
#     df_gdelt_gkg, df_eda_gdelt_gkg = data_preprocessing(df_gdelt_gkg, params_GDELT_GKG_D)
# if len(df_gdelt_tv.columns) != 0:
#     df_gdelt_tv, df_eda_gdelt_tv = data_preprocessing(df_gdelt_tv, params_GDELT_TV_D)

# lst_internal = []
# lst_eda_internal = []
# df_select_feat_internal = pd.DataFrame()

# if type(df_balance) != type(None):
# #     df_balance = cols_to_numeric(df_balance)
#     df_eda_balance = df_eda_balance.drop(['IQR', 'lower', 'upper'], axis=1, errors='ignore')#.rename(columns={'Index': 'FEATURE'}).set_index('FEATURE')
    
#     lst_internal.append(df_balance)
#     lst_eda_internal.append(df_eda_balance)
#     df_select_feat_internal = pd.concat([df_select_feat_internal, df_select_feat_balance], axis=0)

# if type(df_dmpt) != type(None):
# #     df_dmpt = cols_to_numeric(df_dmpt)
#     df_eda_dmpt = df_eda_dmpt.drop(['IQR', 'lower', 'upper'], axis=1, errors='ignore')#.rename(columns={'Index': 'FEATURE'}).set_index('FEATURE')
    
#     lst_internal.append(df_dmpt)
#     lst_eda_internal.append(df_eda_dmpt)
#     df_select_feat_internal = pd.concat([df_select_feat_internal, df_select_feat_dmpt], axis=0)

# if type(df_daily) != type(None):
# #     df_daily = cols_to_numeric(df_daily)
#     df_eda_daily = df_eda_daily.drop(['IQR', 'lower', 'upper'], axis=1, errors='ignore')#.rename(columns={'Index': 'FEATURE'}).set_index('FEATURE')
    
#     lst_internal.append(df_daily)
#     lst_eda_internal.append(df_eda_daily)
#     df_select_feat_internal = pd.concat([df_select_feat_internal, df_select_feat_daily], axis=0)

# if type(df_ship) != type(None):
# #     df_ship = cols_to_numeric(df_ship)
#     df_eda_ship = df_eda_ship.drop(['IQR', 'lower', 'upper'], axis=1, errors='ignore')#.rename(columns={'Index': 'FEATURE'}).set_index('FEATURE')

#     lst_internal.append(df_ship)
#     lst_eda_internal.append(df_eda_ship)
#     df_select_feat_internal = pd.concat([df_select_feat_internal, df_select_feat_ship], axis=0)

# if type(df_pira) != type(None):
# #     df_pira = cols_to_numeric(df_pira)
#     df_eda_pira = df_eda_pira.drop(['IQR', 'lower', 'upper'], axis=1, errors='ignore')#.rename(columns={'Index': 'FEATURE'}).set_index('FEATURE')
    
#     lst_internal.append(df_pira)
#     lst_eda_internal.append(df_eda_pira)
#     df_select_feat_internal = pd.concat([df_select_feat_internal, df_select_feat_pira], axis=0)

# if type(df_mv_d) != type(None):
# #     df_mv_d = cols_to_numeric(df_mv_d)
#     df_eda_mv_d = df_eda_mv_d.drop(['IQR', 'lower', 'upper'], axis=1, errors='ignore')#.rename(columns={'Index': 'FEATURE'}).set_index('FEATURE')
    
#     lst_internal.append(df_mv_d)
#     lst_eda_internal.append(df_eda_mv_d)
#     df_select_feat_internal = pd.concat([df_select_feat_internal, df_select_feat_mv_d], axis=0)

# if type(df_mv_m) != type(None):
# #     df_mv_m = cols_to_numeric(df_mv_m)
#     df_eda_mv_m = df_eda_mv_m.drop(['IQR', 'lower', 'upper'], axis=1, errors='ignore')#.rename(columns={'Index': 'FEATURE'}).set_index('FEATURE')
    
#     lst_internal.append(df_mv_m)
#     lst_eda_internal.append(df_eda_mv_m)
#     df_select_feat_internal = pd.concat([df_select_feat_internal, df_select_feat_mv_m], axis=0)

# if type(df_gdelt_gkg) != type(None):
# #     df_gdelt_gkg = cols_to_numeric(df_gdelt_gkg)
#     df_eda_gdelt_gkg = df_eda_gdelt_gkg.drop(['IQR', 'lower', 'upper'], axis=1, errors='ignore')#.rename(columns={'Index': 'FEATURE'}).set_index('FEATURE')
    
#     lst_internal.append(df_gdelt_gkg)
#     lst_eda_internal.append(df_eda_gdelt_gkg)

# if type(df_gdelt_tv) != type(None):
# #     df_gdelt_tv = cols_to_numeric(df_gdelt_tv)
#     df_eda_gdelt_tv = df_eda_gdelt_tv.drop(['IQR', 'lower', 'upper'], axis=1, errors='ignore')#.rename(columns={'Index': 'FEATURE'}).set_index('FEATURE')
    
#     lst_internal.append(df_gdelt_tv)
#     lst_eda_internal.append(df_eda_gdelt_tv)

# if type(df_gdelt_gkg) != type(None) or type(df_gdelt_tv) != type(None):
#     df_select_feat_internal = pd.concat([df_select_feat_internal, df_select_feat_gdelt], axis=0)

    
# # 외부데이터 전처리 - 1차 전처리 전 dataframe 처리 (ONLY numbers and blanks)
# lst_file = ['BULK_RAW_EIA_D.csv', 'BULK_RAW_EIA_M.csv', 'BULK_RAW_EIA_Q.csv', 'BULK_RAW_EIA_W.csv',
#             'BULK_RAW_FRED_D.csv', 'BULK_RAW_FRED_M.csv', 'BULK_RAW_FRED_W.csv', 'BULK_RAW_FRED_Q.csv',
#             'BULK_RAW_INV_BONDS.csv', 'BULK_RAW_INV_CERTIFICATES.csv', 'BULK_RAW_INV_COMMODITIES.csv', 'BULK_RAW_INV_CURRENCIES.csv',
#             'BULK_RAW_INV_ETFS.csv', 'BULK_RAW_INV_FUNDS.csv', 'BULK_RAW_INV_FXFUTURES.csv', 'BULK_RAW_INV_INDICES.csv',
#             'BULK_RAW_INV_STOCKS.csv']

""
# lst_external = []
# lst_eda_external = []
# lst_shape_external = []
# df_select_feat_external = pd.DataFrame()

# no = 1
# for f in lst_file:
#     file = f'{path_AI_COMMON}BULK_SD/{f}'
#     dir_ = file
#     src = file.split('/BULK_RAW_')[-1].split('.')[0]
#     src1 = src.split('_')[0]
#     src2 = src.split('_')[-1]
    
#     print(f'{no}. Reading {file}')
#     no += 1
#     aa = pd.read_csv(file)
# #     aa = aa[aa.Date.between(params['obs_start_date'], end_date)].set_index('Date')
#     aa = aa[aa.Date.between(params['obs_start_date'], test_end_date)].set_index('Date')

#     temp = pd.DataFrame({'VAR_NAME': aa.columns.tolist()})
#     temp['DIR'] = dir_
#     temp['SRC'] = src
#     temp['SRC1'] = src1
#     temp['SRC2'] = src2
#     df_select_feat_external = pd.concat([df_select_feat_external, temp], axis=0)
    
#     params_df = params.copy()
#     params_df['raw_file_name'] = src
#     params_df['freq'] = src2
#     # params_df['obs_min_date'] = '2017-01-03'
#     if src1 == 'INV':
#         params_df['freq'] = 'D'
#     del temp

# #     for ind in tqdm(range(len(aa.columns))):
# #         col = aa.columns[ind]
# #         aa[col] = aa[col].apply(value_to_float_adj)
# #         del ind, col

###############################################################################
#     aa = aa[aa.columns[aa.columns.isin(main_var_copy.VAR_NAME_ticker)]]
#     if len(aa.columns) == 0:
#         continue

#     aa_df, aa_eda = data_preprocessing(aa, params_df)
#     if type(aa_df) == type(None):
#         continue
# #     aa_df = cols_to_numeric(aa_df)
#     aa_eda = aa_eda.drop(['IQR', 'lower', 'upper'], axis=1, errors='ignore')
    
#     lst_external.append(aa_df)
#     lst_eda_external.append(aa_eda)


# df_internal = merge_dfs(lst_internal, 'outer')
# df_external = merge_dfs(lst_external, 'outer')
# df_eda_internal = pd.concat(lst_eda_internal, axis=0)
# df_eda_external = pd.concat(lst_eda_external, axis=0)

# df_eda_total = pd.concat([df_eda_internal, df_eda_external], axis=0)
# df_eda_total['SRC1'] = df_eda_total.EDA_FILE_SRC.str.split('_').apply(lambda x: x[0])
# df_eda_total['SRC2'] = df_eda_total.EDA_FILE_SRC.str.split('_').apply(lambda x: x[1])

# df_select_feat_total = pd.concat([df_select_feat_internal, df_select_feat_external], axis=0)

# df_bizday = pd.DataFrame(index=pd.date_range(start='2015-01-01', end=test_end_date, freq='b'))
# df_bizday.index.name = 'Date'
# df_bizday['YYMQ'] = df_bizday.index
# df_bizday.YYMQ = df_bizday.YYMQ.dt.year.apply(lambda x: str(x)[2:]) + df_bizday.YYMQ.dt.quarter.apply(lambda x: str(x)) + 'Q'


# '''#######################테스트구간 데이터 살려둔 데이터 프레임 생성#########################################'''

# max_date2 = df_bizday[df_bizday.YYMQ == df_bizday.YYMQ.unique()[-1]].index.max()
# df_bizday2 = df_bizday[df_bizday.index <= max_date2].drop(['YYMQ'], axis=1)

# df_total_test = merge_dfs([df_bizday2, df_internal, df_external], 'left')
# df_total_test = remove_missing(df_total_test)
# df_total_test.dropna(how='all', axis=1, inplace=True)
 
# '''############################################################################################################'''

# max_date = df_bizday[df_bizday.YYMQ == df_bizday.YYMQ.unique()[-2]].index.max()
# df_bizday = df_bizday[df_bizday.index <= max_date].drop(['YYMQ'], axis=1)

# df_total = merge_dfs([df_bizday, df_internal, df_external], 'left')
# df_total = remove_missing(df_total)
# df_total.dropna(how='all', axis=1, inplace=True) # 변수가 모두 null 값인 경우, dropna

# '''D 원장 데이터 중 최근 biz day 40일동안 수집되지 않은 컬럼은 분석대상에서 제외'''
# dbh = DBHelper.DBHelper()
# obs_date_before_20 = pd.date_range(end = test_end_date, periods=40, freq='B').strftime("%Y-%m-%d")[0]
# meta_org = dbh.select_from_var()
# meta_remove_col = meta_org[(meta_org['END_DATE'] <= obs_date_before_20)&(meta_org['FREQ'] == 'D')]
# full_meta = df_meta
# drop_col = pd.merge(meta_remove_col,full_meta,left_on=['VAR_NAME_SEARCH','SRC1','SRC2'],right_on=['VAR_NAME_SEARCH','SRC1','SRC2'],how='inner').VAR_NAME_y.to_list()
# df_total = df_total[df_total.columns[~df_total.columns.isin(drop_col)]]
# df_total_test = df_total_test[df_total_test.columns[~df_total_test.columns.isin(drop_col)]]
# if df_total[df_total.index.duplicated(keep=False)].shape[0] != 0:
#     raise ValueError('There are duplicates in index (Date)..')

# export_pickle(df_total, f'{path_crack_var_data}BATCH/v{test_end_date}/dataframe/df_total.pickle')
# export_pickle(df_total_test, f'{path_crack_var_data}BATCH/v{test_end_date}/dataframe/df_total_test.pickle')
# df_meta.to_csv(f'{path_crack_var_data}BATCH/v{test_end_date}/dataframe/meta_concat.csv', encoding='utf-8-sig')
# df_eda_total.to_csv(f'{path_crack_var_data}BATCH/v{test_end_date}/dataframe/df_bulk_eda.csv', encoding='utf-8-sig')
# df_select_feat_total.to_csv(f'{path_crack_var_data}BATCH/v{test_end_date}/dataframe/df_select_feat_total.csv', encoding='utf-8-sig')

# del df_internal, df_external, lst_internal, lst_external, df_total_test, df_gdelt_gkg, df_gdelt_tv



df_meta = pd.read_csv(f'{path_crack_var_data}BATCH/v{test_end_date}/dataframe/meta_concat.csv')
df_eda_total = pd.read_csv(f'{path_crack_var_data}BATCH/v{test_end_date}/dataframe/df_bulk_eda.csv')
df_select_feat_total = pd.read_csv(f'{path_crack_var_data}BATCH/v{test_end_date}/dataframe/df_select_feat_total.csv')



meta_concat = df_meta.copy()
select_feat = df_select_feat_total.copy()
df_main_var = main_var_copy.copy()
# df_input = df_total[df_total.columns.intersection(df_main_var.VAR_NAME_ticker)].copy().sort_index()

obs_max_date_var0 = params['obs_max_date_var0']
obs_str_date = params['obs_start_date']
col_target = 'DAILY$NAPH$ASIA$NAPH$CRACK$DOLLARPERMT'


pred_size = 1

# df_X_scaled_org = df_input.copy()
# shift_lens = [x for x in range(10, 80, 10)]
# for shift_len in shift_lens:
#     target = df_target(target='CRACK',target_end_date = end_date).set_index('DATE')[f'CRACK_CHGRAT{shift_len}']

#     raw_meta = meta_concat.copy()

#     df_date = pd.DataFrame(index = pd.date_range(start = obs_str_date, end = end_date, freq = 'b'))
#     df_date.index.name = 'Date'

#     result_skb = selectKBest_without_shuffle_predfix(df_date, df_X_scaled_org, target, pred_size+shift_len)
# #     file_name = f'{path_crack_var_data}BATCH/v{test_end_date}/selectkbest/1_result_skb_FSCORES_FNAMES_CRACK_DAILY_ratio_{shift_len}_3.csv'
#     file_name = f'{path_crack_var_data}BATCH/v{test_end_date}/selectkbest/1_result_skb_FSCORES_FNAMES_CRACK_DAILY_ratio_{shift_len}_3.csv'
#     result_skb.to_csv(file_name, index=False)
    
#     # Ranksum
#     threshold = 80
#     result_skb_cutoff, removed_feat_lst = selectKBest_threshold_cus(result_skb, threshold)
#     skb_var_list = list(result_skb_cutoff['Feat_names'])
# #     skb_var_list += removed_feat_lst # 변수중 F_score 가 너무 클 경우, SelectKBest 적용안되므로, 해당 변수는 SelectKBest 에서 제외되며 feature selection 실행시 강제로 삽입

#     '''메타성 정보들 set 경로에 저장'''
# #     file_name = f'{path_crack_var_data}BATCH/v{test_end_date}/selectkbest/2_result_skb_cutoff_THRESHOLD_CRACK_DAILY_ratio_{shift_len}_3.csv'
#     file_name = f'{path_crack_var_data}BATCH/v{test_end_date}/selectkbest/2_result_skb_cutoff_THRESHOLD_CRACK_DAILY_ratio_{shift_len}_3.csv'
#     result_skb_cutoff.to_csv(file_name, index=False)
    
    
# skb_total = []

# for shift_len in range(10,80,10):
#     temp = pd.read_csv(f'{path_crack_var_data}BATCH/v{test_end_date}/selectkbest/2_result_skb_cutoff_THRESHOLD_CRACK_DAILY_ratio_{shift_len}_3.csv')
#     skb_total.extend(temp.Feat_names)
# skb_total = list(set(skb_total))

# df_src = pd.DataFrame({'COL': df_input.columns})
# df_src['SRC'] = df_src.COL.str.split('$', n=1).apply(lambda x: x[0])

# # SelectKBest 기준 파생변수 생성
# ti_input = df_input[skb_total].copy()
# ti_input = ti_input[ti_input.columns.intersection(df_src[df_src.SRC!='GDELT'].COL.tolist())].copy()
# data_ti, df_add7, ti_only = derived_var2(ti_input, ti_input, select_feat)

# gdelt_input = df_input[skb_total].copy()
# gdelt_input = gdelt_input[gdelt_input.columns.intersection(df_src[df_src.SRC=='GDELT'].COL.tolist())].copy()
# gdelt_input.index.name = 'DATE'
# gkg_ti, df_gkg = generate_gdelt_var(gdelt_input, select_feat)

# dropped_col = list(set(skb_total) - set(data_ti.columns))
# df_comb_org = reduce(lambda left, right: pd.merge(left, right, left_index=True, right_index=True, how='outer'),
#               [data_ti, ti_only, df_gkg, df_total[dropped_col]])

# export_pickle(df_comb_org, f'{path_crack_var_data}BATCH/v{test_end_date}/selectkbest/df_derived_total_{end_date}.pickle')

# del df_input, df_total

df_comb_org = import_pickle(f'{path_crack_var_data}BATCH/v{test_end_date}/selectkbest/df_derived_total_{end_date}.pickle')

shift_lens = [x for x in range(10, 80, 10)]

for shift_len in shift_lens:

#     skb_cutoff = pd.read_csv(f'{path_crack_var_data}BATCH/v{test_end_date}/selectkbest/2_result_skb_cutoff_THRESHOLD_CRACK_DAILY_ratio_{shift_len}_3.csv')
    skb_cutoff = pd.read_csv(f'{path_crack_var_data}BATCH/v{test_end_date}/selectkbest/2_result_skb_cutoff_THRESHOLD_CRACK_DAILY_ratio_{shift_len}_3.csv')
    '''top 1000개 자르기'''
#     skb_cutoff = skb_cutoff.iloc[:1000]
    final = pd.DataFrame(df_comb_org.columns.str.split('^')).rename(columns={0:'VAR'})
    final2 = pd.DataFrame(final['VAR'].to_list(), columns =['c1', 'c2'])
    final2.c2[final2.c2.isnull()] = 'origin'
    final2['ti_name'] = df_comb_org.columns
    skb_sl_list = final2[final2.c1.isin(skb_cutoff.Feat_names)].ti_name

    # shift_len 별 skb 결과에 맞춘 df_comb 생성
    df_comb = df_comb_org[skb_sl_list]
    df_comb.index = pd.to_datetime(df_comb.index)

        ############################################################################################################

    print('log_trans_and_scale processing')
    df_comb = log_trans_and_scale(params, df_comb, shift_len)
    #     print(f'df_comb.shape (log and scale): {df_comb.shape}')
    df_comb.sort_index(inplace=True)
    
#     col_basket, lower_basket, upper_basket = outlier_six_sigma(df_comb)
#     df_comb = MA_for_six_sigma_outlier(df_comb, col_basket, lower_basket, upper_basket)
    
    print(f'df_comb.shape: {df_comb.shape}')
    target = df_target(target='CRACK',target_end_date = end_date).set_index('DATE')[f'CRACK_CHGRAT{shift_len}']
    target = target.to_frame(col_target)

    df_comb.drop(col_target, axis=1, inplace=True, errors='ignore')
    df_comb = pd.merge(df_comb, target, left_index=True, right_index=True, how='left')
    df_comb.fillna(axis=1, method='ffill', inplace=True)
    df_comb.fillna(axis=1, method='bfill', inplace=True)

#     df_var0_len = len(df_comb[df_comb.index>=obs_max_date_var0])
#     org_std_result = list(map(lambda i : (df_comb[df_comb.index>=obs_max_date_var0].iloc[-i:-i+120,:].var()), range(121,df_var0_len,1)))
#     org_std_result = pd.concat(org_std_result, axis=1)
#     org_std_result_min_max = pd.concat([org_std_result.min(axis=1),org_std_result.max(axis=1)], axis=1)
#     org_std_result_min_max = org_std_result_min_max.reset_index().rename(columns={'index':'Field',0:'min',1:'max'})
#     org_std_result_min_max = org_std_result_min_max.rename(columns={0:'min',1:'max'})

#     drop_col = list(org_std_result_min_max['Field'][org_std_result_min_max['min'] == 0])
#     df_comb = df_comb.drop(drop_col, axis=1)


    print('train_test_split')

    X_train, X_test, y_train, y_test = feature_selection_train_test_split_predfix(df_comb, pred_size+shift_len, col_target)

    # XGBoost / Lasso / Corr

    max_depth = 20
    eta = 0.2
    num_rounds = 100
    alpha = 0


    corr_result = corr_f(df_comb, col_target)
    lasso_result = lasso(X_train, y_train, alpha)
    xgb_result = xgboost(df_comb, max_depth, eta, num_rounds, X_train, y_train, X_test, y_test)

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

    # sf_meta, sf_meta_uniq
    remove_ohlcv = scores_filtered.copy()
    remove_ohlcv.insert(0, 'Field_ORG', remove_ohlcv.Field.copy())
    for i in ['_', '$']:
        for s in ['OPEN', 'HIGH', 'LOW', 'CLOSE', 'VOLUME', 'VALUE']:
            remove_ohlcv.Field = remove_ohlcv.Field.str.replace(i+s, '', regex=False)
            del s

    sf_meta , sf_meta_uniq = ranksum_unique_var2(remove_ohlcv, meta_concat)

    sf_meta = sf_meta.drop(['Field'], axis=1).rename(columns={'Field_ORG': 'Field'})
    sf_meta_uniq = sf_meta_uniq.drop(['Field'], axis=1).rename(columns={'Field_ORG': 'Field'})

    
    
    file_export = f'{path_crack_var_data}BATCH/v{test_end_date}/result/sf_meta_CRACK_{end_date}_DAILY_ratio_{shift_len}_3.csv'
    sf_meta.to_csv(file_export, encoding='utf-8-sig')

    file_export = f'{path_crack_var_data}BATCH/v{test_end_date}/result/sf_meta_uniq_CRACK_{end_date}_DAILY_ratio_{shift_len}_3.csv'
    sf_meta_uniq.to_csv(file_export, encoding='utf-8-sig')
    
    file_export = f'{path_crack_var_data}BATCH/v{test_end_date}/result/scores_filtered_CRACK_{end_date}_DAILY_ratio_{shift_len}_3.csv'
    scores_filtered.to_csv(file_export, encoding='utf-8-sig')
    
# new_rank --> ranksum1 변경

path = f'{path_crack_var_data}BATCH/v{test_end_date}/result/'
if not os.path.exists(path):
    os.makedirs(path, exist_ok = True)


path = f'{path_crack_var_data}BATCH/v{test_end_date}/summary/'
if not os.path.exists(path):
    os.makedirs(path, exist_ok = True)


### 데이터 COUNT
for shift_len in range(10,80,10):
    # top 300
    sf_meta = pd.read_csv( f'{path_crack_var_data}BATCH/v{test_end_date}/result/sf_meta_CRACK_{end_date}_DAILY_ratio_{shift_len}_3.csv')
    sf_meta = sf_meta.sort_values(by=['new_rank'], ignore_index=True).drop_duplicates(keep='first')
#     sf_meta = sf_meta.sort_values(by=['new_rank'], ignore_index=True).drop_duplicates(keep='first')
    df_top300 = sf_meta[:300]
    df_top300.to_csv( f'{path_crack_var_data}BATCH/v{test_end_date}/summary/top_300_CRACK_{end_date}_DAILY_ratio_{shift_len}_3.csv')
        
    temp = df_top300.copy()
    df_top30 = pd.DataFrame()

    df_top300 = df_top300.groupby(['SRC1', 'SRC2'], as_index=False)['Field'].count().rename(columns={'Field': 'TOP300'})
    df_top300['TOP300_RATIO'] = df_top300['TOP300'] / df_top300['TOP300'].sum()
    df_top300['TOP30_RATIO'] = df_top300['TOP300_RATIO'] * 30
    df_top300['TOP30_RATIO_INT'] = np.ceil(df_top300['TOP30_RATIO'])
    df_top300['TOP30_RATIO_INT'] = df_top300['TOP30_RATIO_INT'].astype(int)

    for ind in df_top300.index:
        src1 = df_top300.loc[ind, 'SRC1']
        src2 = df_top300.loc[ind, 'SRC2']
        count = df_top300.loc[ind, 'TOP30_RATIO_INT']
        tt = temp[(temp.SRC1 == src1) & (temp.SRC2 == src2)][:(count)]
        df_top30 = pd.concat([df_top30, tt], axis=0, ignore_index=True)
        del ind, src1, src2, count, tt
    del temp
    
    df_top30 = df_top30.sort_values(by=['new_rank']).iloc[:30,:]
#     df_top30 = df_top30.sort_values(by=['new_rank']).iloc[:30,:]
    df_top30_g = df_top30.groupby(['SRC1', 'SRC2'], as_index=False)['Field'].count().rename(columns={'Field': 'TOP30'})

    file_name =  f'{path_crack_var_data}BATCH/v{test_end_date}/summary/top_30_CRACK_{end_date}_DAILY_ratio_{shift_len}_3.csv'
    df_top30.to_csv(file_name)
    
df_total = import_pickle(f'{path_crack_var_data}BATCH/v{test_end_date}/dataframe/df_total_test.pickle')

lst_shift_len = range(10, 80, 10)

select_feat_filter = select_feat.copy()
start_date = params['obs_start_date']
test_end_date_check = test_end_date

# # sl = 10
    # 기존 방식 TOP30
'''
3개월 고정
'''
'''
end_date, SET_VER 3개월동안 고정되게 하거나, 5번에서 결과물 drop할 때 특정폴더에 박아놓거나 
'''
for sl in lst_shift_len:
    top300 = pd.read_csv( f'{path_crack_var_data}BATCH/v{test_end_date}/result/sf_meta_CRACK_{end_date}_DAILY_ratio_{sl}_3.csv')
    top300 = top300[['Field', 'new_rank']].sort_values(by=['new_rank'], ignore_index=True)
    top300 = top300.iloc[:30, :]
    top300['VAR_NAME_ORG'] = top300.Field.str.split('^', n=1).apply(lambda x: x[0])

    # TOP300 비중 TOP30
    '''3개월 고정'''
    '''end_date, SET_VER 3개월동안 고정되게 하거나, 5번에서 결과물 drop할 때 특정폴더에 박아놓거나 '''
    top300_ratio = pd.read_csv( f'{path_crack_var_data}BATCH/v{test_end_date}/summary/top_30_CRACK_{end_date}_DAILY_ratio_{sl}_3.csv').drop(['Unnamed: 0', 'Unnamed: 0.1', 'Unnamed: 0.1.1'], axis=1, errors='ignore')
    top300_ratio = top300_ratio[['Field', 'new_rank']]
    top300_ratio['VAR_NAME_ORG'] = top300_ratio.Field.str.split('^', n=1).apply(lambda x: x[0])


    ######## 원변수 시계열 데이터 가져오기
    df_total_top300 = df_total[df_total.columns.intersection(top300.VAR_NAME_ORG.unique())]
    df_total_top300_ratio = df_total[df_total.columns.intersection(top300_ratio.VAR_NAME_ORG.unique())]

    # Interpolation
    df_total_top300 = remove_missing(df_total_top300)
    df_total_top300_ratio = remove_missing(df_total_top300_ratio)


    ######## 파생변수 생성하기
    df_ti_top300 = get_ti_var(df_total_top300, select_feat_filter)
    df_ti_top300_ratio = get_ti_var(df_total_top300_ratio, select_feat_filter)

    ######## TOP30 원변수/파생변수 시계열 데이터 가져오기
    df_ti_top300 = df_ti_top300[df_ti_top300.columns.intersection(top300.Field.tolist())].loc[start_date:test_end_date_check]
    df_ti_top300_ratio = df_ti_top300_ratio[df_ti_top300_ratio.columns.intersection(top300_ratio.Field.tolist())].loc[start_date:test_end_date_check]

    # 원변수에서 못가져온 변수들 가져오기
    df_ti_top300_ = get_data(df_total.copy(), df_total_top300, top300, df_ti_top300, select_feat_filter)
    df_ti_top300_ratio_ = get_data(df_total.copy(), df_total_top300_ratio, top300_ratio, df_ti_top300_ratio, select_feat_filter)

    ######## LOG & SCALE 실행

    df_ti_top300_ = log_trans_and_scale(params,df_ti_top300_, sl)
    df_ti_top300_ratio_ = log_trans_and_scale(params,df_ti_top300_ratio_, sl)

#     col_basket, lower_basket, upper_basket = outlier_six_sigma(df_ti_top300_)
#     df_ti_top300_ = MA_for_six_sigma_outlier(df_ti_top300_, col_basket, lower_basket, upper_basket)
    
#     col_basket, lower_basket, upper_basket = outlier_six_sigma(df_ti_top300_ratio_)
#     df_ti_top300_ratio_ = MA_for_six_sigma_outlier(df_ti_top300_ratio_, col_basket, lower_basket, upper_basket)

    target = df_target(target='CRACK',target_end_date = '2021-12-31').set_index('DATE')[f'CRACK_CHGRAT{sl}']
    target = target.to_frame(col_target)
    target = target[:test_end_date_check]

    X_train0, X_test0, y_train0, y_test0 = pred_split_train_test_data(target, df_ti_top300_, 'ratio', sl, start_date, end_date, test_end_date_check)
    X_train1, X_test1, y_train1, y_test1 = pred_split_train_test_data(target, df_ti_top300_ratio_, 'ratio', sl, start_date, end_date, test_end_date_check)
    
    path =  f'{path_crack_var_data}BATCH/v{test_end_date}/TRAIN_TEST_SET/'
    
    if not os.path.exists(path):
            os.makedirs(path, exist_ok = True)
#     end_date = '2021-09-30'
#     df_ti_top300.to_csv(f'{path}X_top300_top30_CRACK_{test_end_date_check}_DAILY_ratio_{sl}.csv')
#     df_ti_top300_ratio_.to_csv(f'{path}X_top300_ratio_top30_CRACK_{test_end_date_check}_DAILY_ratio_{sl}.csv')
    X_train0.to_csv(f'{path}X_train_top300_top30_CRACK_{end_date}_DAILY_ratio_{sl}.csv', encoding='utf-8-sig')
    X_test0.to_csv(f'{path}X_test_top300_top30_CRACK_{end_date}_DAILY_ratio_{sl}.csv', encoding='utf-8-sig')
    y_train0.to_csv(f'{path}/y_train_top300_top30_CRACK_{end_date}_DAILY_ratio_{sl}.csv', encoding='utf-8-sig')
    y_test0.to_csv(f'{path}y_test_top300_top30_CRACK_{end_date}_DAILY_ratio_{sl}.csv', encoding='utf-8-sig')
    X_train1.to_csv(f'{path}X_train_top300_ratio_top30_CRACK_{end_date}_DAILY_ratio_{sl}.csv', encoding='utf-8-sig')
    X_test1.to_csv(f'{path}X_test_top300_ratio_top30_CRACK_{end_date}_DAILY_ratio_{sl}.csv', encoding='utf-8-sig')
    y_train1.to_csv(f'{path}y_train_top300_ratio_top30_CRACK_{end_date}_DAILY_ratio_{sl}.csv', encoding='utf-8-sig')
    y_test1.to_csv(f'{path}y_test_top300_ratio_top30_CRACK_{end_date}_DAILY_ratio_{sl}.csv', encoding='utf-8-sig')    
    
