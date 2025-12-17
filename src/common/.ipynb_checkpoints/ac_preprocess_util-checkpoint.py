# -*- coding: utf-8 -*-


'''
#################################################
ㅇFile history
 - 최초 생성일 : 2023-08-30
 1) Automl 중요변수 선정로직 수정
    : prepare_feature_selection,
 2) 파생변수 생성 수정(생성)
    : ti_add7_new, generate_derived_var_new,  ti_select3_new
#################################################
'''
import os
import numpy as np
import math
from matplotlib import pyplot as plt
import seaborn as sns
import glob
import pandas as pd
from pandas.tseries.offsets import BDay
import re
import dlp
import time
from functools import reduce
from tqdm import tqdm_notebook
import technical_indicator
import datetime
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from pandas.tseries.offsets import BDay 
from pandas.tseries.offsets import MonthEnd, MonthBegin

import gc
from tqdm import tqdm
from sklearn.cluster import AgglomerativeClustering
from pycaret.anomaly import *
from pycaret.anomaly import setup as setup_anom
from pycaret.anomaly import models as models_anom
from pycaret.anomaly import create_model as create_model_anom
from pycaret.anomaly import assign_model as assign_model_anom
from pycaret.clustering import *
from pycaret.clustering import setup as setup_clust
from pycaret.clustering import create_model as create_model_clust
from pycaret.clustering import assign_model as assign_model_clust
from pycaret.clustering import plot_model as plot_model_clust

from pycaret.regression import *
from pycaret.regression import setup as setup_regres
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import Normalizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import MaxAbsScaler

from sklearn.metrics import mean_squared_log_error
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_log_error
from scipy import stats
from scipy.stats import dirichlet

import pygam
from pygam import LinearGAM


import sys
sys.path.append('./src/common')
import DBHelper_AC as dbh




TA = technical_indicator.TA()


def drop_duplicate_pred_result(pred_rslt):
    pred_rslt['key'] = pred_rslt['PRED_DATE'] + pred_rslt['PRED_TARGET_DATE'] + pred_rslt['PRED_TARGET_POINT']
    pred_rslt.drop_duplicates('key', keep = 'last', inplace = True)
    pred_rslt.drop('key', axis = 1, inplace = True)
    return pred_rslt


def check_file_mod_time(file):
    return datetime.datetime.strptime(time.ctime(os.path.getmtime(file)), "%a %b %d %H:%M:%S %Y").strftime('%Y-%m-%d:%H:%M:%S')

def get_biz_past_date(date, period):
    return (pd.to_datetime(date)-BDay(period)).strftime('%Y-%m-%d')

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

def data_proc(df):
    """
    :param df: 특수문자 및 문자열을 제거할 데이터 프레임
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
            korean = re.compile('[\u3131-\u3163\uac00-\ud7a3]+')
            df[c] = [re.sub(korean,'', x) if type(x) == str else x for x in df[c].values]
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
    # 분산 0 제거 
    df = df.loc[:, df.columns[df.var() != 0]]
    return df

def sync_date(df, start_date, end_date, freq):
    from pandas.tseries.offsets import BDay
    if freq != 'D':
        df.index = [(pd.to_datetime(d) +BDay(0)).strftime('%Y-%m-%d') for d in df.index]
        first= df.index.drop_duplicates()[0]
        last = df.index.drop_duplicates()[-1]
        df_join = pd.DataFrame(index = pd.date_range(start = first, end = last, freq ='b'))
        for i in range(len(df.columns)):
            df_slice = pd.DataFrame(df.iloc[:,i].dropna())
            df_merge = pd.DataFrame(index = pd.date_range(start = first, end = last, freq ='b').strftime('%Y-%m-%d'))
            #df_slice = df_slice
            #date = pd.merge(date, df_slice, left_index = True, right_index = True, how = 'left')
            df_merge = pd.merge(df_merge, df_slice, left_index = True, right_index =True, how = 'left' )
            df_join = pd.concat([df_join, df_merge], axis =1)
        df = df_join
    else:
        pass
    date = pd.DataFrame(index= pd.date_range(start = start_date , end = end_date, freq = 'b'))
    ret = pd.merge(date, df, left_index = True, right_index = True, how = 'left')
    return ret

# 각 변수별 EDA Table 산출
# data_full에 raw(historical) data를 입력
def EDA(data_full, freq = "D", obs_min_date="2015-01-01", obs_max_date="2021-01-01", 
        obs_min_date_miss = "2017-01-01", obs_max_date_miss = "2021-01-01", denom={}, obs_str_date="2015-01-01"):

    #최소 관측 기간 전후의 관측값이 존재하는 변수만 선택
    data = data_full.loc[data_full.index >= obs_str_date]
    #최소 관측 기간 전후의 관측값이 존재하는 변수만 선택
    data = data.loc[:, get_valid(data, obs_min_date, obs_max_date)] 
    # 결측율 계산용 dataframe
    data_missing = data[(obs_min_date_miss <= data.index) & (data.index < obs_max_date_miss)]
    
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

def get_org_var_name(var_name : str):
    if '^' in var_name:
        var_name = var_name.split('^')[0]
    org_var_name = var_name.split('_')[0]
    return org_var_name


# start_date 와 end_date 사이의 business days 주기별로 계산
def biz_cnt(start_date, end_date) :
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    denom = {}
    delta = datetime.datetime.strptime(end_date,'%Y-%m-%d') - datetime.datetime.strptime(start_date,'%Y-%m-%d')
    denom['A'] = int(delta.days/260)
    denom['SA'] = int(np.busday_count(start_date, end_date)/120) 
    denom['Q'] = int(np.busday_count(start_date, end_date)/60)
    denom['M'] = int(np.busday_count(start_date, end_date)/20)
    denom['BW'] = int(np.busday_count(start_date, end_date)/10)
    denom['W'] = int(np.busday_count(start_date, end_date)/5)
    denom['D'] = int(np.busday_count(start_date, end_date))
    
    return denom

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
        valid_col2 = last_valid[last_valid >= obs_max_date].index.values
        valid_col = np.intersect1d(valid_col, valid_col2)     
    return valid_col

# 변수별 이상치 개수 추출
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
    df = df.interpolate(method = 'cubic')
    df = df.bfill()
    df = df.ffill()
    return df

def remove_missing_renew(df):

    temp = df.copy()
    df_minmax = pd.DataFrame([temp.max(), temp.min()]).T
    df_minmax.columns = ['MAX','MIN']

    df_cubic = df.interpolate(method = 'polynomial', order = 1, limit = 1, limit_direction = 'both')
    df_cubic = df_cubic.interpolate(method = 'polynomial', order = 3, limit_direction = 'both')
    df_cubic = df_cubic.bfill()
    df_cubic = df_cubic.ffill()  

    for col in df_cubic.columns:
        df_cubic_col = df_cubic[[col]].copy()
        df_cubic_col.iloc[np.where((df_cubic_col > df_minmax.loc[col, 'MAX']) | (df_cubic_col < df_minmax.loc[col, 'MIN']))[0]] = np.nan
        df_cubic_col = df_cubic_col.interpolate(method = 'polynomial', order = 1).bfill().ffill()
        df_cubic[[col]] = df_cubic_col.values
        
    return_df = df_cubic.copy()
    del df_cubic
    return return_df


def map_var_meta(df : pd.DataFrame, var_meta : pd.DataFrame):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    featname_org = [get_org_var_name(c) for c in df.columns]
    varlist_meta = pd.DataFrame([list(df.columns), featname_org]).T
    varlist_meta.columns = ['VAR_NAME_ticker', 'VAR_NAME_META']
    varlist_meta = pd.merge(varlist_meta, var_meta, left_on = 'VAR_NAME_META', right_on = 'VAR_NAME', how = 'left')
    ret = varlist_meta.drop('VAR_NAME_META', axis = 1)
    return ret



def remove_ohl(df):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    searchfor = ["LOW", "_HIGH", "_OPEN","_CHANGE"]
    close_column = df.columns[~df.columns.str.contains('|'.join(searchfor))]
    df = df.loc[:,close_column]
    return df

def remove_pct_chg(df):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    close_column = df.columns[['_CHANGE$PCT' not in c for c in df.columns]]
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
    var_list = {}
    columns = np.full((df_corr.shape[0]), True, dtype=bool)
    for i in range(df_corr.shape[0]):
        if df_corr.iloc[i,(i+1):].max() >= threshold:
            if columns[i]:
                columns[i] = False
    result = data_intp.loc[:, data_intp.columns[columns]]
    var_list['corr'+str(threshold)] = list(result.columns.values)
    return var_list, result


def get_ohl(df_close, df):
    """
    test_function does blah blah blah.

    :param p1: describe about parameter p1
    :param p2: describe about parameter p2
    :param p3: describe about parameter p3
    :return: describe what it returns
    """ 
    close_col_list = [get_org_var_name(f) for f in list(df_close.columns)]
    close_col_set = set(close_col_list)
    close_col_list_no_dup = list(close_col_set)
    searchfor = ["LOW", "HIGH", "OPEN", "CLOSE", "VOLUME", 'CHANGE$PCT','ART','ARTVOL','TONE','POLARITY']
    remain = []
    for c in df.columns:
        if c =='Date':
            continue
        olh = c.split('_')[1]
        if (get_org_var_name(c) in close_col_list_no_dup) and (olh in searchfor) :
            remain.append(c)
        else:
            pass
    ret = df.loc[:,remain]
    return ret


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
        dlp.log('Error : choose right scaler')
        return
    ret = pd.DataFrame(ret, columns = df.columns, index = df.index)
    return ret

def scale_daily(df : pd.DataFrame, train_end_date):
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

def anomy_replace(df):
    
    # 원리 : MAX,MIN과 두 번쨰 MAX,MIN 의 차이가, Median과 두 번쨰 MAX,MIN 의 차이보다 큰경우 
    # anomy 변수로 채택하고
    # 기존 MAX, MIN를 두번째 MAX,MIN으로대체
    
    temp_df = df.copy()
    temp_df_excp_y = temp_df[[x for x in temp_df.columns if x not in ['y', 'ds', 'USDKRW']]]
    
    temp_summary = temp_df_excp_y.apply(lambda x : np.percentile(x,[0,0.27,50,99.73,100], interpolation = 'nearest')).transpose()# 3sigma 기준
    temp_summary.columns = ['MIN', '2nd_MIN','MEDIAN','2nd_MAX', 'MAX']
    temp_summary['MIN_diff']= temp_summary['2nd_MIN'] - temp_summary['MIN']
    temp_summary['MAX_diff']= temp_summary['MAX'] - temp_summary['2nd_MAX'] 
    temp_summary['Median_MAX_diff']= temp_summary['2nd_MAX'] - temp_summary['MEDIAN']
    temp_summary['Median_MIN_diff']= temp_summary['MEDIAN'] - temp_summary['2nd_MIN']
    filter_ = (temp_summary['MIN_diff'] > temp_summary['Median_MIN_diff']) | (temp_summary['MAX_diff'] > temp_summary['Median_MAX_diff'])
    anomy_var_list = temp_summary.loc[filter_].index.tolist()
    temp_df[anomy_var_list] = np.clip(temp_df[anomy_var_list], temp_summary.loc[anomy_var_list, '2nd_MIN'].values, temp_summary.loc[anomy_var_list, '2nd_MAX'].values)
    
    return temp_df

#======================================================================================================================================
# 1. 전체 변수 중 |Skew| > 2.5 or |Kurt| > 8 or outliers_ratio > 0.5 인 변수들(outliers) 추출
#data랑 EDA 변수 순서 동일해야하는거 아닌지 확인필요
def filter_outliers (data, EDA, skew_thres = 2.5, kurt_thres=8, outlier_ratio=5):
    #data = data.set_index('Date')
    s_cols = sorted(data.columns)
    data = data[s_cols]
    EDA.sort_values(by = "index", inplace = True)
    #EDA.reset_index(drop = True, inplace = True)
    out_index = EDA[(abs(EDA['skew']) > skew_thres)| (abs(EDA['kurt']) > kurt_thres) | (EDA['outliers_ratio'] > outlier_ratio)].index

    outliers = data.loc[:, list(set(out_index).intersection(set(data.columns)))]
    return outliers

# ======================================================================================================================================
# 2. EDA에 IQR, lower, upper 추가 후 outliers_EDA 만 추출

def outliers_EDA (outliers, EDA, skew_thres = 2.5, kurt_thres=8, outlier_ratio=5):
    EDA.sort_values(by = "index", inplace = True)
    EDA.reset_index(inplace = True)
    EDA['IQR'] = EDA['75%'] - EDA['25%']
    EDA['lower'] = EDA['25%'] - 1.5*EDA['IQR']
    EDA['upper'] = EDA['75%'] + 1.5*EDA['IQR']
    out_EDA = EDA[(abs(EDA['skew']) >skew_thres) |(abs(EDA['kurt']) > kurt_thres) | (EDA['outliers_ratio'] > outlier_ratio)]
    #out_EDA = out_EDA.reset_index() # index를 reset하여 outliers와 index 맞춰줌
    #out_EDA.drop('index', axis = 1, inplace = True) # 기존 index 삭제
    return out_EDA



# ======================================================================================================================================
# 3. outliers 중 IQR 기준 이상치인 값에 1, 정상인 값에 0을 표시하는 리스트 'outlier_yn' 생성

def out_yn (outliers, out_EDA):
    outlier_yn = []
    for e in outliers.columns:
        outlier_yn.append(list(np.where((outliers.loc[:,e] < out_EDA['lower'].loc[e]) | (outliers.loc[:,e] > out_EDA['upper'].loc[e]), 1, 0)))
    return outlier_yn


# ======================================================================================================================================
# 3-1. outliers 중 2020년(After COVID-19) 이전에도 이상치가 발생한 데이터 out_before_2020 분리 -> Log 정규화 실시 예정

def out_to_log (outliers, outlier_yn):
    out_2019 = outliers['2015-01-01':'2020-01-01']
    out_2019_log_index = []
    for i in range(0, len(out_2019.columns)):
        for j in range(0, len(out_2019)):
            if outlier_yn[i][j] != 0:
                out_2019_log_index.append(i)
            else:
                pass
    out_2019_log_index = list(set(out_2019_log_index))
#     print("2020년 이전에도 이상치가 발생한 변수 개수: ", len(out_2019_log_index))
    out_2019_log = outliers.iloc[:, out_2019_log_index]
    return out_2019_log


# ======================================================================================================================================
# 4. outliers의 D-days ~ D+days 총 (2*days + 1 )일치 평균을 계산한 ma 생성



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

def robust_scaler(X_train, X_test):

    rb_scaler = RobustScaler()
    
    # 훈련 데이터 모수 분포 저장 및 스케일링
    X_train_scaled = rb_scaler.fit_transform(X_train)
    # 테스트 데이터 스케일링
    X_test_scaled = rb_scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled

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

def log_action(df, params, skew_thres = 2.5, outr_thres = 5, kurt_thres = 0):
    
    freq = params['freq']
    # 시계열 시작일
    obs_start_date = params['obs_start_date']
    # 시계열 종료일
    obs_end_date = params['obs_end_date']
    # 결측치 계산 기간 시작일
    obs_min_date_miss =params['obs_min_date_miss']
    # 결측치 계산 기간 종료일
    obs_max_date_miss = params['obs_max_date_miss']
    # 데이터 필수 가용기간 시작일
    obs_min_date = params['obs_min_date']
    # 데이터 필수 가용기간 종료일
    obs_max_date = params['obs_max_date']
    
    denom = biz_cnt(obs_min_date_miss, obs_max_date_miss)
    eda = EDA(df, freq, obs_min_date, obs_max_date, obs_min_date_miss, obs_max_date_miss, denom, obs_start_date)
    eda = eda.loc[df.columns,:]
    log_result, skew_tot = log_trans(df, eda, skew_thres, kurt_thres)
    return log_result, skew_tot, eda

def out_change2 (outliers, ma, ma_days, days):
    out_changed = outliers.copy()
    change_count = 0
    for i in range(0,len(out_changed.columns)):
        for j in range(ma_days, len(out_changed)-ma_days):
            if ma.iloc[j,i] != 0 :
                # if(ma.iloc[j-days, i] )
                if (
                    [ma.iloc[j-days:j+days, i]] == 0
                ).all(): # 앞뒤 days일 모두 0(정상)일 경우
                    change_count += 1
#                     print("============================================") # 변경된 index & row 확인
#                     print("No.: ", change_count) # 데이터 변경 카운트
#                     print("Column: ", out_changed.columns[i]) # 변경된 데이터의 컬럼명
#                     print("Index: ", i) # 변경된 데이터의 인덱스
#                     print("Row: ", j) # 변경된 데이터의 로우
#                     print("대체 전: ", out_changed.iloc[j,i])
#                     print("대체 후: ", ma.iloc[j,i])
                    out_changed.iloc[j,i] = ma.iloc[j,i] # 이상치를 ma로 대체
                else:
                    pass
    return out_changed



#raw_to_corr_mat
def raw_to_corr_mat(df_raw):
    raw_input = df_raw.iloc[:,:] # 첫 열 date 제외
    raw_corr_mtrx = raw_input.corr() # covariance matrix 생성
    raw_corr_mtrx_abs = raw_corr_mtrx.abs() # 절대값으로 변환
    return raw_corr_mtrx_abs


def prepare_feature_selection(df_with_target, target_name, train_end_date, metric = 'MAPE'):
    s = setup_regres(data = df_with_target.loc[:train_end_date,:], target = target_name, fold_strategy = 'timeseries', n_jobs = None, data_split_shuffle = False, remove_perfect_collinearity = False, verbose = False, silent = True)
    models = compare_models(exclude = ['catboost','knn','et','xgboost','gbr'],sort = metric, verbose = False)
    score_board = pull()
    return models, score_board



def preprocess(df, params):
    root_path = params['root_path']
    today = params['run_date']
    var_meta = params['var_meta']
    # 데이터 원장 명
    raw_file_name = params['raw_file_name']
    # 데이터 원장 주기
    freq = params['freq']
    # 시계열 시작일
    obs_start_date = params['obs_start_date']
    # 시계열 종료일
    obs_end_date = today
    # 결측치 계산 기간 시작일
    obs_min_date_miss =params['obs_min_date_miss']
    # 결측치 계산 기간 종료일
    obs_max_date_miss = params['obs_max_date_miss']
    # 데이터 필수 가용기간 시작일
    obs_min_date = params['obs_min_date']
    # 데이터 필수 가용기간 종료일
    obs_max_date = params['obs_max_date']
    # 상관계수 계산 기간 시작일
    corr_start_date = params['corr_start_date']
    # 상관계수 계산 기간 종료일
    corr_end_date = params['corr_end_date']
    # 최빈값 비중 cutoff
    mod =params['mod']
    # 결측치 비중 cutoff
    miss = params['miss']
    # 다중공선성 제거 상관계수 cutoff
    corr_threshold = params['corr_threshold']
    # 이상치 처리 비중
    voting_cutoff = params['voting_cutoff']
    gdelt_flag = params['gdelt_flag']
    path_log = params['path_log']
    
    path_LOG_opr_today = '{}{}/'.format(path_log,today)
    
    done_path_raw = path_LOG_opr_today+'prep/RAW/'
    done_path_cp0 = path_LOG_opr_today+'prep/DATA_PROC/'
    done_path_cp1 = path_LOG_opr_today+'prep/BEFORE_MISSMODE/'
    done_path_cp2 = path_LOG_opr_today+'prep/AFTER_MISSMODE/'
    #done_path_cp3 = path_LOG_opr_today+'prep/AFTER_CORR/
    done_path_cp4 = path_LOG_opr_today+'prep/OUTL/'
    eda_path = path_LOG_opr_today+'prep/EDA/'

    if not os.path.exists(path_LOG_opr_today):
        os.makedirs(path_LOG_opr_today, exist_ok=True)
        
    if not os.path.exists(done_path_raw):
        os.makedirs(done_path_raw, exist_ok=True)
        
    if not os.path.exists(done_path_cp0):
        os.makedirs(done_path_cp0, exist_ok=True)
        
    if not os.path.exists(done_path_cp1):
        os.makedirs(done_path_cp1, exist_ok=True)

    if not os.path.exists(done_path_cp2):
        os.makedirs(done_path_cp2, exist_ok=True)

    if not os.path.exists(done_path_cp4):
        os.makedirs(done_path_cp4, exist_ok=True)    

    if not os.path.exists(eda_path):
        os.makedirs(eda_path, exist_ok=True)
        
    print(raw_file_name + ' 처리 시작')
    # cleanse & standardize
    # 날짜 중복 제거
    df.to_csv(done_path_raw+'BULK_RAW_'+raw_file_name+'.csv')
    df = data_proc(df)
    # 분산 0 변수 제거
    if gdelt_flag == True:
        pass
    else:
        df = remove_var_zero(df)
    df.to_csv(done_path_cp0+'BULK_CP0_'+raw_file_name+'.csv')
    print(raw_file_name, 'remove_var_zero')
    print(raw_file_name, '잔여 변수 :'+str(len(df.columns)))
    # bday 기준 날짜 표준화
    df = sync_date(df, obs_start_date, obs_end_date, freq)
    print(raw_file_name, 'EDA')
    # 원장 주기 별 데이터 최대 point 수 
    denom = biz_cnt(obs_min_date_miss, obs_max_date_miss)
    # EDA
    eda = EDA(df, freq, obs_min_date, obs_max_date, obs_min_date_miss, obs_max_date_miss, denom, obs_start_date)
    eda.to_csv(eda_path+'EDA_'+raw_file_name+'.csv')
    ################################### 변수별 마지막 날짜 기록 to log
    
    df.to_csv(done_path_cp1+'BULK_CP1_'+raw_file_name+'.csv')
    # 결측 최빈 값 기준 필터링
    df, eda = data_filtering(df, eda, miss, mod)
    
    df.to_csv(done_path_cp2+'BULK_CP2_'+raw_file_name+'.csv')
    print(raw_file_name, 'data_filtering')
    print(raw_file_name, '잔여 변수 :'+str(len(df.columns)))
    # Meta mapping
    var_meta_map = map_var_meta(df, var_meta)
    
    # 보간
    df = remove_missing_renew(df)
    df_save = df.copy()
    if gdelt_flag == True:
        df['Date'] = pd.date_range(start = obs_start_date, end = obs_end_date, freq = 'b').strftime('%Y-%m-%d')
        return df, None, None
    else:
        if 'INV' in raw_file_name:
            # 변화율 제거
            df_close = remove_pct_chg(df)
            # 시가/고가/저가 제거
            df = remove_ohl(df_close)

        print('Corr')
        # 상관계수 matrix 계산
        ######### 다중공선성 로직 제거
        '''df_corr = get_corr(df, corr_start_date, corr_end_date)

        # 동일 원장 내 다중 공선성 제거
        # 상관계수 0.99 제거
        var_list, df_corr_rm = remove_corr(df_corr, df, corr_threshold)
        print('remove_corr')
        print('잔여 변수 :'+str(len(df.columns)))
        df_corr_rm.to_csv(done_path_cp3+'BULK_CP3_'+raw_file_name+'.csv')
        if 'INV' in raw_file_name:
        # 시가/고가/저가 로드
            df_corr_rm = get_ohl(df_corr_rm , df_save)'''
        ##############
        df_corr_rm = df.copy()
        if 'INV' in raw_file_name:
        # 시가/고가/저가 로드
            df_corr_rm = get_ohl(df_corr_rm , df_save)

        print(raw_file_name, 'Anomaly')
        df_corr_rm.index.name='Date'
        df_corr_rm.reset_index(inplace=True)

        outliers = filter_outliers(df_corr_rm, eda)
        #return outliers_EDA(outliers, eda)
        out_EDA = outliers_EDA(outliers, eda).set_index('index')
        outlier_yn = out_yn(outliers, out_EDA)
        ma = moving_average(outliers, outlier_yn, ma_days=2)
        out_changed = out_change(outliers, ma, ma_days = 2, days = 10)
        ##############################################
        if len(out_EDA) == 0:
            outl_result_sorted = df_corr_rm.copy()
            df_outl_point = pd.DataFrame(columns = ['SRC1', 'SRC2', 'Date',
                                                'Var', 'Before', 'After'])
            df_outl_var = pd.DataFrame(columns = ['SRC1', 'SRC2', 'Total_var',
                                              'Prep_cnt', 'Var_ratio'])
        else:
            ##############################################
            df_outl_point = pd.DataFrame(columns = ['SRC1', 'SRC2', 'Date',
                                                'Var', 'Before', 'After'])
            df_outl_var = pd.DataFrame(columns = ['SRC1', 'SRC2', 'Total_var',
                                              'Prep_cnt', 'Var_ratio'])

            ############ Outlier Log (Point) ###############
            src1 = raw_file_name.split('_')[0]
            src2 = raw_file_name.split('_')[1]
            for var in tqdm(outliers.columns):
                bool_lst = list(map(lambda x,y : x != y, out_changed.loc[:,var].values, outliers.loc[:,var].values))
                if sum(bool_lst) == 0:
                    continue;
                bef_changed = outliers.loc[bool_lst, var]
                changed = out_changed.loc[bool_lst, var]
                tmp = pd.concat([bef_changed, changed], axis=1)
                tmp.columns = ['Before', 'After']
                tmp.reset_index(inplace=True)
                tmp['Var'] = var
                tmp['SRC1'] = src1
                tmp['SRC2'] = src2
                df_outl_point = pd.concat([df_outl_point, tmp])
            ###############################################


            ######### Outlier Log (Variable) ###############
            tmp = pd.DataFrame([[src1, src2, len(df_corr_rm.columns), len(df_outl_point.Var.unique()), len(df_outl_point.Var.unique())/len(df_corr_rm.columns)*100]],columns = ['SRC1', 'SRC2', 'Total_var',
                                          'Prep_cnt', 'Var_ratio'])
            df_outl_var = pd.concat([df_outl_var, tmp])
            ################################################


            ############## Outlier + Non-Outlier Merge #####
            no_outlier = df_corr_rm.iloc[:, ~(df_corr_rm.columns.isin(out_changed.columns.values))]
            no_outlier.index.name = 'Date'
            out_changed.index = no_outlier.index

            outlier_result = pd.merge(no_outlier, out_changed, left_index = True, right_index = True, how = 'outer')
            # input data와 동일하게 column 순서 정렬
            org_cols = list(df_corr_rm.columns)
            outl_result_sorted = outlier_result[org_cols]
            
        df_outl_var.to_csv(done_path_cp4+'OUTL_VAR_'+raw_file_name+'.csv')
        df_outl_point.to_csv(done_path_cp4+'OUTL_POINT_'+raw_file_name+'.csv')
        return outl_result_sorted, df_outl_point, df_outl_var


def create_select_feat(init_data_path_sd):
    # create select_feat dataframe > [['VAR_NAME', 'DIR']] 
    
    # lst_select_feat = [f for f in glob(init_data_path+'*') if '_MV_' not in f and '0C97E3C0' not in f] + [f for f in glob(init_data_path_local+'*') if 'BULK_RAW' in f]
    lst_select_feat = [f for f in glob.glob(init_data_path_sd+'*') if 'BULK_' in f and 'GDELT_GKG' not in f]
    select_feat = pd.DataFrame()
    for file_name in lst_select_feat:
        print(file_name)
        df_select_feat = pd.read_csv(file_name)
        for w in ['BULK_INIT/', 'crack/']:
            if w in file_name:
                file_name = file_name.split(w)[-1].replace('.csv', '')
                print(f'CHANGED: {file_name}')
            del w
        select_feat = select_feat.append(pd.DataFrame({'VAR_NAME': df_select_feat.columns, 'DIR': file_name}),
                                         sort=False, ignore_index=True)
        del file_name, df_select_feat
    del lst_select_feat
    for w in ['date', 'unnamed']:
        select_feat = select_feat[~select_feat.VAR_NAME.str.contains(w, case=False)].reset_index(drop=True)
    select_feat.VAR_NAME = select_feat.VAR_NAME.str.strip()
    
    cc = select_feat[select_feat.duplicated('VAR_NAME', keep=False)].sort_values(by=['VAR_NAME'])
    if cc.shape[0] != 0:
        print(cc.DIR.unique())
        raise ValueError("VAR_NAME in select_feat is not unique..")
    # select_feat = select_feat[select_feat.VAR_NAME.isin(df_done_ohl.columns)]
    return select_feat

def create_select_feat_gdelt(init_data_path_sd):
    # create select_feat dataframe > [['VAR_NAME', 'DIR']]
    #init_data_path_sd = path_AI_COMMON+'DONE2022-05-10/'   #'BULK_SD/'
    
    # lst_select_feat = [f for f in glob(init_data_path+'*') if '_MV_' not in f and '0C97E3C0' not in f] + [f for f in glob(init_data_path_local+'*') if 'BULK_RAW' in f]
    lst_select_feat = [f for f in glob.glob(init_data_path_sd+'*') if 'GDELT_GKG' in f]
    select_feat = pd.DataFrame()
    for file_name in lst_select_feat:
        print(file_name)
        df_select_feat = pd.read_csv(file_name)
        for w in ['BULK_INIT/', 'crack/']:
            if w in file_name:
                file_name = file_name.split(w)[-1].replace('.csv', '')
                print(f'CHANGED: {file_name}')
            del w
        select_feat = select_feat.append(pd.DataFrame({'VAR_NAME': df_select_feat.columns, 'DIR': file_name}),
                                         sort=False, ignore_index=True)
        del file_name, df_select_feat
    del lst_select_feat
    for w in ['date', 'unnamed']:
        select_feat = select_feat[~select_feat.VAR_NAME.str.contains(w, case=False)].reset_index(drop=True)
    select_feat.VAR_NAME = select_feat.VAR_NAME.str.strip()
    
    cc = select_feat[select_feat.duplicated('VAR_NAME', keep=False)].sort_values(by=['VAR_NAME'])
    if cc.shape[0] != 0:
        print(cc.DIR.unique())
        raise ValueError("VAR_NAME in select_feat is not unique..")
    # select_feat = select_feat[select_feat.VAR_NAME.isin(df_done_ohl.columns)]
    return select_feat

def generate_derived_var(df, df_total, df_select_feat):   
    # df = df_done_ohl_filter
    # df_total = df_done_ohl
    # df_select_feat = select_feat
    
    # shift 아닌 부분
    df_ti = pd.DataFrame(index=df.index)
    ti_cols = []
    # column 별로 돌아가며 파생변수 생성
    lst_col_filter = df.columns
    for ind in tqdm_notebook(range(len(lst_col_filter))):
        col = lst_col_filter[ind]
        
        try:
            filename = df_select_feat[df_select_feat.VAR_NAME == col].DIR.unique()[0]           
            c = col.split('_')[0]
            print(f'Working on {filename}, {col}, {str(ind)}') 

            if('INV$' in col):
                whole_df = pd.read_csv(filename)
                whole_df = whole_df.set_index('Date')
                df_ohlcv = whole_df.filter(like=c)
                df_ohlcv = df_ohlcv[df_ohlcv.index.isin(df.index)]
            else:
                df_ohlcv = df.filter(like=c)

            df_ti_temp = get_ti3(df_ohlcv, col, filename)
            df_ti = pd.merge(df_ti, df_ti_temp, left_index=True, right_index=True, how='outer')
            
        except Exception as err:
            print(err)
            print(f'NO files or NO derived var (get_ti3) > error: {col}')
    print(f'df_ti.shape: {df_ti.shape}')

    df_ti.dropna(how='all', inplace=True)
    df_ti.index = df.index

    # shift 파생변수(+1M , +2M 등) 생성 대상 추출
    print('파생변수 대상 추출')
    data_ti = ti_select3(df, df_total, df_select_feat)
    data_ti.index = df_ti.index
    # shift 파생변수 생성
    df_add7 = ti_add7(data_ti)
    df_add7.index = df_ti.index

    df_ti= df_ti.replace([np.inf, -np.inf], np.nan)
    print(f'df_ti.shape: {df_ti.shape}')
    df_add7 = df_add7.replace([np.inf, -np.inf], np.nan)
    print(f'df_add7.shape: {df_add7.shape}')

    # 기존 기술적 파생변수와 shift 파생변수 병합
    ti_only = pd.merge(df_ti, df_add7, left_index=True, right_index=True, how = 'outer')
    print(f'data_ti.shape: {data_ti.shape}, df_ti.shape: {df_ti.shape}, ti_only.shape: {ti_only.shape}')
    print(df_ti.shape[1] + df_add7.shape[1], ti_only.shape[1])

    return data_ti, df_add7, ti_only


def generate_derived_var_new(df, df_total, src_info):   

    temp = df.copy()
    df_index = temp.index
    
    # shift 아닌 부분
    df_ti = pd.DataFrame(index=df_index)
    ti_cols = []
    # column 별로 돌아가며 파생변수 생성
    lst_col_filter = df.columns
    for ind in tqdm_notebook(range(len(lst_col_filter))):
        col = lst_col_filter[ind]
        try:
            filename = src_info[src_info.VAR_NAME == col]['SRC'].unique()[0]
            c = col.split('_')[0]
            print(f'Working on {filename}, {col}, {str(ind)}') 
            df_ohlcv = temp.filter(like = col).copy()
            df_ti_temp = get_ti3(df_ohlcv, col, filename)
            df_ti = pd.merge(df_ti, df_ti_temp, left_index=True, right_index=True, how='outer')
            
        except Exception as err:
            print(err)
            print(f'NO files or NO derived var (get_ti3) > error: {col}')
    print(f'df_ti.shape: {df_ti.shape}')

    df_ti.dropna(how='all', inplace=True)
    df_ti.index = df.index

    # shift 파생변수(+1M , +2M 등) 생성 대상 추출
    print('파생변수 대상 추출')
    data_ti = ti_select3_new(df, df_total, src_info)
    data_ti.index = df_ti.index
    # shift 파생변수 생성
    df_add7 = ti_add7_new(data_ti)
    df_add7.index = df_ti.index

    df_ti= df_ti.replace([np.inf, -np.inf], np.nan)
    print(f'df_ti.shape: {df_ti.shape}')
    df_add7 = df_add7.replace([np.inf, -np.inf], np.nan)
    print(f'df_add7.shape: {df_add7.shape}')

    # 기존 기술적 파생변수와 shift 파생변수 병합
    ti_only = pd.merge(df_ti, df_add7, left_index=True, right_index=True, how = 'outer')
    print(f'data_ti.shape: {data_ti.shape}, df_ti.shape: {df_ti.shape}, ti_only.shape: {ti_only.shape}')
    print(df_ti.shape[1] + df_add7.shape[1], ti_only.shape[1])

    return data_ti, df_add7, ti_only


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

def get_multiply_var(df_gkg, col_list):
    df_rslt = pd.DataFrame()
    
    for col in col_list:
        col1 = col+'_POLTON'
        col2 = col+'_VOLTON'
        tmp_df= df_gkg.filter(like=col)
        df_rslt[col1]=tmp_df[col+'_POLARITY']*tmp_df[col+'_TONE']
        df_rslt[col2]=tmp_df[col+'_ARTVOL']*tmp_df[col+'_TONE']  
    
    return df_rslt    

def get_multiply_var_minmax(df_gkg, col_list):
    from sklearn.preprocessing import MinMaxScaler
    df_rslt = pd.DataFrame()
    scaler = MinMaxScaler()
    
    for col in col_list:
        col1 = col+'^VOLTONPOS'
        col2 = col+'^VOLTONNEG'
        col3 = col+'^VOLPOL'        
        
        df_tmp= df_gkg.filter(like=col) 
        df_tmp[col+'_NTONE'] = df_tmp[col+'_TONE']*-1 
        x_scaled = scaler.fit_transform(df_tmp)
        df_tmp.loc[:,:] = x_scaled       
        
        df_rslt[col1]=df_tmp[col+'_ARTVOL']*df_tmp[col+'_TONE']
        df_rslt[col2]=df_tmp[col+'_ARTVOL']*df_tmp[col+'_NTONE']  
        df_rslt[col3]=df_tmp[col+'_ARTVOL']*df_tmp[col+'_POLARITY']
        
    return df_rslt    

def get_multiply_var_maxabs(df_gkg, col_list):
    from sklearn.preprocessing import MaxAbsScaler
    df_rslt = pd.DataFrame()
    scaler = MaxAbsScaler()
    
    for col in col_list:
        col1 = col+'^VOLTON'
        col2 = col+'^POLTON'
        col3 = col+'^VOLPOL'        
        
        df_tmp= df_gkg.filter(like=col) 
       # df_gkg[col+'_NTONE'] = df_gkg[col+'_TONE']*-1 
        x_scaled = scaler.fit_transform(df_tmp)
        #df_tmp.loc[:,:] = x_scaled  
        df_scaled = pd.DataFrame(x_scaled)
        df_scaled.index = df_tmp.index
        df_scaled.columns = df_tmp.columns
        
        df_rslt[col1]=df_scaled[col+'_ARTVOL']*df_scaled[col+'_TONE']
        df_rslt[col2]=df_scaled[col+'_POLARITY']*df_scaled[col+'_TONE']  
        df_rslt[col3]=df_scaled[col+'_ARTVOL']*df_scaled[col+'_POLARITY']
        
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
   # try:
    df_gkg = pd.read_csv(filenames[0])
    df_gkg['Date'] = pd.to_datetime(df_gkg['Date'])
    df_gkg  = df_gkg.set_index('Date')

    df_gkg = df_gkg.loc[df.index.tolist(), :] 
    
    # 파생변수 생성
    df_rslt = get_multiply_var_maxabs(df_gkg, col_list) 
    print(f'df_rslt.shape: {df_rslt.shape}')
    
    del df_gkg
    gc.collect()
 #   except:
    #    print(f'NO files or NO derived var (get_ti3) > error: {col}')
    return data_ti, df_rslt


def get_ti3(ohlcv, col, filename):     
    
    if ('_FRED_D' in filename) or ('_INV_' in filename) or ('_MV_D' in filename) or ('_EIA_' in filename) or ('_BOK_D' in filename) or ('_INFO_' in filename):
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
        
        df_technical = [MA10,
                        MA20,
                        EMA10,
                        diff5,
                        diff10,
                        pct_chg5,
                        pct_chg10,
                        MACD10,
                        MACD20,
                        StochRSI10,
                        StochRSI20,
                        Bollinger10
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
    else:
        df_technical = pd.DataFrame()
        
    if ('_INV_' in filename ) and ('_CLOSE' in col): # only for features with high/low/volume
        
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
        if ('_COMMODITIES' in filename) or ('_INDICES' in filename) or ('_STOCKS' in filename) or ('_CURRENCIES' in filename) or ('_ETFS' in filename) or ('_FXFUTURES' in filename):
            OBV = TA.OBV(ohlcv, column = col)
            df_technical.extend([OBV])
        
    if ('_INFO_' in filename ) and ('$BOND$' in col): # only for features with high/low/volume
        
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
        
            
    if len(df_technical) == 0:
        df_merged = pd.DataFrame()
    else:   
        df_merged = reduce(lambda left, right: pd.merge(left, right, left_index = True, right_index = True, how='outer'), df_technical)
        del df_technical
        
        gc.collect()
        
    return df_merged


def ti_select3(data_selected, data_full, select_feat):
    ti_cols = []
    for col in (data_selected.columns):
        if len(select_feat[select_feat.VAR_NAME == col].DIR) == 0 :
            filename = ''
        else:
            filename = select_feat[select_feat.VAR_NAME == col].DIR.item()
        
        if ('_FRED_D' in filename):
            ti_cols.append(col)
        elif ('_EIA_' in filename):
            ti_cols.append(col)
        elif ('_INV_' in filename):
            ti_cols.append(col)
        elif ('_MV_D' in filename):
            ti_cols.append(col)
        elif ('_BOK_D' in filename):
            ti_cols.append(col)  
        elif ('_INFO_' in filename):
            ti_cols.append(col)  
        
        data_ti = data_full.loc[:,ti_cols]
    return data_ti


def ti_select3_new(data_selected, data_full, src_info):
    ti_cols = []
    for col in (data_selected.columns):
        if len(src_info[src_info.VAR_NAME == col]['SRC']) == 0 :
            filename = ''
        else:
            filename = src_info[src_info.VAR_NAME == col]['SRC'].item()
        
        if ('_FRED_D' in filename):
            ti_cols.append(col)
        elif ('_EIA_' in filename):
            ti_cols.append(col)
        elif ('_INV_' in filename):
            ti_cols.append(col)
        elif ('_MV_D' in filename):
            ti_cols.append(col)
        elif ('_BOK_D' in filename):
            ti_cols.append(col)  
        elif ('_INFO_' in filename):
            ti_cols.append(col)  
        
        data_ti = data_full.loc[:,ti_cols]
    return data_ti


# 추가 파생변수 7개 생성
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




#############################################
# 변화량 파생변수 생성
def ti_add7_new(data):
    shift0 = data[data.columns]
    shift1 = data[data.columns].shift(20)
    shift2 = data[data.columns].shift(40)
    shift3 = data[data.columns].shift(60)
    shift4 = data[data.columns].shift(80)
    
    div01 = shift1/shift0
    div12 = shift2/shift1
    div23 = shift3/shift2
    div34 = shift4/shift3
    
    diff01 = shift1-shift0
    diff12 = shift2-shift1
    diff23 = shift3-shift2
    diff34 = shift4-shift3
    
    ti_added = pd.concat([div01,div12,div23,div34,diff01,diff12,diff23,diff34], axis = 1)

    # 변수 설명이 추가된 컬럼명으로 변경
    new_cols = [data.columns + "^div01",
                data.columns + "^div12",
                data.columns + "^div23",
                data.columns + "^div34",
                data.columns + "^diff01",
                data.columns + "^diff12",
                data.columns + "^diff23",
                data.columns + "^diff34"]
    
    import itertools
    new_cols = list(itertools.chain.from_iterable(new_cols))
    ti_added.columns = new_cols
    
    return ti_added


def map_meta(df_feature, meta):
    df_fl =df_feature.loc[:,['col', 'Coef']]
    df_fl.columns = ['Field', 'Coef']
    df_fl['Coef_abs'] =abs(df_fl['Coef']) 
    df_fl['VAR_NAME_META'] = [c.split('^')[0].split('_')[0] for c in df_fl['Field'].tolist()]
    df_fl.index.name = 'index'
    df_fl.reset_index(inplace = True)
    df_fl = pd.merge(df_fl, meta, left_on = 'VAR_NAME_META', right_on = 'VAR_NAME', how = 'left')
    return df_fl

# 중요변수 rank을 받아서 시점에 맞게 70, 30개 골라주는 함수
def get_feat(df, df_feature, meta, rank_cutoff = 30):

    df_feature.sort_values('p2Ranksum', inplace = True)
    
    df_feature = map_meta(df_feature, meta)

    df_feature_no_bok_m = df_feature[(df_feature.SRC1 != 'BOK') | (df_feature.SRC2 != 'M')]
    
    # essential - 금융기획팀 중요변수 Flag
    df_feature_essential_no_bok_m = df_feature_no_bok_m[df_feature_no_bok_m.ESSENTIAL == 1]
    df_feature_not_essential_no_bok_m = df_feature_no_bok_m[df_feature_no_bok_m.ESSENTIAL != 1]

    feature_essential_nb = df_feature_essential_no_bok_m.Field.tolist()[:int(rank_cutoff*1/3)]
    feature_not_essential_nb = df_feature_not_essential_no_bok_m.Field.tolist()[:rank_cutoff-int(rank_cutoff*1/3)]
    
    if type(df) == type(None):
        feat_comb = None
    else:
        feat_comb = df.loc[:,feature_essential_nb+feature_not_essential_nb]
    
    df_features = pd.concat([df_feature_essential_no_bok_m.iloc[:int(rank_cutoff*1/3)],df_feature_not_essential_no_bok_m.iloc[:rank_cutoff-int(rank_cutoff*1/3)]], axis = 0)
    return feat_comb, df_features


def get_weight_dict(shift, exp_con = 10):
    exp_constant = exp_con
    weight_dict = {}

    weight_list = []
    for i in range(1,shift+1):
        weight_list.append(1/np.exp(i/10))

    for i in range(0,shift+1):
        weight_list_slice = weight_list[:i]
        weight_list_slice = np.array(weight_list_slice)
        divisor = sum(weight_list_slice)
        wls_div = weight_list_slice/divisor
        weight_dict[i+shift] = wls_div
    return weight_dict

def get_exp_smooth(seqex, weight_dict, shift, seq_name):
    pred_date_list = seqex.PRED_DATE.drop_duplicates().tolist()
    pred_target_date_list = seqex.PRED_TARGET_DATE.drop_duplicates().tolist()

    df_exp_smooth = pd.DataFrame()

    for date in pred_date_list:
        seqex_slice_by_date = seqex[seqex.PRED_DATE == date]
        seqex_slice_by_date= seqex_slice_by_date.loc[:,['PRED_TARGET_DATE', seq_name]]
        seqex_slice_by_date.set_index('PRED_TARGET_DATE', inplace = True)
        seqex_slice_by_date = seqex_slice_by_date.T
        seqex_slice_by_date.reset_index(inplace = True, drop = True)
        seqex_slice_by_date.index = [date]
        df_exp_smooth = df_exp_smooth.append(seqex_slice_by_date)

    df_ret = pd.DataFrame()
    for target_date in pred_target_date_list:
        exp_source = df_exp_smooth.loc[:,target_date].dropna()
        source_len = len(exp_source)
        weights = weight_dict[source_len+shift]
        weighted_ts = exp_source  * np.flip(weights, 0)
        exp_val = weighted_ts.sum()
        df_ret = df_ret.append(pd.DataFrame([exp_val], index = [target_date]))
    return df_ret

def get_exp_smooth_sum(df_exp_smooth, weight_dict, shift):
    df_result = pd.DataFrame()
    pred_target_date = df_exp_smooth.columns.tolist()
    for target_date in pred_target_date:
        exp_source = df_exp_smooth.loc[:,target_date].dropna()
        source_len = len(exp_source)
        weights = weight_dict[source_len+shift]
        weighted_ts = exp_source * np.flip(weights, 0)
        exp_val = weighted_ts.sum()
        df_result = df_result.append(pd.DataFrame([exp_val], index = [target_date]))
    return df_result



def mean_absolute_percentage_error(y_test, y_pred):
    """
    Calculate MAPE on the keras backend
    """
    return np.mean(np.abs((y_test - y_pred) / y_test)) * 100

def get_dir_accr(df_result, target):
    
    df_dir = pd.DataFrame()
    for i in df_result.index:
        last_value = df_result.loc[i].dropna().values[-1]
        last_date = df_result.loc[i].dropna().index[-1]
        pred_date = i
        if last_date > target.index[-1]:
            break
        pred_date_real = target.loc[i].values[0]
        target_date_real = target.loc[last_date].values[0]
        df_dir = df_dir.append(pd.DataFrame([pred_date,last_date,pred_date_real, last_value, target_date_real]).T)
    
    df_dir.columns = 'PRED_DATE', 'PRED_TARGET_DATE', 'TRUE_BASE', 'PRED_VAL', 'TRUE'
    df_dir.set_index('PRED_DATE', inplace = True)
    df_dir['DIR_TRUE'] = df_dir['TRUE_BASE'] > df_dir['TRUE'] 
    df_dir['DIR_PRED'] = df_dir['TRUE_BASE'] > df_dir['PRED_VAL'] 
    df_dir['DIR'] = df_dir['DIR_PRED'] == df_dir['DIR_TRUE']
    if len(df_dir.index) != len(df_result.index):
        df_dir.index = df_result.loc[:i].index[:-1]
    else:
        df_dir.index = df_result.index
    return df_dir

def get_daily_accr(df_result, target):
    error_table = pd.DataFrame(columns=['MAE', 'MSE', 'RMSE', 'CORR', 'RMSLE', 'MAPE'])

    for e in df_result.index:
        eval_date_range = sorted(set(target.index).intersection(df_result.loc[e].dropna().index))
        
        daily_pred = df_result.loc[e,eval_date_range].dropna().values
        
        daily_real = target.loc[eval_date_range].values.flatten()
        

        error = []
        for e in ['MAE', 'MSE', 'RMSE', 'CORR', 'RMSLE', 'MAPE']:
            if e == 'MAE':
                error.append(mean_absolute_error(daily_pred, daily_real))
            elif e == 'MSE':
                error.append(mean_squared_error(daily_pred, daily_real))
            elif e == 'RMSE':
                error.append(mean_squared_error(daily_pred, daily_real) ** 0.5)
            elif e == 'CORR':
                if (len(daily_pred) ==1) & (len(daily_real) ==1):
                    error.append(np.nan)
                else:
                    error.append(stats.pearsonr(daily_pred, daily_real)[0])
            elif e == 'RMSLE':
                error.append(mean_squared_log_error(daily_pred, daily_real) ** 0.5)
            elif e == 'MAPE':
                error.append(mean_absolute_percentage_error(daily_pred, daily_real))
        error = np.array(error)
        res = pd.DataFrame(error, index=['MAE', 'MSE', 'RMSE', 'CORR', 'RMSLE', 'MAPE']).T
        error_table = pd.concat([error_table, res])
    error_table.index = df_result.index
    error_table['TREND_SCORE'] = [x*50 +50 for x in error_table.CORR]
    return error_table


# 중요변수 버전 탐색 함수
def get_fs_ver(path_fs, today):
    # path_fs = dlp.dataset_paths['PREP']+'/data/fs/FSYYYY-mm-dd'
    fs_list = list(map(lambda x: x.split('FS')[1],sorted(glob.glob(path_fs+'FS*'))))
    if today not in fs_list:
        fs_list.append(today)
        fs_list.sort()
        
        idx = fs_list.index(today) - 1
    else:
        idx = fs_list.index(today)
    ret = fs_list[idx]
    return ret

def make_stair(pred_rslt):
    pred_date_list = sorted(list(set(pred_rslt.PRED_DATE)))

    df_result = pd.DataFrame()
    for pred_date in pred_date_list:
        pred_rslt_d = pred_rslt[pred_rslt.PRED_DATE == pred_date]
        pred_rslt_d.set_index('PRED_TARGET_DATE', inplace =True)
        pred_val_d = pred_rslt_d.PRED_VAL
        df_result = df_result.append(pred_val_d)

    df_result.index = pred_date_list
    return df_result


def check_empty_dates(table_name, run_date, m_what, correct, target_db = 0, check_length = 20, column_name = 'PRED_DATE'):
    before_month =  (pd.to_datetime(run_date) - BDay(check_length)).strftime('%Y-%m-%d')
    if len(m_what) != 0 :
        pred_rslt = dbh.select_data(table_name, target_db, column_name, DATE_START =before_month, DATE_END = run_date, PRED_TARGET_POINT = m_what)
    else:
        pred_rslt = dbh.select_data(table_name, target_db, column_name, DATE_START =before_month, DATE_END = run_date)
        
    pred_dates = pd.date_range(end = run_date, periods = check_length, freq = 'b').strftime('%Y-%m-%d')
    if (type(pred_rslt) != pd.DataFrame) or (len(pred_rslt) == 0):
        empty_dates = pred_dates
    else:
        if type(correct) == int:
            pred_rslt = pred_rslt[pred_rslt.CORRECT_YN == correct]
        db_pred_dates = sorted(list(set(pred_rslt[column_name])))
        empty_dates = [p for p in pred_dates if p not in db_pred_dates]
    return empty_dates

def get_macd(df, macd_short = 12, macd_long = 26, macd_signal = 9):
    macd_short, macd_long, macd_signal=12,26,9 #기본값
    df["MACD_short"]=df.iloc[:,0].ewm(span=macd_short).mean()
    df["MACD_long"]=df.iloc[:,0].ewm(span=macd_long).mean()
    df["MACD"]=df.apply(lambda x: (x["MACD_short"]-x["MACD_long"]), axis=1)
    df["MACD_signal"]=df["MACD"].ewm(span=macd_signal).mean()  
    df["MACD_OSC"]=df.apply(lambda x:(x["MACD"]-x["MACD_signal"]), axis=1)
    df["MACD_POSITION"]=df.apply(lambda x: (1 if x["MACD"]>x["MACD_signal"] else 0), axis=1)
    return df

def get_fs_ver(path_fs, today):
    fs_list = list(map(lambda x: x.split('FS')[1],sorted(glob.glob(path_fs+'FS*'))))
    if today not in fs_list:
        fs_list.append(today)
        fs_list.sort()
        idx = fs_list.index(today) - 1
    else:
        idx = fs_list.index(today)
    ret = fs_list[idx]
    return ret

def get_next_fs_ver(path_fs, today):
    fs_list = list(map(lambda x: x.split('FS')[1],sorted(glob.glob(path_fs+'FS*'))))
    
    if today not in fs_list:
        fs_list.append(today)
        fs_list.sort()
        idx = fs_list.index(today) 
    else:
        idx = fs_list.index(today)
        
    if idx == len(fs_list)-1:
        ret = None
    else:
        ret = fs_list[idx+1]
    return ret

def get_input_ver(path_PREP_prep, pred_target_point, path_fs, pred_date):
    input_file_list = sorted(glob.glob(path_PREP_prep+'DONE*/df_input_{}_v*.csv'.format(pred_target_point)))
    input_date_list = list(map(lambda x : x.split('/')[5].split('DONE')[1] , input_file_list))

    if pred_date in input_date_list:
        return pred_date

    end_date_limit_index = -1
    start_date_limit = get_fs_ver(path_fs, pred_date)
    end_date_limit = get_next_fs_ver(path_fs, pred_date)
    

    input_date_list = [i for i in input_date_list if i >= start_date_limit]
    if end_date_limit != None:
        input_date_list = [i for i in input_date_list if i < end_date_limit]
    
    if len(input_date_list) == 0:
        return None
    
    if end_date_limit == None:
        pass
    else:
        if pred_date not in input_date_list:
            input_date_list.append(pred_date)
            input_date_list.sort()
            end_date_limit_index = input_date_list.index(pred_date)
            if end_date_limit_index == 0:
                end_date_limit_index = end_date_limit_index + 1
            elif end_date_limit_index == len(input_date_list) - 1:
                end_date_limit_index = end_date_limit_index -1
            else:
                end_date_limit_index = end_date_limit_index + 1              
    return input_date_list[end_date_limit_index]

def get_raw_ver(path_RAW_TARGET, raw_file_name, today):
    raw_files = sorted(glob.glob('{}v*/BULK/*{}*.csv'.format(path_RAW_TARGET,raw_file_name)))

    raw_date_list = list(map(lambda x : x.split('/v')[1].split('/')[0] , raw_files))

    if today in raw_date_list:
        return today
    raw_date_list.append(today)
    raw_date_list.sort()
    
    if raw_date_list[-1] == today:
        return raw_date_list[-2]
    else:
        return raw_date_list[raw_date_list.index(today)+1]


def get_imp_ver(path_PREP_prep, path_fs, pred_date):
    imp_files = sorted(glob.glob('{}DONE*/df_imp_ti*.csv'.format(path_PREP_prep)))
    input_date_list = [i.split('/DONE')[-1].split('/')[0] for i in imp_files]

    if pred_date in input_date_list:
        return pred_date

    end_date_limit_index = -1
    start_date_limit = get_fs_ver(path_fs, pred_date)
    end_date_limit = get_next_fs_ver(path_fs, pred_date)
    
    input_date_list = [i for i in input_date_list if i >= start_date_limit]
    
    if len(input_date_list) == 0:
        return None
    
    if end_date_limit == None:
        pass
    else:
        input_date_list = [i for i in input_date_list if i < end_date_limit]
        if pred_date not in input_date_list:
            input_date_list.append(pred_date)
            input_date_list.sort()
            end_date_limit_index = input_date_list.index(pred_date)
            if end_date_limit_index == 0:
                end_date_limit_index = end_date_limit_index + 1
            elif end_date_limit_index == len(input_date_list) - 1:
                end_date_limit_index = end_date_limit_index -1
            else:
                end_date_limit_index = end_date_limit_index + 1
                
    return input_date_list[end_date_limit_index]




################################################################################################################
# 2023-11-10
# ###############################################################################################################


def get_time_vars(target_df, shift, cutoff_rt = 0.90):
    
    def_target = target_df.copy()
    
    if 'DataFrame' not in str(type(def_target)):
        def_target = pd.DataFrame(def_target)
   
    try:
        def_target.index = [x.strftime('%Y-%m-%d') for x in def_target['USDKRW'].index]
    except:
        pass
    
    ## GAM Param
    if shift == 20:
        splines_size = len(set([x[:7] for x in def_target.index]))
    else:
        splines_size = int(len(set([x[:7] for x in def_target.index]))/4)
    lam = np.logspace(-3, 3, 11)
    X = np.array([i for i in range(len(def_target.index))]).reshape(-1,1)
    
    # GAM Fit
    gam = LinearGAM(pygam.s(0, spline_order=1, n_splines = splines_size))
    gam.gridsearch(X, def_target.values.reshape(-1,1), lam=lam)
    y_hat = gam.predict(X)
    
    ## Make slope and DIR
    temp_cal_df = def_target.copy()
    temp_cal_df['SMOOTH_GAM'] = y_hat
    temp_cal_df['SLOPE'] = np.gradient(y_hat)
    temp_cal_df['SLOPE_DIR'] = [1 if x > 0 else -1 if x < 0 else 0 for x in np.gradient(y_hat)]

    ## get local extremum point
    by_len = shift
    local_extremum_df = pd.DataFrame(columns = ['SAVE_IDX', 'RNF_INDICATOR'], index = temp_cal_df.index)
    for date in temp_cal_df.index:
        date_idx = np.where(temp_cal_df.index == date)[0].item()

        if (date_idx < by_len) | (date_idx > temp_cal_df.shape[0] - by_len):
            continue
        before = temp_cal_df.iloc[date_idx-by_len : date_idx].copy()
        after = temp_cal_df.iloc[date_idx+1 : date_idx+by_len+1].copy()

        filter_1 = ((before['SLOPE_DIR'].sum() * after['SLOPE_DIR'].sum()) < 0)
        filter_2 = (abs(before['SLOPE_DIR'].sum())==by_len) & (abs(after['SLOPE_DIR'].sum())==by_len) 
        save_filter = filter_1 * filter_2       

        if before['SLOPE_DIR'].sum() > 0:
            rise_n_fall = 1
        elif before['SLOPE_DIR'].sum() < 0:
            rise_n_fall = -1

        if save_filter == 1:
            if len(local_extremum_df['SAVE_IDX']) == 0:
                local_extremum_df.loc[date,'SAVE_IDX'] = date_idx
                local_extremum_df.loc[date,'RNF_INDICATOR'] = rise_n_fall
            else:
                if local_extremum_df['SAVE_IDX'].iloc[-1]+1 == date_idx:
                    continue
                else:
                    local_extremum_df.loc[date,'SAVE_IDX'] = date_idx
                    local_extremum_df.loc[date,'RNF_INDICATOR'] = rise_n_fall

    # Make time variable
    local_extremum_df = local_extremum_df.dropna()

    save_date_lst = local_extremum_df.index.sort_values(ascending = False).tolist()

    cutoff = temp_cal_df['SMOOTH_GAM'].diff(shift).abs().quantile(cutoff_rt)
    remove_dates = []
    for save_date_idx in range(len(save_date_lst)):
        if (save_date_idx+1 == len(save_date_lst)) | (save_date_idx == 0) | (save_date_lst[save_date_idx] in remove_dates):
            continue
        save_date = save_date_lst[save_date_idx]
        be_1step_date = save_date_lst[save_date_idx-1]
        af_1step_date = save_date_lst[save_date_idx+1]

        if ((np.abs(temp_cal_df.loc[save_date]['SMOOTH_GAM'] - temp_cal_df.loc[be_1step_date]['SMOOTH_GAM']) < cutoff) 
            & (np.abs(temp_cal_df.loc[af_1step_date]['SMOOTH_GAM'] - temp_cal_df.loc[save_date]['SMOOTH_GAM']) < cutoff)) :
            remove_dates.append(save_date)

    # make recount_df
    recount_df =  local_extremum_df.loc[~local_extremum_df.index.isin(remove_dates)].copy()

    recount_df = recount_df.loc[recount_df[recount_df['SAVE_IDX'].diff(1) != 1].index]

    # make time_Df
    temp_cal_df['SLOPE_MEAN'] = temp_cal_df['SLOPE'].rolling(shift).mean().fillna(0)
    temp_cal_df = pd.merge(temp_cal_df, recount_df[['RNF_INDICATOR','SAVE_IDX']], how = 'left', left_index = True, right_index = True)
    temp_cal_df['DAYS'] = range(1, temp_cal_df.shape[0]+1)
    temp_cal_df['SAVE_IDX'] = temp_cal_df['SAVE_IDX'].fillna(method = 'ffill')
    temp_cal_df = temp_cal_df.fillna(0)
    temp_cal_df['TREND_TIME'] = temp_cal_df.groupby(['SAVE_IDX']).cumcount()

    # do RobustScaling
    scaler = RobustScaler()
    scaler_cols = ['SLOPE_MEAN', 'DAYS', 'TREND_TIME']
    for col in scaler_cols:
        temp_cal_df[col] = scaler.fit_transform(temp_cal_df[col].values.reshape(-1,1))
        
    
    return_var_lst = ['TREND_TIME', 'DAYS']
    return_df_scaled = temp_cal_df[return_var_lst].copy()
    
    del temp_cal_df
        
    return return_var_lst, return_df_scaled



def corr_quick(df):
    # 데이터프레임을 numpy 배열로 변환
    X = np.array(df)
    
    # 상관계수를 계산하기 위해 평균과 표준편차를 계산
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0, ddof=1)
    X = (X - means) / stds

    # 상관계수 행렬 계산
    corr_matrix = np.dot(X.T, X) / (X.shape[0] - 1)
    df_corr = pd.DataFrame(corr_matrix)
    df_corr.index = df.columns
    df_corr.columns = df.columns
    return df_corr



# Define a function to compute the statistic of interest
def compute_statistic(df_set, weights):
    rslt = np.dot(weights, df_set) / np.sum(weights)
    return rslt
    
def Bayesian_bootstrap (df_set, n_samples = 1000, ci = 0.99):
    bootstrap_samples = []
    for i in range(n_samples):
        np.random.seed(i)
        # Sample weights from the Dirichlet distribution
        weights = dirichlet(np.ones(len(df_set))).rvs()[0]
        # Generate a bootstrap sample using the weights
        bootstrap_sample = np.random.choice(df_set, size=len(df_set), replace=True, p=weights)
        # Compute the statistic of interest on the bootstrap sample
        bootstrap_statistic = compute_statistic(bootstrap_sample, weights)
        # Store the bootstrap statistic
        bootstrap_samples.append(bootstrap_statistic)

    # Compute the 95% credible interval
    credible_interval = np.percentile(bootstrap_samples, [(1-ci) * 50, (1+ci) * 50])
    bootstrap_mean = np.mean(bootstrap_samples)
    bootstrap_std = np.std(bootstrap_samples)
    
    return bootstrap_mean, bootstrap_std, credible_interval

def gaussian_replace(df,col, sigma_alpha = 3, n_samples = 500, replace_na = None, mean_period = None, apply_diff = True):
    temp_df = df[[col]].copy()
    temp_cal_df = df[[col]].copy()
    if mean_period != None :
        temp_cal_df = temp_df.iloc[:mean_period]
        
    if apply_diff:
        temp_df_diff = temp_df.diff(1).fillna(0)
        temp_cal_df_diff = temp_cal_df.diff(1).fillna(0)
        
        bt_mean,_,bt_interval = Bayesian_bootstrap(temp_cal_df_diff.values.reshape(-1), n_samples = n_samples)
        diff_std = np.std(temp_cal_df_diff.values)

        upper_threshold = max(bt_interval) + sigma_alpha*diff_std
        lower_threshold = min(bt_interval) - sigma_alpha*diff_std

        ## find index
        lower_index = temp_df_diff.iloc[np.where(temp_df_diff < lower_threshold)].index.tolist()
        upper_index = temp_df_diff.iloc[np.where(temp_df_diff > upper_threshold)].index.tolist()
        
    else:   
        bt_mean,_,bt_interval = Bayesian_bootstrap(temp_cal_df.values.reshape(-1), n_samples = n_samples)
        values_std = np.std(temp_cal_df.values)

        upper_threshold = max(bt_interval) + sigma_alpha*values_std
        lower_threshold = min(bt_interval) - sigma_alpha*values_std

        ## find index
        lower_index = temp_df.iloc[np.where(temp_df < lower_threshold)].index.tolist()
        upper_index = temp_df.iloc[np.where(temp_df > upper_threshold)].index.tolist()
        
    rslt_lst = lower_index + upper_index
    
    rslt_df = df[[col]].copy()
    rslt_df.loc[lower_index] = np.nan
    rslt_df.loc[upper_index] = np.nan        
    
    if replace_na:
        rslt_df = remove_missing_renew(rslt_df)
        
    return rslt_df


def get_gam_trend(df, selected_col, order = 3, n_splines = 25):
    if type(selected_col) == str:
        selected_col = [selected_col]
        
    rslt = pd.DataFrame(columns = sorted(selected_col), index = df.index.tolist())
    
    for col in rslt.columns:
        temp = df[[col]].copy()

        # Set x index
        temp_x = np.array([i for i in range(temp.shape[0])]).reshape(-1,1)

        # GAM Fit
        lam = np.logspace(-3, 3, 11)
        model = LinearGAM(pygam.s(0, spline_order = order, n_splines = n_splines))
        model.gridsearch(temp_x, temp.values.reshape(-1,1), lam=lam)
        
        gam_trend = model.predict(temp_x)
        rslt.loc[:,col] = gam_trend
    
    return rslt




def coef_variation_drop(df, today, ci = 0.05):
    temp = df.copy()
    be_1year = (pd.to_datetime(today) - relativedelta(years = 1) + BDay(0)).strftime('%Y-%m-%d')
    
    #cal coef_variation
    coef_variation_ut1y = temp.loc[:be_1year].std() / temp.loc[:be_1year].median().replace(0,1e-5)
    coef_variation_lt1y = temp.loc[be_1year:].iloc[1:].std() / temp.loc[be_1year:].iloc[1:].median().replace(0,1e-5)
    coef_variation = temp.std() / temp.median().replace(0,1e-5)
    
    # cal diff
    rmse_coef_variation = np.sqrt((coef_variation_ut1y - coef_variation_lt1y)**2)

    # cal bound
    lower_bound = coef_variation.quantile([ci/2, 1-ci/2]).values[0]
    upper_bound = coef_variation.quantile([ci/2, 1-ci/2]).values[1]
    
    # get cut
    rmse_cv_cut = set(rmse_coef_variation[rmse_coef_variation > rmse_coef_variation.quantile([1-ci]).item()].index.tolist())
    size_cv_cut = set(coef_variation[(coef_variation < lower_bound) | (coef_variation > upper_bound)].index.tolist())
    
    rslt_lst = sorted(rmse_cv_cut | size_cv_cut)
    rslt_df = df[sorted(x for x in temp.columns if x not in rslt_lst)].copy()
    
    return rslt_df, rslt_lst
