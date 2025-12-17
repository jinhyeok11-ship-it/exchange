#!/usr/bin/env python
# coding: utf-8
# %%


import pandas as pd
import numpy as np
import datetime as dtme
import matplotlib.pyplot as plt
import os
import dlp
import time
import glob
import statsmodels.tsa.stattools as smt
from scipy.stats import gaussian_kde
import warnings
warnings.filterwarnings(action='ignore')
from scipy import stats
from scipy.stats import dirichlet

from datetime import datetime as dt
from datetime import timedelta
from pandas.tseries.offsets import BDay
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from scipy.optimize import minimize
from math import *
from functools import reduce
from tqdm import tqdm



import sys
sys.path.append('./src/common')
import DBHelper_AC as dbh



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

def gaussian_replace(df_col, sigma_alpha = 3, replace_na = None, mean_period = None):
   
    temp_df = df_col.copy()
    temp_df_diff = temp_df.diff(1).fillna(0)
    
    if mean_period != None :
        temp_df = temp_df.iloc[mean_period:]
        temp_df_diff = temp_df.diff(1).fillna(0)
        
    bt_mean,_,bt_interval = Bayesian_bootstrap(temp_df_diff)
    diff_std = np.std(temp_df_diff)
   
    upper_threshold = max(bt_interval) + sigma_alpha*diff_std
    lower_threshold = min(bt_interval) - sigma_alpha*diff_std

    ## find index
    lower_index = temp_df_diff.loc[temp_df_diff < lower_threshold].index.tolist()
    upper_index = temp_df_diff.loc[temp_df_diff > upper_threshold].index.tolist()
    rslt_lst = lower_index + upper_index
    
    rslt_df = df_col.copy()
    
    rslt_df.loc[lower_index] = np.nan
    rslt_df.loc[upper_index] = np.nan        
    
    if replace_na:
        rslt_df = rslt_df.ffill()
        rslt_df = rslt_df.bfill()
        
    return rslt_df


def QM_serch_New(date_list_):
    
    if type(date_list_) != list:
        date_list_ = [date_list_]
        
    df_data_list = pd.DataFrame(date_list_, columns = ["date"])
    df_data_list["date"] = pd.to_datetime(df_data_list["date"])
    
    # make gubun
    df_data_list['Month'] = df_data_list["date"].dt.to_period("M")
    df_data_list['Quarter'] = df_data_list["date"].dt.to_period("Q")
    
    # cal start / end
    df_data_list['Mon_start'] = df_data_list['date'].apply(lambda x : x.replace(day = 1))
    df_data_list['Mon_end'] = (df_data_list['Mon_start'] + timedelta(days = 31)).apply(lambda x : x.replace(day = 1)) - BDay(1)
    
    
    df_data_list['Q_start'] = df_data_list['Quarter'].dt.to_timestamp()
    df_data_list['Q_end'] = df_data_list['Quarter'].dt.to_timestamp(freq = 'Q-DEC')

    # save start/end
    month_df = df_data_list.groupby("Month").agg({"Mon_start": "min"
                                                  ,"Mon_end": "max"}).reset_index()    
    
    quater_df = df_data_list.groupby("Quarter").agg({"Q_start": "min"
                                                     ,"Q_end": "max"}).reset_index()

    return month_df, quater_df


def get_Zscore_quantile(vector):
    mean = np.mean(vector)
    std = np.std(vector)
    z_score = (vector - mean) / std
    rank = z_score.argsort().argsort()
    length = len(vector)-1
    rslt = np.round(rank/length * 100, 1)
    return mean, std, z_score, rslt


def get_pctchg_mean(df, period):
    temp = df.copy()
    rslt_df = temp.diff(period) / abs(temp.rolling(period).mean().mean())
    return rslt_df



def get_density(input_col):
    try:
        temp = input_col.copy()
        kde = gaussian_kde(temp)
        x = np.linspace(temp.min(),temp.max(), 5000)
        density = kde(x)
        temp_dens = pd.DataFrame(x, density / np.sum(density)).reset_index()
        temp_dens.columns = ['PROB', 'Value']
        temp_dens = temp_dens.sort_values('Value')
        temp_dens['PROB_CUM'] = temp_dens['PROB'].cumsum()
        error_indicator = 0
    except:
        error_indicator = 1
        temp_dens = None
        
    return temp_dens, error_indicator


def threshold_gen(tmp_fnl, raw_lst, col_lst_one_s, col_lst_one_r, col_lst_two): 
    tmp_v1 = pd.DataFrame(columns=['Vars','T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10'])
    tmp_v2 = pd.DataFrame(columns=['Vars'] + ['T'+ str(i) + '_H' for i in range(10, -1, -1)] + ['T'+ str(i) + '_T' for i in range(11)])

    #10개 레벨 threshold 산출
    for raw_tmp in raw_lst:
        for col in raw_tmp.columns:
            
            dens_df, error_indicator = get_density(tmp_fnl[col])
            
            if error_indicator == 1:
                data = [col]
                replace_value = tmp_fnl[col].mean()
                if col in col_lst_one_s + col_lst_one_r :
                    indices = ['Vars', 'T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10']
                    replace_value_lst = [replace_value] * (len(indices) -1)
                    data = data + replace_value_lst
                    tmp_v1 = pd.concat([tmp_v1, pd.DataFrame(data, index=indices).T])

                elif col in col_lst_two :
                    indices = ['Vars'] + ['T'+ str(i) + '_H' for i in range(10, -1, -1)] + ['T'+ str(i) + '_T' for i in range(11)]
                    replace_value_lst = [replace_value] * (len(indices) -1)
                    data = data + replace_value_lst
                    tmp_v2 = pd.concat([tmp_v2, pd.DataFrame(data, index=indices).T])
            else:
                if col in col_lst_one_s :
                    prob_list = [0,0.2, 0.35, 0.5, 0.65, 0.75, 0.85, 0.9, 0.95, 0.99, 1]
                    ci = []
                    for Prob in prob_list:
                        idx = np.where(((dens_df['PROB_CUM'] - Prob)**2) == ((dens_df['PROB_CUM'] - Prob)**2).min())
                        ci.append(dens_df.iloc[idx].Value.values[0])

                    l0 = -1*np.inf
                    l1 = ci[1]
                    l2 = ci[2]
                    l3 = ci[3]
                    l4 = ci[4]
                    l5 = ci[5]
                    l6 = ci[6]
                    l7 = ci[7]
                    l8 = ci[8]
                    l9 = ci[9]
                    l10 = np.inf

                    data = [col, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10] 
                    indices = ['Vars', 'T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10']
                    tmp_v1 = pd.concat([tmp_v1, pd.DataFrame(data, index=indices).T])
                elif col in col_lst_one_r :
                    prob_list = [0, 0.01, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1]
                    ci = []
                    for Prob in prob_list:
                        idx = np.where(((dens_df['PROB_CUM'] - Prob)**2) == ((dens_df['PROB_CUM'] - Prob)**2).min())
                        ci.append(dens_df.iloc[idx].Value.values[0])              

                    l10 = -1*np.inf
                    l9 = ci[1]
                    l8 = ci[2]
                    l7 = ci[3]
                    l6 = ci[4]
                    l5 = ci[5]
                    l4 = ci[6]
                    l3 = ci[7]
                    l2 = ci[8]
                    l1 = ci[9]
                    l0 = np.inf

                    data = [col, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10] 
                    indices = ['Vars', 'T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10']
                    tmp_v1 = pd.concat([tmp_v1, pd.DataFrame(data, index=indices).T])
                elif col in col_lst_two :
                    prob_list = [0,0.005,0.025,0.05,0.075,0.01235,0.175,0.25,0.325,0.4,0.5,0.6,0.675,0.75,0.825,0.875,0.925,0.95,0.975,0.995,1]
                    ci = []
                    for Prob in prob_list:
                        idx = np.where(((dens_df['PROB_CUM'] - Prob)**2) == ((dens_df['PROB_CUM'] - Prob)**2).min())
                        ci.append(dens_df.iloc[idx].Value.values[0])    

                    l0_H = ci[10] 
                    l1_H = ci[11] 
                    l2_H = ci[12] 
                    l3_H = ci[13] 
                    l4_H = ci[14] 
                    l5_H = ci[15] 
                    l6_H = ci[16] 
                    l7_H = ci[17] 
                    l8_H = ci[18] 
                    l9_H = ci[19]
                    l10_H = np.inf


                    l10_T = -1*np.inf
                    l9_T = ci[1] 
                    l8_T = ci[2] 
                    l7_T = ci[3] 
                    l6_T = ci[4] 
                    l5_T = ci[5] 
                    l4_T = ci[6] 
                    l3_T = ci[7] 
                    l2_T = ci[8] 
                    l1_T = ci[9] 
                    l0_T = ci[10] 

                    data = [col, l10_H, l9_H, l8_H, l7_H, l6_H, l5_H, l4_H, l3_H, l2_H, l1_H, l0_H, l0_T, l1_T, l2_T, l3_T, l4_T, l5_T, l6_T, l7_T, l8_T, l9_T, l10_T]    
                    indices = ['Vars'] + ['T'+ str(i) + '_H' for i in range(10, -1, -1)] + ['T'+ str(i) + '_T' for i in range(11)]
                    tmp_v2 = pd.concat([tmp_v2, pd.DataFrame(data, index=indices).T])

    tmp_v1 = tmp_v1.set_index('Vars')
    tmp_v2 = tmp_v2.set_index('Vars')
    
    return tmp_v1, tmp_v2

def lv_gen(raw_lst, tmp_v1, tmp_v2, col_lst_one_s, col_lst_one_r, col_lst_two):
    # raw_lst는 반드시 raw가 element인 list 형태로 인풋해야 함
    # tmp_v1는 단방향 threshold df, tmp_v2는 양방향 threshold df여야 함
    # col_lst_one_s는 단방향, 낮을수록 리스크가 커지는 element 모음 list
    # col_lst_one_r은 단방향, 높을수록 리스크가 커지는 element 모음 list
    # col_lst_two는 양방향, 낮거나 높을수록 리스크가 커지는 element 모음 list
    
    oneway_pass_lst = tmp_v1.iloc[np.where(tmp_v1.max(axis =1) != np.inf)[0]].index.tolist()
    twoway_pass_lst = tmp_v2.iloc[np.where(tmp_v2.max(axis =1) != np.inf)[0]].index.tolist()
    
    df_list = []
    for raw_tmp in raw_lst: 
        for e in raw_tmp.columns: # raw내 col에 대해서
            if e in oneway_pass_lst + twoway_pass_lst:
                continue
            a = raw_tmp[e].reset_index()
            if e in col_lst_one_s : 
                vlst = []
                for v in a[e].values :
                    h = 10 # 기본 리스크: 10
                    for i in range(9):
                        if tmp_v1.loc[e, 'T' + str(i)] <= v < tmp_v1.loc[e, 'T' + str(i+1)]: h = i+1 
                        # e.g. T0 <= v < T1 : v의 레벨은 1 (threshold와 일치할 경우 더 높은 레벨 부여)
                    vlst.append(h)
                a[e] = vlst #value를 리스크로 replace
            elif e in col_lst_one_r :
                vlst = []
                for v in a[e].values:
                    h = 10
                    for i in range(9):
                        if tmp_v1.loc[e, 'T' + str(9-i)] < v <= tmp_v1.loc[e, 'T' + str(8-i)]: h = 9-i 
                        # e.g. T9 < v <= T8 : v의 레벨은 9 (threshold와 일치할 경우 더 높은 레벨 부여)
                        # 방향이 반대인 이유는 T뒤의 숫자가 커질수록 리스크가 높아지고, 리스크가 높아질수록 value가 작아지므로
                    vlst.append(h)
                a[e] = vlst
            elif e in col_lst_two:
                vlst = []       
                for v in a[e].values:
                    h = 10
                    if (tmp_v2.loc[e, 'T10_T'] <= v <= tmp_v2.loc[e, 'T9_T']) : h = -10 
                    for i in range(9):
                        if (tmp_v2.loc[e, 'T'+str(9-i)+'_H'] > v >= tmp_v2.loc[e, 'T'+str(8-i)+'_H']) : h = 9-i
                        elif (tmp_v2.loc[e, 'T'+str(9-i)+'_T']< v <= tmp_v2.loc[e, 'T'+str(8-i)+'_T']): h = i-9
                    vlst.append(h)
                a[e] = vlst
            a.set_index('DATE', inplace=True)
            df_list.append(a)

        # Merge
        raw_tmp_ = df_list[0]
        for i in range(len(df_list)-1): 
                raw_tmp_ = pd.merge(left = raw_tmp_, right = df_list[i+1], left_index = True, right_index = True)
                
        for col in oneway_pass_lst:
            raw_tmp_[col] = 5
        for col in twoway_pass_lst:
            raw_tmp_[col] = 0
            
    return raw_tmp_





#디렉토리 생성 모듈
def check_empty_dates(table_name, run_date, target_db = 0, check_length = 20): #input = str, str, int, int
    # run_date를 기준으로 과거 20일 ~ 오늘 동안 입력한 target_db, table의 VIEW_DATE 체크
    # db에 쌓여있지 않은 view_date 리스크 형태로 리턴
    before_month =  (pd.to_datetime(run_date) - BDay(check_length)).strftime('%Y-%m-%d')
    view_rslt = dbh.select_data(table_name, target_db,'VIEW_DATE',DATE_START =before_month, DATE_END = run_date)
    view_dates = pd.date_range(end = run_date, periods = check_length, freq = 'b').strftime('%Y-%m-%d')
    if (type(view_rslt) != pd.DataFrame) or (len(view_rslt) == 0):
        empty_dates = view_dates
    else:
        db_view_dates = sorted(list(set(view_rslt.VIEW_DATE)))
        empty_dates = [p for p in view_dates if p not in db_view_dates]
    return empty_dates

#전처리 모듈
def DATE_name_chg(df): #input: df
    # df 내 Date가 index가 아닌 column에 있어야 함
    # Date나 Date.1 column name을 DATE로 바꿔줌
    if any('Date' in x for x in df.columns) & any('Date.1' in x for x in df.columns):
        df = df.drop(['Date'], axis = 1).rename(columns = {'Date.1' : 'DATE'})
    elif any('Date' in x for x in df.columns):
        df = df.rename(columns = {'Date' : 'DATE'})
    return df 

def remove_missing(df): #input: df
    # df 내 DATE가 index가 아닌 column에 있어야 함
    # cubic interpolation 후 bfill & ffill
    df = df.sort_values(by = ['DATE'])
    df = df.interpolate(method = 'cubic')
    df = df.bfill()
    df = df.ffill()
    return df

def biz(df): #input: df
    # df 내 DATE가 index가 아닌 column에 있어야 함
    # df 내 DATE 중 biz date만 남겨줌
    Bday_lst = []
    if df.DATE.dtypes == 'O' : df.DATE = pd.to_datetime(df.DATE)
    for i in range(len(df)):
        Bday_lst.append(BDay().onOffset(df.DATE[i]))
    df.DATE = df.DATE.loc[Bday_lst]
    df = df.dropna(subset = ['DATE']).reset_index(drop = True)
    df.DATE = df.DATE.astype(str)
    return df

def check_quarter_start(empty_date): #input: str
    # empty_date가 분기의 시작 BDay인지 확인해줌
    this_month = pd.to_datetime(empty_date).month
    prev_month = (pd.to_datetime(empty_date) - BDay(1)).month
    return_obj = False
    
    if (this_month == 1) & (prev_month == 12) : return_obj = True
    elif (this_month - 1 == prev_month) & ((this_month == 4)|(this_month == 7)|(this_month == 10)): return_obj = True
        
    return return_obj
    

def remove_dot(df): #input: df
    # '.'을 nan으로 바꿔줌 
    df = df.replace('.', np.nan)
    return df

def remove_inf(df): #input: df
    # inf,-inf을 nan으로 없애고 interpolate, bfill, ffill하여 nan을 채워줌
    print('no of inf, -inf values: ' + str(df.isin([np.inf, -np.inf]).sum().sum())) # inf, -inf 개수 프린트 
    df_ = df.reset_index()
    df_ = df_.replace(np.inf, np.nan).replace(-np.inf, np.nan)
    df_ = df_.interpolate(method = 'cubic')
    df_ = df_.bfill()
    df_ = df_.ffill()
    df_ = df_.set_index('DATE')
    print('no of inf, -inf values after removal: ' + str(df_.isin([np.inf, -np.inf]).sum().sum()))
    # 함수 적용 후 inf, -inf 개수 프린트 > 0이어야 함
    return df_

def chg2float(df): #input: df
    # object인 col을 float로 바꿔줌
    for col in df.columns.tolist()[1:]:
            if df[col].dtypes == 'O': df[col] = df[col].astype(float) 
    return df

def colnmchg(df): #input: df
    # col name 중 close와 value suffix가 붙어있을 경우 
    df.columns = df.columns.str.replace('_CLOSE', '')
    df.columns = df.columns.str.replace('_VALUE', '')
    return df

def preprocess_(df): #input: df
    df = remove_dot(df)
    df = chg2float(df)
    df = remove_missing(df)
    df = biz(df)
    return df




#파생변수 생성 모듈
def get_MA(close_prc, ma_span = 5):
    MA = close_prc.rolling(ma_span).mean()
    return MA

def bday_conv(date): #input: datetime
    if BDay().onOffset(date) : date_ = date #만약 input date가 BDay라면 그대로 return
    else:  date_ = date + BDay(1) #input date가 BDay가 아니라면 가장 가까운 미래 BDay를
    date_ = dt.strftime(date_, format = "%Y-%m-%d") #str 형태로 return
    return date_  

def get_DoD(df): #input: df
    df_ = df.copy().sort_index()
    df_ = df_.pct_change(periods=1) #1일 변화율
    df_ = df_.bfill()
    df_.columns = df_.columns + '_변화율'
#     if df_.isnull().sum().sum() != 0 : print('nullexist')
    return df_

def get_2WoW(df): #input: df
    df_ = df.copy().sort_index()
    df_ = df_.pct_change(periods=10) #2주 변화율
    df_ = df_.bfill()
    df_.columns = df_.columns + '_WoW변화율'
#     if df_.isnull().sum().sum() != 0 : print('nullexist')
    return df_

def get_MoM(df): #input: df
    df_ = df.copy().sort_index()
    df_ = df_.pct_change(periods=20) #1달 변화율
    df_ = df_.bfill()
    df_.columns = df_.columns + '_MoM변화율'
#     if df_.isnull().sum().sum() != 0 : print('nullexist')
    return df_

def get_2MoM(df):
    df_ = df.copy().sort_index()
    df_ = df_.pct_change(periods=40) #2달 변화율
    df_ = df_.bfill()
    df_.columns = df_.columns + '_2MoM변화율'
#     if df_.isnull().sum().sum() != 0 : print('nullexistserror')
    return df_

def get_pctchg(df): #모든 변화율 산출하여 concat
    raw41 = get_DoD(df)
    raw42 = get_2WoW(df)
    raw43 = get_MoM(df)
    raw44 = get_2MoM(df)

    raw4p = pd.concat([raw41, raw42, raw43, raw44], axis = 1)
    return raw4p


#LV 생성 모듈
def buffer_gen(st_date, raw_lst, yr = 5, a = 0.05, b = 0.05):
    # raw_lst는 반드시 raw가 element인 list 형태로 인풋해야 함 (이때 raw의 index가 같아야 함)
    # TBD(TUNINGPT) : 5년 단위 산출, 해당 buffer param a, b는 현업과 논의 완료 > 추후 Tuning point
    
    tmp_fnl = pd.DataFrame()    
    
    end_date = pd.to_datetime(st_date) + pd.offsets.DateOffset(years = yr) - pd.offsets.DateOffset(days = 1)
    end_date = end_date.strftime("%Y-%m-%d")
    
    for df in raw_lst:
        for col in df.columns:
                
            df_ = df[[col]][(df.index >= st_date) & (df.index <= end_date)].sort_values(by = col).reset_index(drop = True)

            min_buffer = df_[col].min()*(1-a) #최솟값의 95%
            max_buffer = df_[col].max()*(1+2*a) #최댓값의 110%

            index_len_1 = round(len(df_)*b) #전체 길이의 5%
            index_len_2 = round(len(df_)*2*b) #전체 길이의 10%

            lower = pd.DataFrame(index = range(index_len_1), columns = [col])
            upper = pd.DataFrame(index = range(index_len_2), columns = [col])

            lower.loc[0] = min_buffer
            upper.loc[index_len_2] = max_buffer

            tmp = pd.concat([lower, df_, upper]).reset_index(drop = True)
            tmp = tmp.astype(float)
            tmp = tmp[[col]].interpolate(method = 'linear') #최솟값의 95% ~ 최솟값 & 최댓값 ~ 최댓값 110%: linear interpolation
            tmp_fnl[col] = tmp[col] #모든 컬럼에 대해 Buffer가 있는 tmp_fnl return
    
    return tmp_fnl

    



#가중 모듈
def single_wgt(org_lv, wgt_lv, thld = 5): 
    #가중치가 하나일 때 가중하는 방법
    
    if org_lv >= 0 : sign = 1 #org_lv의 sign을 따름
    else : sign = -1
    
    if abs(wgt_lv) > thld: fnl_lv = sign * (abs(org_lv) + abs(wgt_lv/2)) #가중치의 절댓값이 thld 초과일 때 
    else : fnl_lv = org_lv
    
    return fnl_lv

def double_wgt(org_lv, base_wgt_lv, extra_wgt_lv, thlda = 5, thldb = 6):
    #가중치가 둘일 때 가중하는 방법
    
    if org_lv >= 0 : sign = 1 #org_lv의 sign을 따름
    else : sign = -1
        
    if ((abs(base_wgt_lv) > thlda) & (abs(extra_wgt_lv) > thldb)): #두 가중치의 절댓값 모두 thld 초과일 때
        fnl_lv = sign * (abs(org_lv) + abs(base_wgt_lv/4) + abs(extra_wgt_lv/4))
        
    elif (abs(base_wgt_lv) > thlda): #두 가중치 중 하나의 가중치의 절댓값만 thld 초과일 때
        fnl_lv = sign * (abs(org_lv) + abs(base_wgt_lv/4))
    
    elif (abs(extra_wgt_lv) > thldb): #두 가중치 중 하나의 가중치의 절댓값만 thld 초과일 때
        fnl_lv = sign * (abs(org_lv) + abs(extra_wgt_lv/4))
        
    else: 
        fnl_lv = org_lv
    
    return fnl_lv

# 시각화 모듈
def gen_update_dt_max(df, pivot): #pivot은 list 형태로 넣어야 함
    df_ = df.sort_values(by = 'UPDATE_DATE', ascending = True) #Update Date 기준으로 가장 최근 row가 밑으로 내려가게
    df_ = df_.drop_duplicates(subset = pivot, keep = 'last') #pivot이 같은 컬럼 중 가장 최근 row만 남기기
    return df_

print('Modules Loaded')

