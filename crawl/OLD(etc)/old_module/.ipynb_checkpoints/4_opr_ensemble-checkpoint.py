#!/usr/bin/env python
# coding: utf-8


################################################################################################################################################################
#                                                                DEEPAR DAILY PREDICTION
# ###############################################################################################################################################################
import subprocess
def install(name):
    subprocess.call(['pip', 'install', name])
install('gluonts==0.11.4')
install('catboost==1.1.1')


################################################################################################################################################################
# # Packages 
import pandas as pd
from pandas import MultiIndex, Int16Dtype
import numpy as np
from tqdm import tqdm
from datetime import datetime
from datetime import date
from pandas.tseries.offsets import BDay
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import sys
import glob
import dlp

import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error as MSE
from sklearn.metrics import accuracy_score
from datetime import date, timedelta
import os
import catboost as cb

from crack_packages import DBOpenCrack
dbh = DBOpenCrack.DBOpenCrack(False)

path_target = dlp.dataset_paths['BULKDATA']+'/data/'

def make_quarter(date):
    if date.day <= 15 and date.month <= 9:
        return str(date.year) + '-' + '0' + str(date.month) + '_' + '1H'   
    elif date.day <= 15 and date.month >= 10:
        return str(date.year) + '-' + str(date.month) + '_' + '1H'
    elif date.day > 15 and date.month <= 9:
        return str(date.year) + '-' + '0' + str(date.month) + '_' + '2H'
    elif date.day > 15 and date.month >= 10:
        return str(date.year) + '-' + str(date.month) + '_' + '2H'

## Today 정보 가져오기
today = date.today().strftime('%Y-%m-%d')


def XGB_Reg(date):
    
    global final_data
    
    ################################ Data Setting ################################
    # 누적 잔차 평균
    final_data['INF_MEAN'] = final_data[:date].INF.mean()
    final_data['DAR_MEAN'] = final_data[:date].DAR.mean()

    final_data['INF_DIFF'] = final_data.INF - final_data.INF_MEAN
    final_data['DAR_DIFF'] = final_data.DAR - final_data.DAR_MEAN
    
    final_data = final_data[['INF', 'DAR', 'INF_DIFF', 'DAR_DIFF', 'Crack', 'order']]

    # Target 보정을 위한 Data Set Split
    X_train = final_data[:date - BDay(180)]
    y_train = final_data[:date - BDay(180)]

    X_val = final_data.dropna()[date - BDay(180):date - BDay(1)]
    y_val = final_data.dropna()[date - BDay(180):date - BDay(1)]

    X_test = final_data[date:]
    y_test = final_data[date:]

    # Target 보정
    min_value = min(X_test.order.unique())
    
    if date.day == 16 or date.day == 1: 

        X_val1 = X_val.query('order < @min_value-1')
        y_val1 = y_val.query('order < @min_value-1')

        X_val2 = X_val.query('order >= @min_value-1')
        y_val2 = y_val.query('order >= @min_value-1')
 
        dar_answer = pd.DataFrame({'Crack2':final_data[:date].groupby(level='TARGET_HALF_MONTH').mean().DAR})

        draft = pd.merge(X_val2.reset_index(), dar_answer, left_on='TARGET_HALF_MONTH', right_on='TARGET_HALF_MONTH')
        draft = draft.set_index(['PRED_DATE', 'TARGET_HALF_MONTH'])[['INF', 'DAR', 'INF_DIFF', 'DAR_DIFF', 'Crack2', 'order']]
        draft.columns = ['INF', 'DAR', 'INF_DIFF', 'DAR_DIFF', 'Crack', 'order']

        X_val2 = draft
        y_val2 = draft

        X_val = pd.concat([X_val1, X_val2], axis=0).sort_index()
        y_val = pd.concat([y_val1, y_val2], axis=0).sort_index()
    
    else:
        
        X_val1 = X_val.query('order < @min_value')
        y_val1 = y_val.query('order < @min_value')

        X_val2 = X_val.query('order >= @min_value')
        y_val2 = y_val.query('order >= @min_value')

        dar_answer = pd.DataFrame({'Crack2':final_data[:date].groupby(level='TARGET_HALF_MONTH').mean().DAR})

        draft = pd.merge(X_val2.reset_index(), dar_answer, left_on='TARGET_HALF_MONTH', right_on='TARGET_HALF_MONTH')
        draft = draft.set_index(['PRED_DATE', 'TARGET_HALF_MONTH'])[['INF', 'DAR', 'INF_DIFF', 'DAR_DIFF', 'Crack2', 'order']]
        draft.columns = ['INF', 'DAR', 'INF_DIFF', 'DAR_DIFF', 'Crack', 'order']

        X_val2 = draft
        y_val2 = draft

        X_val = pd.concat([X_val1, X_val2], axis=0).sort_index()
        y_val = pd.concat([y_val1, y_val2], axis=0).sort_index()
        
    # Train, Val, Test Split (Train 대신 Val 사용)
    X_train = X_train[:date - BDay(180)].iloc[:, :-2]
    y_train = y_train[:date - BDay(180)].iloc[:, -2]

    X_val = X_val.dropna()[date - BDay(180):date - BDay(1)].iloc[:, :-2]
    y_val = y_val.dropna()[date - BDay(180):date - BDay(1)].iloc[:, -2]
    
    X_test = X_test[date:].iloc[:, :-2] 
    y_test = X_test[date:].iloc[:, -2]
    #print(y_test)
    
    #train_dataset = cb.Pool(X_train, y_train)
    val_dataset = cb.Pool(X_val, y_val)
    ################################ Modeling ################################
    # Catboost
    model = cb.CatBoostRegressor(loss_function='RMSE', random_state=2022)
                                 
    grid = {'iterations': [150], #100, 150, 200
        'learning_rate': [0.1],
        'depth': [10],
        'l2_leaf_reg': [6],
        'min_data_in_leaf': [5],
        'border_count': [64]
        }            
                                 
    model.grid_search(grid, val_dataset)
    
    # Predict
    pred = model.predict(X_test)
    pred = pd.DataFrame({'pred':pred}, index = y_test.index).xs(date)
    
    # Feature Importance
    feature_importance = model.feature_importances_
    model_importance = pd.DataFrame(feature_importance, index=X_test.columns)
    
    return(pred, model_importance, X_val, y_val, X_test)

##########################################################################################################################
# # Signal Data 

## 1. Crack 
crack = dbh.select_from_target_crack()[['DATE', 'CRACK_VAL']]

if crack.query('DATE == @today').empty:
    Bdate_list = pd.bdate_range(start='2015-01-01', end = today).strftime('%Y-%m-%d')
    crack = crack.append(crack.iloc[-(len(Bdate_list)-crack.shape[0]):, :].copy())
    crack.DATE = Bdate_list
    crack.reset_index(drop=True, inplace=True)

crack.columns = ['DATE', 'Crack']
crack.DATE = pd.to_datetime(crack.DATE)

# Crack 반월 별 평균
crack_h = crack.copy()
crack_h['TARGET_HALF_MONTH'] = crack.DATE.apply(lambda x: make_quarter(x))
crack_h = crack_h.groupby(['TARGET_HALF_MONTH']).mean('Crack').reset_index()

## 2. Pred Data
data = dbh.select_from_crack_pred_daily()
data = data.drop_duplicates(['PRED_DATE', 'MDL_ID', 'MDL_NM', 'SET_VER', 'TYPE_NM', 'TARGET_PERIOD', 'TARGET_DATE', 'TARGET_HALF_M', 'PRED_TARGET_POINT'], keep='last')

inf = data.query('MDL_NM=="INF"')
dar = data.query('MDL_NM=="DAR"')

inf.columns = ['PRED_DATE', 'MDL_ID', 'MDL_NM', 'SET_VER', 'TYPE_NM', 'TARGET_PERIOD',
       'TARGET_DATE', 'TARGET_HALF_MONTH',
       'PRED_VAL', 'PRED_VAL_CONVERT', 'PRED_TARGET_POINT', 'UPDATE_DATE']
dar.columns = ['PRED_DATE', 'MDL_ID', 'MDL_NM', 'SET_VER', 'TYPE_NM', 'TARGET_PERIOD',
       'TARGET_DATE', 'TARGET_HALF_MONTH',
       'PRED_VAL', 'PRED_VAL_CONVERT', 'PRED_TARGET_POINT', 'UPDATE_DATE']

inf = inf.query('~ SET_VER.str.contains("standard") and TARGET_PERIOD  >= 1 and TARGET_PERIOD <= 6', engine='python')
dar = dar.query('~ SET_VER.str.contains("standard") and TARGET_PERIOD  >= 1 and TARGET_PERIOD <= 6', engine='python')

inf_columns = inf.columns.tolist()
inf_columns.remove('PRED_VAL_CONVERT')

dar_columns = dar.columns.tolist()
dar_columns.remove('PRED_VAL_CONVERT')

target_date_list = pd.bdate_range(start=today, end=(datetime.today() + BDay(70)).strftime('%Y-%m-%d'))
target = sorted(tuple(set([x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H' for x in target_date_list.strftime('%Y-%m-%d')])))[1:7]

if inf.query('PRED_DATE == @today').empty:
    add = inf.query('PRED_TARGET_POINT.str.contains("T10|T20|T30")', engine='python').iloc[-(len(target_date_list)):, :].copy()
    add.TARGET_DATE = target_date_list.astype('str')
    add.PRED_DATE = today
    add['TARGET_HALF_MONTH'] = add.TARGET_DATE.apply(lambda x: x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H')
    add = add.query('TARGET_HALF_MONTH in @target')
    inf = inf.append(add)
    
if dar.query('PRED_DATE == @today').empty:
    add = dar.query('PRED_TARGET_POINT.str.contains("T10|T20|T30")', engine='python').iloc[-len(target_date_list): , :].copy()
    add.TARGET_DATE = target_date_list.astype('str')
    add.PRED_DATE = today
    add['TARGET_HALF_MONTH'] = add.TARGET_DATE.apply(lambda x: x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H')
    add = add.query('TARGET_HALF_MONTH in @target')
    dar = dar.append(add)

inf_pred = inf.groupby(['PRED_DATE', 'TARGET_HALF_MONTH']).mean()['PRED_VAL_CONVERT']
dar_pred = dar.groupby(['PRED_DATE', 'TARGET_HALF_MONTH']).mean()['PRED_VAL_CONVERT']

inf_pred_tf = inf.query('PRED_TARGET_POINT.str.contains("T10|T20|T30")', engine='python').groupby(['PRED_DATE', 'TARGET_HALF_MONTH']).mean()['PRED_VAL_CONVERT']
dar_pred_tf = dar.query('PRED_TARGET_POINT.str.contains("T10|T20|T30")', engine='python').groupby(['PRED_DATE', 'TARGET_HALF_MONTH']).mean()['PRED_VAL_CONVERT']

pred = pd.merge(inf_pred, dar_pred, left_index=True, right_index=True)
pred.columns = ['INF', 'DAR']

pred.index = pred.index.set_levels([pd.to_datetime(pred.index.levels[0]), pred.index.levels[1]])

## Pred 빈 날짜 Check
def check_base_pred_empty(pred_str_date=today): # hardcoded params
    
    check_str_date = datetime.strftime((datetime.strptime(pred_str_date,'%Y-%m-%d')-BDay(20)),'%Y-%m-%d') # hardcoded params
    pred_end_date_t = datetime.strftime((datetime.strptime(pred_str_date,'%Y-%m-%d')),'%Y%m%d')
    check_str_date_t = datetime.strftime((datetime.strptime(check_str_date,'%Y-%m-%d')),'%Y%m%d')
    check_date_range = pd.date_range(check_str_date_t,pred_end_date_t, freq='B')
    check_date_range = [datetime.strftime(x,'%Y-%m-%d') for x in check_date_range]
    
    base_pred_rslt=dbh.select_from_crack_pred_ens_half_m()
    #print(base_pred_rslt)
    base_pred_rslt=base_pred_rslt[(base_pred_rslt['PRED_DATE']>=check_str_date)&
                                  (base_pred_rslt['PRED_DATE']<pred_str_date)]
    base_pred_rslt=base_pred_rslt.sort_values(by=['PRED_DATE','TARGET_HALF_M'])   
    
    pred_dt=list(base_pred_rslt['PRED_DATE'].drop_duplicates())
    empty_dt=list(set(check_date_range)-set(pred_dt))
    empty_dt.sort()
    
    return empty_dt

pred_date_list = check_base_pred_empty(today)

## Target 업데이트 날짜 Cheack
saved_target = dbh.select_from_target_crack() # DB에 저장되어 있는 크랙값(target) 호출

latest_file = sorted(glob.glob(f'{path_target}/CRACK/*/UPDATE/UPDATE_RPA_SHIP_D_*'))[-1] # 가격예측_원장에서 INT_DAILY 파일이 업데이트된 마지막 날짜 (여러개 파일 들여다보는 거로 수정해야 할 수도)

to_update_date = []
to_insert_date = []
# 업데이트 마지막 날짜와 실행 날짜가 일치할 경우 (담당자가 INT_DAILY 파일을 정시에 업데이트 한다는 가정)
if latest_file.split('/')[5][1:] == today:
    data = pd.read_csv(latest_file).sort_values(by='Date')
    latest_date_list = data.Date # 업데이트된 데이터의 날짜를 저장하여 (현재는 전체 날짜를 모두 저장, 일부분만 살펴보고 싶으면 인덱싱해야함)
    to_update_date = saved_target.DATE[saved_target.DATE.isin(latest_date_list)].to_list() # target DB 상 P-Key (DATE)와 비교하여 중복되는 날짜를 update 대상으로 지정
    to_insert_date = list(set(latest_date_list)-set(saved_target.DATE)) # DB에 없는 날짜의 경우, 신규 추가 record로 간주

pred_date_list = sorted(pred_date_list + to_update_date + to_insert_date)


## Crack PRED 데이터 저장 
pred2 = pred.reset_index()

org = pred2.query('PRED_DATE in @pred_date_list')[['PRED_DATE','TARGET_HALF_MONTH', 'INF', 'DAR']]
org.columns = ['DATE', 'TARGET_HALF_MONTH', 'INF_ORG', 'DAR_ORG']


################################################################################################################################
# # Conversion Point 

## 1. MACD 
crack['3MA'] = crack.Crack.rolling(3).mean()
crack['5MA'] = crack.Crack.rolling(5).mean()

crack['MACD'] = crack['3MA'] - crack['5MA']
crack['Signal'] = crack['MACD'].rolling(3).mean()
crack['Difference'] = crack['MACD'] - crack['Signal']

crack['CVR_Point_MACD'] = 0
for i in tqdm(range(1, crack.shape[0])):
    #print(i)
    if crack.Difference[i-1] < 0 and crack.Difference[i] > 0 :
        crack.CVR_Point_MACD[i] = 1
    elif crack.Difference[i-1] > 0 and crack.Difference[i] < 0 :
        crack.CVR_Point_MACD[i] = -1

crack['bound_5p'] = 0
crack['bound_95p'] = 0

for i in tqdm(range(crack.shape[0])):
    crack['bound_5p'][i] = crack.MACD[:i].quantile(q=0.05)
    crack['bound_95p'][i] = crack.MACD[:i].quantile(q=0.95) 

## 2. Momentum 
crack['3MT'] = 0
crack['5MT'] = 0

for i in tqdm(range(5, crack.shape[0])):
    if crack.Crack[i] - crack.Crack[i-3] > 0:
        crack['3MT'][i] = 1
    elif crack.Crack[i] - crack.Crack[i-3] < 0:    
        crack['3MT'][i] = -1
    
    if crack.Crack[i] - crack.Crack[i-5] > 0:
        crack['5MT'][i] = 1
    elif crack.Crack[i] - crack.Crack[i-5] < 0:
        crack['5MT'][i] = -1

crack['Sum_MT'] = crack['3MT'] + crack['5MT']

crack['CVR_Point_MT'] = 0
for i in tqdm(range(1, crack.shape[0])):
    #print(i)
    if crack.Sum_MT[i-1] < 0 and crack.Sum_MT[i] > 0 :
        crack.CVR_Point_MT[i] = 1
    elif crack.Sum_MT[i-1] > 0 and crack.Sum_MT[i] < 0 :
        crack.CVR_Point_MT[i] = -1

## 3. RSI 
crack['Change'] = crack.Crack.diff(1)

crack['Gain'] = 0
crack['Loss'] = 0

crack.Gain = crack.Change.apply(lambda x: x if x>=0 else 0)
crack.Loss = crack.Change.apply(lambda x: np.abs(x) if x<0 else 0)

crack['Avg_Gain'] = crack.Gain.rolling(15).mean()
crack['Avg_Loss'] = crack.Loss.rolling(15).mean()
crack['RS'] = crack.Avg_Gain/crack.Avg_Loss

crack['RSI'] = 0

for i in tqdm(range(crack.shape[0])):
    if crack.Avg_Loss[i] == 0:
        crack['RSI'][i] = 100
    else:
        crack['RSI'][i] = 100-(100/(1+crack.RS[i]))

crack['CVR_Point_RSI'] = 0
for i in tqdm(range(1, crack.shape[0])):
    #print(i)
    if crack.RSI[i] < 30 :
        crack.CVR_Point_RSI[i] = 1
    elif crack.RSI[i] > 70 :
        crack.CVR_Point_RSI[i] = -1

## 4. Conversion Point 집계 
crack['CVR_Points'] = 2*crack.CVR_Point_MACD + crack.CVR_Point_MT + crack.CVR_Point_RSI

crack_points = crack[['DATE', 'MACD', 'bound_5p', 'bound_95p', 'CVR_Points']]

pred.index = pred.index.set_levels([pd.to_datetime(pred.index.levels[0]), pred.index.levels[1]])
pred = pd.merge(pred.reset_index(), crack_points, how='left', left_on='PRED_DATE', right_on='DATE').drop(['DATE'], axis=1)
pred = pd.merge(pred, crack_h, how='left', left_on='TARGET_HALF_MONTH', right_on='TARGET_HALF_MONTH')

## Crack Siganl 데이터 저장 
crack_td = crack.query('DATE == @pred_date_list') 
crack_td.columns = ['DATE', 'CRACK_VAL', 'MA_3_VAL', 'MA_5_VAL', 
                 'MACD_VAL', 'SIGNAL_VAL', 'DIFF_VAL', 'CVR_P_MACD_VAL', 'BOUND_5P_VAL', 'BOUND_95P_VAL', 
                 'MT_3_VAL', 'MT_5_VAL', 'SUM_MT_VAL', 'CVR_P_MT_VAL', 
                 'CHANGE_VAL', 'GAIN_VAL', 'LOSS_VAL', 'AVG_GAIN_VAL', 'AVG_LOSS_VAL',
                'RS_VAL', 'RSI_VAL', 'CVR_P_RSI_VAL','CVR_P_VAL']

crack_td['CVR_P_VAL_DIREC'] = crack_td.CVR_P_VAL.apply(lambda x: -1 if x <= -2 else 1 if x >= 2 else 0)
crack_signal = crack_td.iloc[-1, :]
crack_signal['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
crack_signal = crack_signal.to_frame().T
crack_signal.CVR_P_MACD_VAL = crack_signal.CVR_P_MACD_VAL.astype('int')
crack_signal.CVR_P_RSI_VAL = crack_signal.CVR_P_RSI_VAL.astype('int')
crack_signal.CVR_P_VAL = crack_signal.CVR_P_VAL.astype('int')
crack_signal.CVR_P_VAL_DIREC = crack_signal.CVR_P_VAL_DIREC.astype('int')
crack_signal.DATE = crack_signal.DATE.astype('str')

## Siganl Data Insert
dbh.insert_into_real_crack_signal(crack_signal)

## 확인
dbh.select_from_real_crack_signal().tail()


##########################################################################################################################
# # ADJUSTMENT 
pred['points'] = 0

for i in range(pred.shape[0]):
    if pred.CVR_Points[i] >= 2 and (pred.MACD[i] - pred.bound_5p[i] < 0 or pred.MACD[i] - pred.bound_95p[i] > 0):
        pred.points[i] = 1
    elif pred.CVR_Points[i] <= -2 and (pred.MACD[i] - pred.bound_5p[i] < 0 or pred.MACD[i] - pred.bound_95p[i] > 0):
        pred.points[i] = -1
        
    
## 1. INF 
pred = pred.set_index(['PRED_DATE', 'TARGET_HALF_MONTH'])

final_INF = pred[['INF', 'points']]

# inf index datetime 형식으로 변경
inf_pred_tf.index = inf_pred_tf.index.set_levels([pd.to_datetime(inf_pred_tf.index.levels[0]), inf_pred_tf.index.levels[1]]) 

# 상승 추세 판단
pred_data_up = final_INF.query('points==1').unstack().index

for i in range(len(pred_data_up)):
    try:
        slope = inf_pred_tf.xs(pred_data_up[i])[:2].diff()[1]

        if slope < 0:
            for j in range(len(final_INF.xs(pred_data_up[i]))):
                final_INF.xs(pred_data_up[i]).points[j] = 0
    except:
        pass

# 하락 추세 판단
pred_data_dwn = final_INF.query('points==-1').unstack().index

for i in range(len(pred_data_dwn)):
    try:
        slope = inf_pred_tf.xs(pred_data_dwn[i])[:2].diff()[1]

        if slope > 0:
            for j in range(len(final_INF.xs(pred_data_dwn[i]))):
                final_INF.xs(pred_data_dwn[i]).points[j] = 0
    except:
        pass
            
# 상/하락 구간 (전환점) 표기
cv_points = final_INF.query('points==1 | points==-1').unstack().index

for point in cv_points:
    #print(point)
    try:
        start = point
        date_list = [start + BDay(x) for x in range(14)]

        for date in date_list:
            date = str(date.strftime('%Y-%m-%d'))
            for j in range(len(final_INF.xs(date))):
                final_INF.xs(date).points[j] = 1   
    except:
        pass
    
# 보정    
cv_dates = final_INF.query('points==1 | points==-1').unstack().index

for i in tqdm(range(len(cv_dates))):
    #print(cv_dates[i])
    try:
        slope = inf_pred_tf.xs(cv_dates[i])[:2].diff()[1]

        final_INF.xs(cv_dates[i])['INF'][:2] = inf_pred_tf.xs(cv_dates[i])[:2]

        for j in range(2, len(final_INF.xs(cv_dates[i])['INF'])):
            final_INF.xs(cv_dates[i])['INF'][j] =  final_INF.xs(cv_dates[i])['INF'][j-1] + slope
    except:
        pass

## 2. DAR 

final_DAR = pred[['DAR', 'points']]

# dar index datetime 형식으로 변경
dar_pred_tf.index = dar_pred_tf.index.set_levels([pd.to_datetime(dar_pred_tf.index.levels[0]), dar_pred_tf.index.levels[1]]) 


# 상승 추세 판단
pred_data_up = final_DAR.query('points==1').unstack().index

for i in range(len(pred_data_up)):
    try:
        slope = dar_pred_tf.xs(pred_data_up[i])[:2].diff()[1]

        if slope < 0:
            for j in range(len(final_DAR.xs(pred_data_up[i]))):
                final_DAR.xs(pred_data_up[i]).points[j] = 0
    except:
        pass
        

# 하락 추세 판단
pred_data_dwn = final_DAR.query('points==-1').unstack().index

for i in range(len(pred_data_dwn)):
    try:        
        slope = dar_pred_tf.xs(pred_data_dwn[i])[:2].diff()[1]

        if slope > 0:
            for j in range(len(final_DAR.xs(pred_data_dwn[i]))):
                final_DAR.xs(pred_data_dwn[i]).points[j] = 0
    except:
        pass
            
# 상/하락 구간 (전환점) 표기
cv_points = final_DAR.query('points==1 | points==-1').unstack().index

for point in cv_points:
    #print(point)
    try:
        start = point

        date_list = [start + BDay(x) for x in range(14)]

        for date in date_list:
            date = str(date.strftime('%Y-%m-%d'))
            for j in range(len(final_DAR.xs(date))):
                final_DAR.xs(date).points[j] = 1
    except:
        pass
    
# 보정    
cv_dates = final_DAR.query('points==1 | points==-1').unstack().index

for i in tqdm(range(len(cv_dates))):
    try:
        slope = dar_pred_tf.xs(cv_dates[i])[:2].diff()[1]
        #print(slope)

        final_DAR.xs(cv_dates[i])['DAR'][:2] = dar_pred_tf.xs(cv_dates[i])[:2]

        for j in range(2, len(final_DAR.xs(cv_dates[i])['DAR'])):
            final_DAR.xs(cv_dates[i])['DAR'][j] =  final_DAR.xs(cv_dates[i])['DAR'][j-1] + slope
    except:
        pass

preds = pd.merge(final_INF['INF'], final_DAR['DAR'], how='left', left_index=True, right_index=True)

final_data = pd.merge(preds, pred.Crack, left_index=True, right_index=True)
final_data = final_data.reset_index()
final_data.PRED_DATE = final_data.PRED_DATE.astype('str')
final_data['PRED_HALF_MONTH'] = [x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H' for x in final_data.PRED_DATE]

final_data2 = final_data.reset_index()
final_data2.PRED_DATE = pd.to_datetime(final_data2.PRED_DATE)

adj = adj= final_data2.query('PRED_DATE in @pred_date_list')[['TARGET_HALF_MONTH', 'INF', 'DAR']]
adj.columns = ['TARGET_HALF_MONTH', 'INF_ADJ', 'DAR_ADJ']

## Crack PRED 보정 데이터 저장 

final_data2 = final_data.reset_index()
final_data2.PRED_DATE = pd.to_datetime(final_data2.PRED_DATE)

adj = adj= final_data2.query('PRED_DATE in @pred_date_list')[['TARGET_HALF_MONTH', 'INF', 'DAR']]
adj.columns = ['TARGET_HALF_MONTH', 'INF_ADJ', 'DAR_AJD']
adj['DATE'] = org.DATE

org_adj = pd.merge(org, adj, left_on=['DATE', 'TARGET_HALF_MONTH'], right_on=['DATE', 'TARGET_HALF_MONTH'])

org_adj


##########################################################################################################################
# # Ensemble 

final_data = final_data.set_index(['PRED_DATE', 'TARGET_HALF_MONTH'])
pred_order = pd.DataFrame({'TARGET_HALF_MONTH':final_data.index.levels[1], 'order':range(len(final_data.index.levels[1]))})
final_data = pd.merge(final_data.reset_index(), pred_order, how='left', left_on='TARGET_HALF_MONTH', right_on='TARGET_HALF_MONTH')
final_data = final_data.set_index(['PRED_DATE', 'TARGET_HALF_MONTH'])
final_data.index = final_data.index.set_levels([pd.to_datetime(final_data.index.levels[0]), final_data.index.levels[1]]) 



preds = pd.DataFrame()
importances = pd.DataFrame()

## Ensemble
for date in pd.to_datetime(pred_date_list):
    try:
        print(date)

        pred = XGB_Reg(date)[0]
        model_importance = XGB_Reg(date)[1]

        preds = pd.concat([preds, pred], axis=0)
        importances = pd.concat([importances, model_importance], axis=1)
    
    except:
        pass


ens = pd.DataFrame({'TARGET_HALF_MONTH':preds.reset_index().TARGET_HALF_MONTH,
              'ENS_ADJ':preds.reset_index().pred})
ens = pd.concat([ens, org.DATE.reset_index()], axis=1)
ens.drop(labels='index', inplace=True, axis=1)

db_final = pd.merge(org_adj, ens, left_on=['DATE', 'TARGET_HALF_MONTH'], right_on=['DATE', 'TARGET_HALF_MONTH'])

## Crack PRED 데이터 저장 
db_final.columns = ['PRED_DATE', 'TARGET_HALF_M', 'INF_ORG_VAL', 'DAR_ORG_VAL', 'INF_ADJ_VAL','DAR_ADJ_VAL', 'ENS_ADJ_VAL']
db_final['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
db_final['PRED_DATE'] = pd.to_datetime(db_final['PRED_DATE'])
db_final['PRED_DATE'] = db_final['PRED_DATE'].apply(lambda x: x.strftime('%Y-%m-%d'))

## 최종 예측값 DB Insert
dbh.insert_into_crack_pred_ens_half_m(db_final)
## 확인
dbh.select_from_crack_pred_ens_half_m().tail(10)
