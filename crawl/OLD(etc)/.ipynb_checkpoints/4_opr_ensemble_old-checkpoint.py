#!/usr/bin/env python
# coding: utf-8


################################################################################################################################################################
#                                                                ENSEMBLE MODEL
################################################################################################################################################################
import subprocess
def install(name):
    subprocess.call(['pip', 'install', name])
install('gluonts==0.11.4')
install('catboost==1.1.1')


################################################################################################################################################################
''' Packages '''	

# 기본 Packages
import pandas as pd
from pandas.tseries.offsets import BDay
from pandas import MultiIndex, Int16Dtype
import numpy as np
from tqdm import tqdm
from datetime import datetime
from datetime import date
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# System path 지정
import sys
import glob
import dlp

# DB 함수
from crack_packages import DBHelper
from crack_packages import DBOpenCrack
dbh = DBOpenCrack.DBOpenCrack(True, 'RECENT')

path_target = dlp.dataset_paths['BULKDATA']+'/data/' # 가격예측_원장 - target 값 적재 DB

################################################################################################################################################################
''' Function ''' 

def make_quarter(date):
    if date.day <= 15 and date.month <= 9:
        return str(date.year) + '-' + '0' + str(date.month) + '_' + '1H'   
    elif date.day <= 15 and date.month >= 10:
        return str(date.year) + '-' + str(date.month) + '_' + '1H'
    elif date.day > 15 and date.month <= 9:
        return str(date.year) + '-' + '0' + str(date.month) + '_' + '2H'
    elif date.day > 15 and date.month >= 10:
        return str(date.year) + '-' + str(date.month) + '_' + '2H'



################################################################################################################################################################
''' Data Import  ''' 

# Today's Date
today = date.today().strftime('%Y-%m-%d')
bday_list = pd.bdate_range(start=datetime.today() - BDay(20), end=today).strftime('%Y-%m-%d').tolist()

if today in bday_list:
    ############################################################# 1. Crack #############################################################

    crack = dbh.select_from_target_crack()[['DATE', 'CRACK_VAL']] # Crack 실제값 데이터 

    # Crack이 오늘 업데이트 되지 않았을 시 보정 
    '''if crack.query('DATE == @today').empty:
        Bdate_list = pd.bdate_range(start='2015-01-01', end = today).strftime('%Y-%m-%d')
        crack = crack.append(crack.iloc[-(len(Bdate_list)-crack.shape[0]):, :].copy()) # 업데이트가 안 된 만큼 그 전 데이터로 생성 
        crack.DATE = Bdate_list
        crack.reset_index(drop=True, inplace=True)''' # 이전 버전
    
    df_bdate = pd.DataFrame(pd.bdate_range(start='2015-01-01', end = today).strftime('%Y-%m-%d'), columns=['DATE'])
    crack = pd.merge(df_bdate, crack, on='DATE', how='left').fillna(method='ffill')

    crack.columns = ['DATE', 'Crack']
    crack.DATE = pd.to_datetime(crack.DATE)

    # Crack 반월 별 평균
    crack_h = crack.copy()
    crack_h['TARGET_HALF_MONTH'] = crack.DATE.apply(lambda x: make_quarter(x))
    crack_h = crack_h.groupby(['TARGET_HALF_MONTH']).mean('Crack').reset_index()

    ############################################################# 2. Pred Data #########################################################

    data = dbh.select_from_crack_pred_daily() # 예측값 데이터
    data = data.drop_duplicates(['PRED_DATE', 'MDL_ID', 'MDL_NM', 'SET_VER', 'TYPE_NM', 'TARGET_PERIOD', 'TARGET_DATE', 'TARGET_HALF_M', 'PRED_TARGET_POINT'], keep='last') # 중복 제거 

    inf = data.query('MDL_NM=="INF"') # INF 예측값 데이터 
    dar = data.query('MDL_NM=="DAR"') # DAR 예측값 데이터 

    inf.columns = ['PRED_DATE', 'MDL_ID', 'MDL_NM', 'SET_VER', 'TYPE_NM', 'TARGET_PERIOD',
           'TARGET_DATE', 'TARGET_HALF_MONTH',
           'PRED_VAL', 'PRED_VAL_CONVERT', 'PRED_TARGET_POINT', 'UPDATE_DATE']
    dar.columns = ['PRED_DATE', 'MDL_ID', 'MDL_NM', 'SET_VER', 'TYPE_NM', 'TARGET_PERIOD',
           'TARGET_DATE', 'TARGET_HALF_MONTH',
           'PRED_VAL', 'PRED_VAL_CONVERT', 'PRED_TARGET_POINT', 'UPDATE_DATE']

    inf = inf.query('TARGET_PERIOD  >= 1 and TARGET_PERIOD <= 6', engine='python') # use y_n이 1과 6 사이에 있는 것만 사용 
    dar = dar.query('TARGET_PERIOD  >= 1 and TARGET_PERIOD <= 6', engine='python') # use y_n이 1과 6 사이에 있는 것만 사용 


    # INF/DAR이 해당 예측일에 예측값이 없을 경우 
    target_date_list = pd.bdate_range(start=today, end=(datetime.today() + BDay(70)).strftime('%Y-%m-%d')) # 오늘까지의 date list
    target = sorted(tuple(set([x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H' for x in target_date_list.strftime('%Y-%m-%d')])))[1:7]  # 오늘까지의 반월 date list

    # 해당 예측일에 예측값이 없을 경우 T10, 20, 30을 이용하여 보정 
    pred_date_list = pd.bdate_range(start=datetime.today() - BDay(20), end=datetime.today()).strftime('%Y-%m-%d').tolist()

    for pred_date in pred_date_list:
        if inf.query('PRED_DATE == @pred_date').empty: 
            add = inf.query('PRED_TARGET_POINT.str.contains("T10|T20|T30")', engine='python').iloc[-(len(target_date_list)):, :].copy() # T10 ~ 30까지의 예측값 (최신 70일)
            add.TARGET_DATE = target_date_list.astype('str') # Target Date 생성
            add.PRED_DATE = pred_date # Pred Date 오늘로 지정 
            add['TARGET_HALF_MONTH'] = add.TARGET_DATE.apply(lambda x: x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H') # Target Date 기준 반월 생성
            add = add.query('TARGET_HALF_MONTH in @target') # 최근 6개 반월에 대해서만 필터링 
            inf = inf.append(add)

        if dar.query('PRED_DATE == @pred_date').empty:
            add = dar.query('PRED_TARGET_POINT.str.contains("T10|T20|T30")', engine='python').iloc[-len(target_date_list): , :].copy() # T10 ~ 30까지의 예측값 (최신 70일)
            add.TARGET_DATE = target_date_list.astype('str') # Target Date 생성
            add.PRED_DATE = pred_date
            add['TARGET_HALF_MONTH'] = add.TARGET_DATE.apply(lambda x: x[:7]+'_'+'2H' if x[-2:]> '15' else x[:7]+'_'+'1H') # Target Date 기준 반월 생성
            add = add.query('TARGET_HALF_MONTH in @target') # 최근 6개 반월에 대해서만 필터링 
            dar = dar.append(add)

    inf_pred = inf.groupby(['PRED_DATE', 'TARGET_HALF_MONTH']).mean()['PRED_VAL_CONVERT'] # Pred Date, Target half month에 대해서 평균 
    dar_pred = dar.groupby(['PRED_DATE', 'TARGET_HALF_MONTH']).mean()['PRED_VAL_CONVERT'] # Pred Date, Target half month에 대해서 평균 

    # 보정을 위해 T10 ~ 30에 대해서 따로 생성 
    inf_pred_tf = inf.query('PRED_TARGET_POINT.str.contains("T10|T20|T30")', engine='python').groupby(['PRED_DATE', 'TARGET_HALF_MONTH']).mean()['PRED_VAL_CONVERT'] 
    dar_pred_tf = dar.query('PRED_TARGET_POINT.str.contains("T10|T20|T30")', engine='python').groupby(['PRED_DATE', 'TARGET_HALF_MONTH']).mean()['PRED_VAL_CONVERT']

    # INF, DAR Merge
    pred = pd.merge(inf_pred, dar_pred, left_index=True, right_index=True)
    pred.columns = ['INF', 'DAR']

    pred.index = pred.index.set_levels([pd.to_datetime(pred.index.levels[0]), pred.index.levels[1]])


    ################################################################################################################################################################
    ''' 예측일 날짜 기반 예측일 리스트 생성 '''

    # Pred 빈 날짜 Check
    def check_base_pred_empty(pred_str_date=today): 

        check_str_date = datetime.strftime((datetime.strptime(pred_str_date,'%Y-%m-%d')-BDay(20)),'%Y-%m-%d') 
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

    # Target 업데이트 날짜 Cheack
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

    pred_date_list = sorted(pred_date_list + to_update_date + to_insert_date) # 예측값 빈 날짜 + 타겟 업데이트 날짜 + 추가 타겟 업데이트 날짜 
    
    
    ################################################################################################################################################################
    ''' Signal Data  ''' 
 
    ## Crack PRED 데이터 저장 
    pred2 = pred.reset_index()

    org = pred2.query('PRED_DATE in @pred_date_list')[['PRED_DATE','TARGET_HALF_MONTH', 'INF', 'DAR']] # 보정 전 original 예측값 저장 
    org.columns = ['DATE', 'TARGET_HALF_MONTH', 'INF_ORG', 'DAR_ORG']


    ################################################################################################################################
    ''' Conversion Point '''

    ####################################################### 1. MACD ################################################################
    
    crack['3MA'] = crack.Crack.rolling(3).mean() # 3MACD
    crack['5MA'] = crack.Crack.rolling(5).mean() # 5MACD

    crack['MACD'] = crack['3MA'] - crack['5MA'] # 3-5 MACD
    crack['Signal'] = crack['MACD'].rolling(3).mean() # Signal
    crack['Difference'] = crack['MACD'] - crack['Signal'] # Difference

    crack['CVR_Point_MACD'] = 0 # Conversion Point
    for i in tqdm(range(1, crack.shape[0])):
        #print(i)
        if crack.Difference[i-1] < 0 and crack.Difference[i] > 0 :
            crack.CVR_Point_MACD[i] = 1
        elif crack.Difference[i-1] > 0 and crack.Difference[i] < 0 :
            crack.CVR_Point_MACD[i] = -1

    crack['bound_5p'] = 0
    crack['bound_95p'] = 0

    for i in tqdm(range(crack.shape[0])): # 95% Bound 생성 
        crack['bound_5p'][i] = crack.MACD[:i].quantile(q=0.05)
        crack['bound_95p'][i] = crack.MACD[:i].quantile(q=0.95) 

    ##################################################### 2. Momentum ###############################################################
    
    crack['3MT'] = 0
    crack['5MT'] = 0

    # 3, 5 Momentum 생성 
    for i in tqdm(range(5, crack.shape[0])):
        if crack.Crack[i] - crack.Crack[i-3] > 0:
            crack['3MT'][i] = 1 
        elif crack.Crack[i] - crack.Crack[i-3] < 0:    
            crack['3MT'][i] = -1

        if crack.Crack[i] - crack.Crack[i-5] > 0:
            crack['5MT'][i] = 1
        elif crack.Crack[i] - crack.Crack[i-5] < 0:
            crack['5MT'][i] = -1

    # 3, 5 Momentum Sum
    crack['Sum_MT'] = crack['3MT'] + crack['5MT']

    # Momentum Conversion Point
    crack['CVR_Point_MT'] = 0
    for i in tqdm(range(1, crack.shape[0])): 
        #print(i)
        if crack.Sum_MT[i-1] < 0 and crack.Sum_MT[i] > 0 : # Momentum의 합산의 부호가 바뀔 때 시그널 
            crack.CVR_Point_MT[i] = 1
        elif crack.Sum_MT[i-1] > 0 and crack.Sum_MT[i] < 0 :
            crack.CVR_Point_MT[i] = -1

    ####################################################### 3. RSI ##################################################################
    
    crack['Change'] = crack.Crack.diff(1) # Change
    crack['Gain'] = 0 
    crack['Loss'] = 0 

    crack.Gain = crack.Change.apply(lambda x: x if x>=0 else 0) # Gain
    crack.Loss = crack.Change.apply(lambda x: np.abs(x) if x<0 else 0) # Loss

    crack['Avg_Gain'] = crack.Gain.rolling(15).mean() # AVG Gain(15일)
    crack['Avg_Loss'] = crack.Loss.rolling(15).mean() # AVG Loss(15일)
    crack['RS'] = crack.Avg_Gain/crack.Avg_Loss # RS

    crack['RSI'] = 0

    # RSI 생성 
    for i in tqdm(range(crack.shape[0])):
        if crack.Avg_Loss[i] == 0:
            crack['RSI'][i] = 100
        else:
            crack['RSI'][i] = 100-(100/(1+crack.RS[i]))

    # RSI Conversion Point 
    crack['CVR_Point_RSI'] = 0
    for i in tqdm(range(1, crack.shape[0])):
        #print(i)
        if crack.RSI[i] < 30 : # 30 초과일 때 상승 시그널, 70 미만일때 하락 시그널 
            crack.CVR_Point_RSI[i] = 1
        elif crack.RSI[i] > 70 :
            crack.CVR_Point_RSI[i] = -1

    ########################################### 4. Conversion Point 집계 #############################################################
    
    crack['CVR_Points'] = 2*crack.CVR_Point_MACD + crack.CVR_Point_MT + crack.CVR_Point_RSI # 집계 (MACD에 가중)

    crack_points = crack[['DATE', 'MACD', 'bound_5p', 'bound_95p', 'CVR_Points']]

    # 예측값과 Conversion Point Merge
    pred.index = pred.index.set_levels([pd.to_datetime(pred.index.levels[0]), pred.index.levels[1]])
    pred = pd.merge(pred.reset_index(), crack_points, how='left', left_on='PRED_DATE', right_on='DATE').drop(['DATE'], axis=1)
    pred = pd.merge(pred, crack_h, how='left', left_on='TARGET_HALF_MONTH', right_on='TARGET_HALF_MONTH')

    # Crack Siganl 데이터 저장 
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


    ################################################################################################################################################################
    ''' Adjustment(보정)  ''' 

    pred['points'] = 0

    for i in range(pred.shape[0]):  # 집계 Conversion Point가 2이상 -2이하일 때만 Singal로 인식 
        if pred.CVR_Points[i] >= 2 and (pred.MACD[i] - pred.bound_5p[i] < 0 or pred.MACD[i] - pred.bound_95p[i] > 0):
            pred.points[i] = 1
        elif pred.CVR_Points[i] <= -2 and (pred.MACD[i] - pred.bound_5p[i] < 0 or pred.MACD[i] - pred.bound_95p[i] > 0):
            pred.points[i] = -1


    ########################################### 1. Informer 보정  #############################################################
    
    pred = pred.set_index(['PRED_DATE', 'TARGET_HALF_MONTH'])
    final_INF = pred[['INF', 'points']]

    # inf index datetime 형식으로 변경
    inf_pred_tf.index = inf_pred_tf.index.set_levels([pd.to_datetime(inf_pred_tf.index.levels[0]), inf_pred_tf.index.levels[1]]) 

    # 상승 추세 판단
    pred_data_up = final_INF.query('points==1').unstack().index # Signal이 인식된 날 기준 계산

    for i in range(len(pred_data_up)):
        try:
            slope = inf_pred_tf.xs(pred_data_up[i])[:2].diff()[1] # 전날과의 기울기 산출 

            if slope < 0:
                for j in range(len(final_INF.xs(pred_data_up[i]))):
                    final_INF.xs(pred_data_up[i]).points[j] = 0 # 예측값의 방향과 Signal이 상이할 때 Signal을 0으로 변경
        except:
            pass

    # 하락 추세 판단
    pred_data_dwn = final_INF.query('points==-1').unstack().index # Signal이 인식된 날 기준 계산

    for i in range(len(pred_data_dwn)):
        try:
            slope = inf_pred_tf.xs(pred_data_dwn[i])[:2].diff()[1] # 전날과의 기울기 산출 

            if slope > 0:
                for j in range(len(final_INF.xs(pred_data_dwn[i]))):
                    final_INF.xs(pred_data_dwn[i]).points[j] = 0 # 예측값의 방향과 Signal이 상이할 때 Signal을 0으로 변경
        except:
            pass

    # 상/하락 구간 (전환점) 표기
    cv_points = final_INF.query('points==1 | points==-1').unstack().index # 최종 전환점 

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

            final_INF.xs(cv_dates[i])['INF'][:2] = inf_pred_tf.xs(cv_dates[i])[:2] # T10 ~ 30의 예측값으로 기울기 생성 

            for j in range(2, len(final_INF.xs(cv_dates[i])['INF'])):
                final_INF.xs(cv_dates[i])['INF'][j] =  final_INF.xs(cv_dates[i])['INF'][j-1] + slope # 첫,두 번째 변경 이후 기울기와 함께 계산하여 보정 
        except:
            pass

        
    ############################################# 2. DeepAR 보정  ############################################################# (Informer과 내용 동일 - 주석 생략)
    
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

    adj = final_data2.query('PRED_DATE in @pred_date_list')[['TARGET_HALF_MONTH', 'INF', 'DAR']]
    adj.columns = ['TARGET_HALF_MONTH', 'INF_ADJ', 'DAR_ADJ']

    ############################################# 3. 보정 데이터 저장 #############################################################

    final_data2 = final_data.reset_index()
    final_data2.PRED_DATE = pd.to_datetime(final_data2.PRED_DATE)

    adj =  final_data2.query('PRED_DATE in @pred_date_list')[['TARGET_HALF_MONTH', 'INF', 'DAR']]
    adj.columns = ['TARGET_HALF_MONTH', 'INF_ADJ', 'DAR_AJD']
    adj['DATE'] = org.DATE

    org_adj = pd.merge(org, adj, left_on=['DATE', 'TARGET_HALF_MONTH'], right_on=['DATE', 'TARGET_HALF_MONTH']) # 보정 전, 후값 Merge 

    org_adj

    ################################################################################################################################################################
    ''' Ensemble '''
    
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import ElasticNet
    from sklearn.model_selection import GridSearchCV
    from sklearn.metrics import mean_squared_error as MSE
    from sklearn.metrics import accuracy_score
    from datetime import date, timedelta
    import os
    import catboost as cb

    final_data = final_data.set_index(['PRED_DATE', 'TARGET_HALF_MONTH']) 
    pred_order = pd.DataFrame({'TARGET_HALF_MONTH':final_data.index.levels[1], 'order':range(len(final_data.index.levels[1]))}) # Target Half Month 기준으로 order 생성 (Target 보정을 위함)
    final_data = pd.merge(final_data.reset_index(), pred_order, how='left', left_on='TARGET_HALF_MONTH', right_on='TARGET_HALF_MONTH') # 반월 Order과 Merge
    final_data = final_data.set_index(['PRED_DATE', 'TARGET_HALF_MONTH']) 
    final_data.index = final_data.index.set_levels([pd.to_datetime(final_data.index.levels[0]), final_data.index.levels[1]]) 

    # Ensemble Function 
    def XGB_Reg(date):
        
        global final_data

        ##################################################### Data Setting #####################################################
        # 누적 잔차 평균
        final_data['INF_MEAN'] = final_data[:date].INF.mean() # 예측값의 평균 
        final_data['DAR_MEAN'] = final_data[:date].DAR.mean() # 예측값의 평균 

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

        if date.day == 16 or date.day == 1: # 반월이 시작되는 첫 일자인 1, 16일만 따로 보정 처리 

            X_val1 = X_val.query('order < @min_value-1') # 예측일에 예측하는 반원 날짜의 가장 작은 숫자 - 1 (반월이 시작되는 날이므로 -0을 해버리면 해당 반월에 대한 정보가 없음 )
            y_val1 = y_val.query('order < @min_value-1')

            X_val2 = X_val.query('order >= @min_value-1')
            y_val2 = y_val.query('order >= @min_value-1')

            dar_answer = pd.DataFrame({'Crack2':final_data[:date].groupby(level='TARGET_HALF_MONTH').mean().DAR}) # 예측날까지의 반월에 대한 예측값 평균 

            draft = pd.merge(X_val2.reset_index(), dar_answer, left_on='TARGET_HALF_MONTH', right_on='TARGET_HALF_MONTH')
            draft = draft.set_index(['PRED_DATE', 'TARGET_HALF_MONTH'])[['INF', 'DAR', 'INF_DIFF', 'DAR_DIFF', 'Crack2', 'order']]
            draft.columns = ['INF', 'DAR', 'INF_DIFF', 'DAR_DIFF', 'Crack', 'order']

            X_val2 = draft
            y_val2 = draft

            X_val = pd.concat([X_val1, X_val2], axis=0).sort_index()
            y_val = pd.concat([y_val1, y_val2], axis=0).sort_index()

        else:

            X_val1 = X_val.query('order < @min_value') # 예측일에 예측하는 반원 날짜의 가장 작은 숫자 
            y_val1 = y_val.query('order < @min_value')

            X_val2 = X_val.query('order >= @min_value')
            y_val2 = y_val.query('order >= @min_value')

            dar_answer = pd.DataFrame({'Crack2':final_data[:date].groupby(level='TARGET_HALF_MONTH').mean().DAR}) # 예측날까지의 반월에 대한 예측값 평균 

            draft = pd.merge(X_val2.reset_index(), dar_answer, left_on='TARGET_HALF_MONTH', right_on='TARGET_HALF_MONTH')
            draft = draft.set_index(['PRED_DATE', 'TARGET_HALF_MONTH'])[['INF', 'DAR', 'INF_DIFF', 'DAR_DIFF', 'Crack2', 'order']]
            draft.columns = ['INF', 'DAR', 'INF_DIFF', 'DAR_DIFF', 'Crack', 'order']

            X_val2 = draft
            y_val2 = draft

            X_val = pd.concat([X_val1, X_val2], axis=0).sort_index()
            y_val = pd.concat([y_val1, y_val2], axis=0).sort_index()

        # Train, Val, Test Split 
        X_train = X_train[:date - BDay(180)].iloc[:, :-2]
        y_train = y_train[:date - BDay(180)].iloc[:, -2]

        X_val = X_val.dropna()[date - BDay(180):date - BDay(1)].iloc[:, :-2]
        y_val = y_val.dropna()[date - BDay(180):date - BDay(1)].iloc[:, -2]
        
        print(date)
        X_test = X_test[date:].iloc[:, :-2] 
        y_test = X_test[date:].iloc[:, -2]
        print(y_test)

        #train_dataset = cb.Pool(X_train, y_train)
        val_dataset = cb.Pool(X_val, y_val)
        
        ##################################################### Modeling #####################################################
        # Catboost
        model = cb.CatBoostRegressor(loss_function='RMSE', random_state=2022)

        grid = {'iterations': [150], #100, 150, 200
            'learning_rate': [0.1],
            'depth': [10],
            'l2_leaf_reg': [6],
            'min_data_in_leaf': [5],
            'border_count': [64]
            }            

        model.grid_search(grid, val_dataset) # Grid 했었으나 시간이 너무 많이 걸리는데 비해 성능이 많이 좋아지지 않아 고정으로 실시 

        # Predict
        pred = model.predict(X_test)
        pred = pd.DataFrame({'pred':pred}, index = y_test.index).xs(date)

        # Feature Importance
        feature_importance = model.feature_importances_ # 변수 중요도 
        model_importance = pd.DataFrame(feature_importance, index=X_test.columns)

        return(pred, model_importance, X_val, y_val, X_test)

    preds = pd.DataFrame()
    importances = pd.DataFrame()

    ## Ensemble
    for date in pd.to_datetime(pred_date_list):
        print(date)

        pred = XGB_Reg(date)[0]
        model_importance = XGB_Reg(date)[1]

        preds = pd.concat([preds, pred], axis=0)
        importances = pd.concat([importances, model_importance], axis=1)

    ens = pd.DataFrame({'TARGET_HALF_MONTH':preds.reset_index().TARGET_HALF_MONTH,
                  'ENS_ADJ':preds.reset_index().pred})
    ens = pd.concat([ens, org.DATE.reset_index()], axis=1)
    ens.drop(labels='index', inplace=True, axis=1)

    db_final = pd.merge(org_adj, ens, left_on=['DATE', 'TARGET_HALF_MONTH'], right_on=['DATE', 'TARGET_HALF_MONTH'])

    # Crack PRED 데이터 저장 
    db_final.columns = ['PRED_DATE', 'TARGET_HALF_M', 'INF_ORG_VAL', 'DAR_ORG_VAL', 'INF_ADJ_VAL','DAR_ADJ_VAL', 'ENS_ADJ_VAL']
    db_final['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    db_final['PRED_DATE'] = pd.to_datetime(db_final['PRED_DATE'])
    db_final['PRED_DATE'] = db_final['PRED_DATE'].apply(lambda x: x.strftime('%Y-%m-%d'))

    # 최종 예측값 DB Insert
    dbh.insert_into_crack_pred_ens_half_m(db_final)
    # 확인
    dbh.select_from_crack_pred_ens_half_m().tail(10)
