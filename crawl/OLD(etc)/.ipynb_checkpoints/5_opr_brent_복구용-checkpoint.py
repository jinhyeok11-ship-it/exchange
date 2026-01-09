# -*- coding: utf-8 -*-
'''
230207 최종수정 ver.
'''

import subprocess
import sys
package = 'fbprophet'
subprocess.call(['pip', 'install', package])


import pandas as pd
import math
import numpy as np
from datetime import datetime
from eyutils.tools import dotdict

import dlp
import glob

import matplotlib.pyplot as plt

from fbprophet import Prophet
from crack_packages import DBOpenCrack
dbh = DBOpenCrack.DBOpenCrack(True, 'RECENT')





##############################################################################################################################################
# ##                                                                사용함수                                                                ###
# #############################################################################################################################################
def target_period_list(pred_date, target_half_m_lst):
    '''
    예측 일자 기준 예측 반월의 TARGET_HALF_M_INDEX 생성
    
        TARGET_HALF_M이 예측일자가 속한 반월보다 INDEX 반월 뒤
        일별예측 시, 예측시점 바로 다음날 부터 최대 70일 예측값 생성되지만
        최종적으로는 예측시점이 속한 반월의 바로 다음 반월부터 6개 반월 예측값이 생성되어야 함
        
        반월 예측값 생성 시, 인덱스 기준으로 1~6인 반월의 일별 예측값만을 가지고 반월예측값을 생성하게 됨
        
        Args:
            pred_date(str): YYYY-mm-dd (예측 시점)
            target_half_m_lst: 예측 시점에서 예측한 각각의 예측값이 속한 반월 (ex. 2023-01_1H)
        Returns:
            list
    '''
    pred_half_m = pred_date[:-3]+'_1H' if pred_date[-2:]<'16' else pred_date[:-3]+'_2H'
    period = 0.0 if (target_half_m_lst[0] == pred_half_m) else 1.0
    target_period = []
    for target_half_m in sorted(set(target_half_m_lst)):
        target_period += [period]*target_half_m_lst.count(target_half_m)
        period += 1
        
    return target_period  



def brent_chgrat_label(change_rate_list):
    '''
    Brent 변동률 리스트를 정해진 기준에 따라 변동 방향 리스트로 변환
    
        ========== Brent 반월 평균가 변동 방향 기준 ==========
                      +- 6% 이내: 상승/하락
                      +- 10% 이내: 강상승/강하락
                      +- 10% 초과: 비정상
        =====================================================
    
        Args:
            change_rate_list(list): 변동률 리스트
        Returns:
            list
    '''
    
    label_list = []
    for cr in change_rate_list:
        if math.isnan(cr):
            label_list.append(math.nan)
        else:
            if cr < -0.1:
                label_list.append(9) # 비정상
            elif cr < -0.06:
                label_list.append(-2) # 강하락
            elif cr < 0.0:
                label_list.append(-1) # 하락
            elif cr < 0.06:
                label_list.append(1) # 상승
            elif cr < 0.1:
                label_list.append(2) # 강상승
            elif cr >= 0.1:
                label_list.append(9) # 비정상
                
    return label_list



def brent_daily_pred_date_list(today=datetime.today().strftime('%Y-%m-%d'), check_days=20):
    '''
    예측 일자 리스트 생성
    
        check_days일 이전 부터 오늘까지 날짜들 중, 일별 예측값이 DB에 적재되지 않은 날짜와 
        예측값이 DB 적재된 이후에 Target 데이터가 업데이트 된 날짜의 리스트를 리턴
        
        예측값 업데이트 이후에 타겟값이 다시 업데이트 되었다면,
        타겟이 업데이트 된 그 시점부터 오늘까지의 날짜를 리스트에 모두 포함
        (날짜별 타겟 데이터를 누적하여 일별예측모델 인풋으로 사용하기 때문)
    
        Args:
            today(str): YYYY-mm-dd, 오늘 날짜 (default - 시스템 날짜)
            check_days(int): 예측값 업데이트 날짜와 타겟 업데이트 날짜를 비교할 구간
                                ex) 최근 20일 데이터 비교 check_days = 20          
        Returns:   
            list
    '''
    
    # Target 데이터에서 DATE과 그 시점 데이터가 업데이트된 UPDATE_DATE 컬럼 가져와 데이터 프레임 생성
    target_brent = dbh.select_from_target_brent()
    df_target_update = target_brent[['DATE', 'UPDATE_DATE']].rename(columns={'UPDATE_DATE':'TARGET_UPDATE_DATE'})  

    # Daily 예측 데이터 DATE과 그 시점 예측값이 업데이트된 UPDATE_DATE 데이터 프레임 생성
    base_pred_rslt = dbh.select_from_brent_pred_daily()
    df_pred_update = base_pred_rslt[['PRED_DATE', 'UPDATE_DATE']] 
    df_pred_update = df_pred_update.rename(columns={'PRED_DATE':'DATE', 'UPDATE_DATE':'PRED_UPDATE_DATE'}).drop_duplicates().reset_index(drop=True) 
    
    # DB에 얘측값 존재하는 최초 날짜부터 오늘까지 working days 데이터 프레임 생성
    df_date_compared = pd.DataFrame(pd.bdate_range(start=base_pred_rslt.PRED_DATE.tolist()[0], end=today).strftime('%Y-%m-%d'), columns=['DATE'])
    
    # 위에서 만든 working days 데이터 프레임 날짜를 기준으로 Target update date 데이터 프레임과 Daily 예측값 update date 데이터 프레임을 merge
    df_date_compared = pd.merge(df_date_compared, df_target_update, on='DATE', how='left')
    df_date_compared = pd.merge(df_date_compared, df_pred_update, on='DATE', how='left')
    
    # 예측값이 없는 (PRED_UPDATE_DATE이 nan인) dates list 생성
    no_pred_dates = df_date_compared[df_date_compared.PRED_UPDATE_DATE.isna()].DATE.tolist()

    if len(no_pred_dates)>0:
        print(f"!!! THERE IS NO PREDICTION RESULT ON {no_pred_dates} !!!")
        
    # nan을 포함한 row를 제거하고 (예측값 없는 예측일자 row), 예측값이 채워진 이후에 타겟값이 업데이트 된 날짜 list 생성
    df_date_compared = df_date_compared.dropna().tail(check_days).reset_index(drop=True)
    update_dates = [df_date_compared.DATE[i] for i in range(len(df_date_compared)) \
                    if df_date_compared.PRED_UPDATE_DATE[i] < df_date_compared.TARGET_UPDATE_DATE[i]]
    
    # 예측값 생성 이후에 타겟 데이터가 업데이트 된 최초 날짜부터 오늘까지 날짜들에 대해서 예측값을 다시 생성해야 함
    if len(update_dates)>0:
        print(f"!!! TARGET DATA ARE UPDATED ON {update_dates[0]} IN {check_days} DAYS !!!")
        update_dates = pd.bdate_range(update_dates[0], today).strftime('%Y-%m-%d').tolist()
    else: # 위 조건을 만족하는 날짜가 없다면 오늘 날짜만 포함 (모든 일자의 예측값이 최신 타겟 값을 학습하여 생성된 경우)
        if datetime.today().weekday() <5: # 주말이 아니면
            update_dates = [today]
        else:
            update_dates = []

    # 위에서 생성된 두 리스트에 포함된 날짜 list (오늘 새롭게 예측값을 채워 넣어야 하는 날짜들)
    pred_date_list = sorted(list(set(no_pred_dates+update_dates)))

    return pred_date_list



def brent_params():
    '''
    Brent 예측값 생성에 활용되는 Parameter 셋팅
        
        Prophet모형에 활용될 파라미터들과, 보정시 활용될 파라미터
    '''
    args = dotdict()
    
    # Prophet 모형 활용 Parameters
    args.pred_len = 77
    args.changepoint_range = 1
    args.changepoint_prior_scale = 0.3
    args.weekly_seasonality = True
    args.daily_seasonality = False

    args.seasonality_name = 'monthly'
    args.seasonality_period = 10
    args.seasonality_order = 5

    # 보정시 활용되는 Parameters
    args.inc_thre = 0.03
    args.dec_thre = 0.0
    
    return args



def prophet_brent_daily_pred(pred_date):
    '''
    Prophet 모델 Brent 일별 예측 결과 생성 - 하나의 예측 시점 다음날부터 77일 일별 예측결과 생성
    
        Args:
            pred_date(str): 예측시점 (YYYY-MM-DD) 
        Returns:
            pandas.DataFrame                  
    '''
    print(f'------------------------------ Now {pred_date} Training & Predicting ------------------------------')
    
    # 예측일까지의 Brent 실제값 데이터로 train 데이터 생성 (for 단변량 Prophet)
    df_brent = pd.DataFrame(pd.bdate_range(start='2015-01-01', end=pred_date).strftime('%Y-%m-%d'), columns=['DATE'])
    df_brent = pd.merge(df_brent, dbh.select_from_target_brent()[['DATE', 'BRENT_VAL']], on='DATE', how='left').fillna(method='ffill')
   
    df_train = df_brent.copy()
    df_train = df_train.rename(columns={'DATE':'ds', 'BRENT_VAL':'y'}) # 모델이 인식할 수 있는 컬럼명으로 변경
    df_train['ds'] = pd.to_datetime(df_train.ds) # 모델이 인식할 수 있도록 날짜 컬럼은 datetime으로 변경

    
    # ----------------------------------------Local Min/Max CHANGEPOINT 설정 ---------------------------------------- #
    # 반월 기준 Local Minimum & Maximum 찾기
    df_brent['HALF_M'] = df_brent.DATE.apply(lambda x: x[:-3]+'_1H' if x[-2:]<'16' else x[:-3]+'_2H')
    df_brent_hm = df_brent.groupby('HALF_M').mean().reset_index()

    hm_local_max, hm_local_min = [], []
    for i in range(1, len(df_brent_hm)-1):
        if (df_brent_hm.BRENT_VAL[i]>df_brent_hm.BRENT_VAL[i-1]) and (df_brent_hm.BRENT_VAL[i]>df_brent_hm.BRENT_VAL[i+1]):
                hm_local_max.append(df_brent_hm.HALF_M[i]) # 반월 local max
        if (df_brent_hm.BRENT_VAL[i]<df_brent_hm.BRENT_VAL[i-1]) and (df_brent_hm.BRENT_VAL[i]<df_brent_hm.BRENT_VAL[i+1]):
                hm_local_min.append(df_brent_hm.HALF_M[i]) # 반월 local max

    # Local Max 반월 안에서 Brent 최댓값을 가진 날짜 & Local Min 반월 안에서 Brent 최솟값을 가진 날짜를 Change Point로 설정
    changepoint_list = []
    for max_hm in hm_local_max:
        tmp_brent = df_brent[df_brent.HALF_M==max_hm]
        max_date = tmp_brent[tmp_brent.BRENT_VAL==tmp_brent.BRENT_VAL.max()].DATE.tolist()[0]
        changepoint_list.append(max_date)
    for min_hm in hm_local_min:
        tmp_brent = df_brent[df_brent.HALF_M==min_hm]
        min_date = tmp_brent[tmp_brent.BRENT_VAL==tmp_brent.BRENT_VAL.min()].DATE.tolist()[0]
        changepoint_list.append(min_date)
    changepoint_list.sort()
    
    
    # -------------------------------------------------- 일별 예측 -------------------------------------------------- #
    args = brent_params() # 모델에 들어갈 parameters
    model = Prophet(changepoint_range=args.changepoint_range, changepoint_prior_scale=args.changepoint_prior_scale,
                   weekly_seasonality=args.weekly_seasonality, daily_seasonality=args.daily_seasonality,
                   changepoints = changepoint_list)
    model.add_seasonality(name=args.seasonality_name, period=args.seasonality_period,
                        fourier_order=args.seasonality_order)
    model.fit(df_train) # 모델 학습
    
    # Prediction & Prediction Result DataFrame Generation
    df_pred_daily = pd.DataFrame(pd.bdate_range(start=df_train.ds.tolist()[-1], periods=args.pred_len+1)[1:], # 예측 시점 다음 날부터 pred_len만큼의 working days
                columns=['ds'])
    df_pred_daily = model.predict(df_pred_daily)[['ds', 'yhat']].rename(columns={'ds':'TARGET_DATE', 'yhat':'BRENT_VAL'})
    df_pred_daily.TARGET_DATE = df_pred_daily.TARGET_DATE.apply(lambda x: str(x)[:10]) # datetime to string
    df_pred_daily['PRED_DATE'] = pred_date
    df_pred_daily['PRED_HALF_M'] = df_pred_daily.PRED_DATE.apply(lambda x: x[:-3]+'_1H' if x[-2:]<'16' else x[:-3]+'_2H')
    df_pred_daily['TARGET_HALF_M'] = df_pred_daily.TARGET_DATE.apply(lambda x: x[:-3]+'_1H' if x[-2:]<'16' else x[:-3]+'_2H')
    df_pred_daily['TARGET_PERIOD'] = target_period_list(pred_date, df_pred_daily.TARGET_HALF_M.tolist())
    df_pred_daily['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    df_pred_daily = df_pred_daily[['PRED_DATE', 'PRED_HALF_M', 'TARGET_DATE', 'TARGET_HALF_M', 
                                   'TARGET_PERIOD', 'BRENT_VAL', 'UPDATE_DATE']]
    return df_pred_daily



def create_brent_signal(pred_date):
    '''
    현재 DB에 적재되어있는 Target 값으로 일별 Signal 데이터 생성
    
        Args:
            pred_date(str): YYYY-mm-dd (default: 시스템 날짜)
        Returns:
            pandas.DataFrame
    '''
    # 예측 시점까지의 Brent 실제값
    df_brent = pd.DataFrame(pd.bdate_range(start='2015-01-01', end=pred_date).strftime('%Y-%m-%d'), columns=['DATE'])
    df_brent = pd.merge(df_brent, dbh.select_from_target_brent()[['DATE', 'BRENT_VAL']], on='DATE', how='left').fillna(method='ffill')
    df_brent['HALF_M'] = df_brent.DATE.apply(lambda x: x[:-3]+'_1H' if x[-2:]<'16' else x[:-3]+'_2H')
    
    # 반월 별 Brent 누적 평균 값
    hm_cumm_avg = []
    for hm in df_brent.HALF_M.unique():
        hm_cumm_avg += df_brent[df_brent.HALF_M==hm].BRENT_VAL.expanding().mean().tolist()
    df_brent['HM_CUMM_AVG'] = hm_cumm_avg
    
    # 직전반월의 누적 평균값대비 다음 반월 첫날 Brent 실제값의 변화율
    cumm_chgrat = [np.nan]*len(df_brent)
    for hm in df_brent.HALF_M.unique()[1:]:
        hm_first_date = df_brent[df_brent.HALF_M==hm].DATE.tolist()[0]
        hm_idx = df_brent[df_brent.DATE==hm_first_date].index[0]
        cumm_chgrat[hm_idx] = (df_brent.BRENT_VAL[hm_idx]-df_brent.HM_CUMM_AVG[hm_idx-1])/df_brent.HM_CUMM_AVG[hm_idx-1]
    df_brent['CUMM_CHGRAT'] = cumm_chgrat   
    
    # 직전반월의 누적 평균값대비 다음 반월 첫날 Brent 실제값의 변화율에 따른 브렌트 시그널 데이터 생성
    args = brent_params() 
    df_signal = df_brent.dropna().reset_index(drop=True)[['DATE', 'HALF_M', 'BRENT_VAL', 'CUMM_CHGRAT']]
    df_signal['SIGNAL'] = df_signal.CUMM_CHGRAT.apply(lambda x: -1 if x<args.dec_thre else 1 if x>args.inc_thre else 0)
    df_signal['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    
    return df_signal



def brent_adj_half_m_pred(pred_date):
    '''
    예측 시점의 일별 데이터를 불러와서 반월 평균 예측값을 만들고 시그널 데이터 기반 보정
    
        Args:
            pred_date(str): YYYY-mm-dd (예측 시점)
        Returns:
            pandas.DataFrame
    '''
    # 오늘 예측한 일별 예측값 DB에서 가지고 오기
    df_pred_daily = dbh.select_from_brent_pred_daily()
    df_pred_daily = df_pred_daily[df_pred_daily.PRED_DATE==pred_date]
    df_pred_half_m = df_pred_daily.groupby(['PRED_DATE', 'PRED_HALF_M', 'TARGET_HALF_M']).mean().reset_index()
    # 예측 시점 기준 다음 6반월의 예측값만
    df_pred_half_m = df_pred_half_m.query("TARGET_PERIOD>0 & TARGET_PERIOD<7").reset_index(drop=True) 
    
    # 오늘 날짜 SIGNAL
    tmp_signal = dbh.select_from_real_brent_signal()
    tmp_signal = tmp_signal[tmp_signal.HALF_M==df_pred_half_m.PRED_HALF_M.unique()[0]].reset_index(drop=True)
    
    # 기존 코드는 시그널 안잡히면 해당일자 row존재 하지 X -> 0으로라도 row가 존재하도록 수정하였음
    # DB 갈아낀 뒤 코드 수정할 것
    
    if ((len(tmp_signal)>0) or (tmp_signal.SIGNAL.unique()[0]!=0)) and (tmp_signal.SIGNAL.tolist()[0]!=0): # 시그널이 잡힌 경우
        df_brent = pd.DataFrame(pd.bdate_range(start='2015-01-01', end=pred_date).strftime('%Y-%m-%d'), columns=['DATE'])
        df_brent = pd.merge(df_brent, dbh.select_from_target_brent()[['DATE', 'BRENT_VAL']], on='DATE', how='left').fillna(method='ffill')
        brent_val = df_brent[df_brent.DATE==pred_date].BRENT_VAL.unique()[0] # 예측 시점 Brent 실제값
        # 기존 6반월 예측값의 직전반월 대비 변동률
        pred_chgrat = [(df_pred_half_m.BRENT_VAL[i] - df_pred_half_m.BRENT_VAL[i-1])/ df_pred_half_m.BRENT_VAL[i-1] \
                       for i in range(1, len(df_pred_half_m))]

        # 6반월의 예측값 중 첫번월의 예측값을 예측 시점의 실제값에 시그널 변동률을 계산하여 생성
        pred_adj_brent = [brent_val * (1+tmp_signal.CUMM_CHGRAT[0])]  
        # 위의 예측값에 기존 6반월 직전반월 대비 변동률을 그대로 계산하여 보정된 6반월의 예측값 생성
        for chgrat in pred_chgrat:
            pred_adj_brent.append(pred_adj_brent[-1]*(1+chgrat))
    else: 
        pred_adj_brent = df_pred_half_m.BRENT_VAL.tolist() # 시그널이 잡히지 않은 경우 기존 예측값 그대로 활용
        df_brent = pd.DataFrame(pd.bdate_range(start='2015-01-01', end=pred_date).strftime('%Y-%m-%d'), columns=['DATE'])
        df_brent = pd.merge(df_brent, dbh.select_from_target_brent()[['DATE', 'BRENT_VAL']], on='DATE', how='left').fillna(method='ffill')
        brent_val = df_brent[df_brent.DATE==pred_date].BRENT_VAL.unique()[0]

    # DataFrame으로 결과 정리
    df_pred_adj_half_m = df_pred_half_m.rename(columns={'BRENT_VAL':'BRENT_ORG_VAL'})
    df_pred_adj_half_m['BRENT_ADJ_VAL'] = pred_adj_brent
    df_pred_adj_half_m = df_pred_adj_half_m[['PRED_DATE', 'PRED_HALF_M', 'TARGET_HALF_M', 'BRENT_ORG_VAL', 'BRENT_ADJ_VAL']]

    # 변동률 계산 -> 라벨링 (첫 반월 예측값은 예측시점의 실제값과 비교하여 변동률 계산)
    brent_val_lst = [brent_val] + df_pred_adj_half_m.BRENT_ADJ_VAL.tolist()
    brent_chgrat_lst = [(brent_val_lst[i]-brent_val_lst[i-1])/brent_val_lst[i-1] \
                        for i in range(1, len(brent_val_lst))]
    df_pred_adj_half_m['BRENT_DIREC'] =  brent_chgrat_label(brent_chgrat_lst)

    # UPDATE DATE 추가
    df_pred_adj_half_m['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    
    return df_pred_adj_half_m





##############################################################################################################################################
# ##                                                                실행코드                                                                ###
# #############################################################################################################################################

# 일별 예측 진행해야하는예측시점 리스트를 생성하고, 예측 시점 별 일별 예측값과 반월  예측값 DB 적재
pred_date_list = pd.bdate_range('2023-03-12', '2023-03-13').strftime('%Y-%m-%d').tolist()#brent_daily_pred_date_list()

for pred_date in pred_date_list:
    # 예측 시점이 속한 반월
    pred_half_m = pred_date[:-3]+'_1H' if pred_date[-2:]<'16' else pred_date[:-3]+'_2H' 

    # 일별 예측하고 DB 적재
    prpht_daily_rslt = prophet_brent_daily_pred(pred_date)
    dbh.insert_into_brent_pred_daily(prpht_daily_rslt) # DB에 Daily 예측값 저장

    # 시그널 데이터 생성하고 DB 적재
    df_signal = create_brent_signal(pred_date)

    tmp_signal = df_signal[df_signal.HALF_M==pred_half_m].reset_index(drop=True)
    if len(tmp_signal)>0: # 수정 전 코드에는 tmp_signal이 없는 경우 존재해서 넣어준 조건 (DB 수정 후에 코드 수정할 것)
        dbh.update_real_brent_signal(tmp_signal, DATE_START=tmp_signal.DATE[0], DATE_END=tmp_signal.DATE[0])

    # 예측 시점 반월 예측값 생성하고 DB 적재
    pred_half_m_rslt = brent_adj_half_m_pred(pred_date)
    dbh.insert_into_brent_pred_half_m(pred_half_m_rslt)
