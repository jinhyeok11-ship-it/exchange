# 221213ver.


import subprocess
import sys
package = 'fbprophet' # fbprophet==0.7.1
subprocess.call(['pip', 'install', package]) 

# -*- coding: utf-8 -*-
import pandas as pd
import math
import numpy as np
from datetime import datetime
import dlp
import glob

import matplotlib.pyplot as plt

from fbprophet import Prophet
from crack_packages import DBOpenCrack
dbh = DBOpenCrack.DBOpenCrack(True)




def add_half_month_col(df, date_colname, hm_colname):
    '''
    데이터 프레임에 Date 컬럼에 맞는 Half Month 컬럼 추가 ex) 2022-01_1H
    
    Args:
        date_colname(str): 현재 데이터 프레임의 Date 컬럼명 (해당 컬럼 데이터타입: datetime)
        hm_colnmae(str): 만들어질 half month 컬럼명
    Returns:
        DataFrame
    '''
    df = df.copy()
    df[date_colname] = pd.to_datetime(df[date_colname])
    
    half_month = []
    for date in df[date_colname]:
        if date.month < 10:
            if date.day < 16:
                h_m = str(date.year)+'-0'+str(date.month)+'_1H'
            else:
                h_m = str(date.year)+'-0'+str(date.month)+'_2H'
        else:
            if date.day <16:
                h_m = str(date.year)+'-'+str(date.month)+'_1H'
            else:
                h_m = str(date.year)+'-'+str(date.month)+'_2H'
        half_month.append(h_m)
    df[hm_colname] = half_month

    return df


def add_use_yn_col(df, use_yn_colname):
    '''
    데이터 프레임에 use_yn 컬럼 추가
    df에 PRED_HALF_M컬럼과 TARGET_HALF_M컬럼이 있어야 함
    
    Args:
        use_yn_colname(str): use_yn 컬럼명 지정
    Returns:
        DataFrame
    '''
    df = df.copy()
    if df.PRED_HALF_M[0] == df.TARGET_HALF_M[0]: period = 0
    else: period = 1

    use_yn = []
    for unique_hm in df.TARGET_HALF_M.unique():
        use_yn += [period]*len(df[df.TARGET_HALF_M == unique_hm])
        period += 1
    
    df[use_yn_colname] = use_yn
    
    return df


def price_change_rate_labelling(change_rate_list):
    '''
    변동률 리스트를 정해진 기준에 따라 변동 방향 리스트로 변환하는 함수
    
        * Brent 반월 평균가 변동 방향 기준
         +- 6% 이내: 상승/하락
         +- 10% 이내: 강상승/강하락
         +- 10% 초과: 비정상
    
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

def create_update_date():
    '''
    데이터 update 시간 확인용, 현재 날짜와 시간을 'YYYY-MM-DD HH:MM:SS'의 형식으로 리턴하는 함수
    
    Args:
        None
    Returns:
        str
    '''
    now = datetime.now()
    month = str(now.month) if len(str(now.month))>1 else f'0{str(now.month)}'
    day = str(now.day) if len(str(now.day))>1 else f'0{str(now.day)}'
    hour = str(now.hour) if len(str(now.hour))>1 else f'0{str(now.hour)}'
    minute = str(now.minute) if len(str(now.minute))>1 else f'0{str(now.minute)}'
    second = str(now.second) if len(str(now.second))>1 else f'0{str(now.second)}'
    return f'{now.year}-{month}-{day} {hour}:{minute}:{second}'
            
def create_predict_date_list():
    '''
    DB에서 새로 update된 타겟 값이나 예측 값이 없는 날 등을 탐색하여, 새로 예측 해야하는 날짜 list 생성 (예측 시점 list 생성)
    
    Args:
        None
    Returns:
        list
    '''
    today = datetime.now().strftime('%F')
    
    pred_last_20_days = dbh.select_from_brent_pred_half_m().PRED_DATE.unique().tolist()[-20:]
    last_20_days = pd.date_range(end=today, freq='b', periods=20).strftime('%F').tolist()
    to_empty_date = [date for date in last_20_days if date not in pred_last_20_days]
    
    pd.date_range( end=datetime.now(), freq='b', periods=21).strftime('%F').tolist()
    
    path_target = dlp.dataset_paths['BULKDATA']+'/data/'
    saved_target = dbh.select_from_target_crack() # DB에 저장되어 있는 크랙값(target) 호출

    '''업데이트 폴더에 DAILY가 없어서 SHIP으로 대신 작성'''
    # UPDATE_RPA_SHIP_D --> UPDATE_INT_DAILY

    latest_file = sorted(glob.glob(f'{path_target}/CRACK/*/UPDATE/UPDATE_RPA_SHIP_D_*'))[-1] 
    # 가격예측_원장에서 INT_DAILY 파일이 업데이트된 마지막 날짜 (여러개 파일 들여다보는 거로 수정해야 할 수도)

    to_update_date = [] # 업데이트 되지 않았던 데이트 
    to_insert_date = [] # 오늘 date 하나만 들어감
    # 업데이트 마지막 날짜와 실행 날짜가 일치할 경우 (담당자가 INT_DAILY 파일을 정시에 업데이트 한다는 가정)
    if latest_file.split('/')[6][1:] == today:
        data = pd.read_csv(latest_file).sort_values(by='Date')
        latest_date_list = data.Date # 업데이트된 데이터의 날짜를 저장하여 (현재는 전체 날짜를 모두 저장, 일부분만 살펴보고 싶으면 인덱싱해야함)
        to_update_date = saved_target.DATE[saved_target.DATE.isin(latest_date_list)].to_list() # target DB 상 P-Key (DATE)와 비교하여 중복되는 날짜를 update 대상으로 지정
        to_insert_date = list(set(latest_date_list)-set(saved_target.DATE)) # DB에 없는 날짜의 경우, 신규 추가 record로 간주

    # 해당 업데이트 파일을 불러와서 날짜 순으로 정렬    latest_date_list = data.Date 
    # 업데이트된 데이터의 날짜를 저장하여 (현재는 전체 날짜를 모두 저장, 일부분만 살펴보고 싶으면 인덱싱해야함)    
    # to_update_date = saved_target.DATE[saved_target.DATE.isin(latest_date_list)].to_list() 

    # target DB 상 P-Key (DATE)와 비교하여 중복되는 날짜를 update 대상으로 지정    
    # to_insert_date = list(set(latest_date_list)-set(saved_target.DATE)) 

    # DB에 없는 날짜의 경우, 신규 추가 record로 간주
    # print(to_update_date)
    # print(to_insert_date)
    
    return sorted(list(set(to_empty_date + to_update_date + to_insert_date)))


def create_daily_pred_result(args, df_brent):
    '''
    입력 된 df_brent의 마지막 날짜를 예측 시점으로 하여 모든 df_brent의 일별 실제값을 학습하고 향후 77일의 일별 Brent 실제값 예측
    
    Args:
        args(dict): 파라미터 딕셔너리 (Keys must include changepoint_range, changepoint_prior_scale, weekly_seasonality, 
                                        daily_seasonality, seasonality_name, seasonality_period, seasonality_order, pred_len.)
        df_brent(DataFrame): columns 'DATE'(datetime) & 'BRENT_VAL(float)'
    Returns:
        DataFrame: 일별 예측값 dataframe
                    columns: PRED_DATE, PRED_HALF_M, TARGET_DATE, TARGET_HALF_M, TARGET_PERIOD, BRENT_VAL, UPDATE_DATE
    '''
    
    # Prophet 모형에 넣어주기 위해 컬럼명과 datetype 설정
    df_brent = add_half_month_col(df_brent, 'DATE', 'HALF_M')
    df_train = df_brent[['DATE', 'BRENT_VAL', 'HALF_M']].rename(columns={'DATE':'ds', 'BRENT_VAL':'y'})
    df_train['ds'] = pd.to_datetime(df_train.ds)
    
    # changepoints list
    temp_hm = df_train.groupby('HALF_M').mean().reset_index()
    hm_local_max, hm_local_min = [], []
    for i in range(1, len(temp_hm)-1):
        if (temp_hm.y[i]>temp_hm.y[i-1]) and (temp_hm.y[i]>temp_hm.y[i+1]):
            hm_local_max.append(str(temp_hm.HALF_M[i])[:10])
        if (temp_hm.y[i]<temp_hm.y[i-1]) and (temp_hm.y[i]<temp_hm.y[i+1]):
            hm_local_min.append(str(temp_hm.HALF_M[i])[:10])
            
    changepoint_list = []
    for max_hm in hm_local_max:
        tmp = df_train[df_train.HALF_M==max_hm]
        changepoint_list.append(str(tmp[tmp.y==tmp.y.max()].ds.tolist()[0])[:10])
    for min_hm in hm_local_min:
        changepoint_list.append(str(tmp[tmp.y==tmp.y.max()].ds.tolist()[0])[:10])
    
    # Prophet Model
    model = Prophet(changepoint_range=args['changepoint_range'], changepoint_prior_scale=args['changepoint_prior_scale'], 
                   weekly_seasonality=args['weekly_seasonality'], daily_seasonality=args['daily_seasonality'],
                   changepoints=changepoint_list)
    model.add_seasonality(name=args['seasonality_name'], period=args['seasonality_period'], fourier_order=args['seasonality_order'])

    # Model Fitting
    #model.fit(df_train.tail(260*5).reset_index()[df_train.columns])
    model.fit(df_train[['ds', 'y']])

    # Prediction & Prediction Result DataFrame Generation
    df_pred_daily = pd.DataFrame(pd.date_range(start=df_train.ds.tolist()[-1], periods=args['pred_len']+1, freq='b')[1:], columns=['ds'])
    df_pred_daily = model.predict(df_pred_daily)[['ds', 'yhat']].rename(columns={'ds':'TARGET_DATE', 'yhat':'BRENT_VAL'})
    df_pred_daily['PRED_DATE'] = [df_train.ds.tolist()[-1]]*args['pred_len']
    df_pred_daily = add_half_month_col(df_pred_daily, 'PRED_DATE', 'PRED_HALF_M')
    df_pred_daily = add_half_month_col(df_pred_daily, 'TARGET_DATE', 'TARGET_HALF_M')
    df_pred_daily = add_use_yn_col(df_pred_daily, 'TARGET_PERIOD')

    df_pred_daily['TARGET_DATE'] = df_pred_daily.TARGET_DATE.apply(lambda x: str(x)[:10]) # datetime to string
    df_pred_daily['PRED_DATE'] = df_pred_daily.PRED_DATE.apply(lambda x: str(x)[:10]) # datetime to string

    df_pred_daily = df_pred_daily[['PRED_DATE', 'PRED_HALF_M', 'TARGET_DATE', 'TARGET_HALF_M', 'TARGET_PERIOD', 'BRENT_VAL']]
    
    current_datetime = create_update_date()
    df_pred_daily['UPDATE_DATE'] = [current_datetime]*len(df_pred_daily) # 예측값 데이터 프레임 생성시간
    
    return df_pred_daily



def create_df_signal(df, inc_thre, dec_thre):
    '''
    Brent 실제값을 이용하여 시그널 데이터 생성
    
    Args:
        df(dataframe): Brent 실제가 데이터
                        columns: DATE, BRENT_VAL
        inc_thre(float, pos): 상승시그널 발생 지점 기준 - 이전 반월 평균가 대비 반월 첫날 실제값 변동률이 inc_thre 초과
        dec_thre(float, neg): 하락시그널 발생 지점 기준 - 이전 반월 평균가 대비 반월 첫날 실제값 변동률이 dec_thre 미만
    Returns:
        DataFrame
    '''
    df_brent = df.copy()
    df_brent = add_half_month_col(df_brent, 'DATE', 'HALF_M')


    cumm_avg = []
    for hm in df_brent.HALF_M.unique().tolist():
        p_list = df_brent[df_brent.HALF_M == hm].BRENT_VAL.tolist()
        cumm_avg += [np.mean(p_list[:i]) for i in range(1, len(p_list)+1)]
    df_brent['HM_CUMM_AVG_VAL'] = cumm_avg


    hm_list = df_brent.HALF_M.unique().tolist()
    cumm_cr = [0]*len(df_brent[df_brent.HALF_M==hm_list[0]])
    for i in range(1, len(hm_list)):
        cumm_avg = df_brent[df_brent.HALF_M==hm_list[i-1]].HM_CUMM_AVG_VAL.tolist()
        p_list = df_brent[df_brent.HALF_M==hm_list[i]].BRENT_VAL.tolist()
        cumm_cr += [(p_list[0]-cumm_avg[-1])/cumm_avg[-1]] + [math.nan]*(len(p_list)-1)
    df_brent['CUMM_CHGRAT'] = cumm_cr
    df_brent.CUMM_CHGRAT.fillna(0, inplace=True)

    
    cumm_tmp = df_brent[~(df_brent.CUMM_CHGRAT.isnull())].reset_index()[['DATE', 'HALF_M', 'BRENT_VAL', 'CUMM_CHGRAT']]

    down_signal_date2 = cumm_tmp[cumm_tmp.CUMM_CHGRAT<dec_thre].DATE.tolist()
    up_signal_date2 = cumm_tmp[cumm_tmp.CUMM_CHGRAT>inc_thre].DATE.tolist()


    df_signal = pd.DataFrame({'DATE': down_signal_date2+up_signal_date2,
                'SIGNAL': [-1]*len(down_signal_date2)+[1]*len(up_signal_date2)})
    df_signal = df_signal.sort_values('DATE').reset_index()[df_signal.columns]
    df_signal = pd.merge(df_signal, cumm_tmp[['DATE', 'CUMM_CHGRAT']], on='DATE', how='inner')
    df_signal = pd.merge(df_signal, df_brent[['DATE', 'BRENT_VAL']], on='DATE', how='inner')
    
    df_signal = df_signal.dropna().reset_index()[df_signal.columns]
    df_signal = add_half_month_col(df_signal, 'DATE', 'HALF_M')[['DATE', 'HALF_M', 'BRENT_VAL', 'CUMM_CHGRAT', 'SIGNAL' ]]
    
    current_datetime = create_update_date()
    df_signal['UPDATE_DATE'] = [current_datetime]*len(df_signal) 
    df_signal['DATE'] = df_signal.DATE.apply(lambda x: str(x)[:10])
    return df_signal


def create_hm_pred_result_adjusted(df_brent, df_signal, df_pred_daily):
    '''
    일별 예측가 dataframe을 활용하여 반월 예측값 dataframe 생성
    
    Args:
        df_brent(DataFrame): Brent 실제값 테이블
        df_signal(DataFrame): Brent Signal 테이블
        df_pred_daily(DataFrame): Brent 77일 예측값 테이블
    Returns:
        DataFrame
    '''
    df_pred_hm = df_pred_daily.groupby(['PRED_DATE', 'PRED_HALF_M', 'TARGET_HALF_M']).mean().reset_index()
    df_pred_hm = df_pred_hm[(df_pred_hm.TARGET_PERIOD>0) & (df_pred_hm.TARGET_PERIOD<7)].reset_index(drop=True)
    tmp_signal = df_signal[df_signal.HALF_M == df_pred_hm.PRED_HALF_M.tolist()[0]].reset_index(drop=True)
    
    #  시그널 발생 지점 반월 평균 예측 값 sequence 보정
    current_p = df_brent[df_brent.DATE==df_pred_hm.PRED_DATE[0]].BRENT_VAL.tolist()[0]
    print(tmp_signal)
    if len(tmp_signal) > 0:

        pred_cr = [(df_pred_hm.BRENT_VAL[i] - df_pred_hm.BRENT_VAL[i-1])/ df_pred_hm.BRENT_VAL[i-1] \
                   for i in range(1, len(df_pred_hm))]
        new_predicted_price = [current_p * (1+tmp_signal.CUMM_CHGRAT[0])]
        for cr in pred_cr:
            new_predicted_price.append(new_predicted_price[-1]*(1+cr))
    else: new_predicted_price = df_pred_hm.BRENT_VAL.tolist()
        
    # DataFrame으로 결과 정리
    df_pred_hm_adjusted = df_pred_hm.rename(columns={'BRENT_VAL': 'BRENT_ORG_VAL'})
    df_pred_hm_adjusted['BRENT_ADJ_VAL'] = new_predicted_price
    df_pred_hm_adjusted = df_pred_hm_adjusted[['PRED_DATE',	'PRED_HALF_M', 'TARGET_HALF_M',	'BRENT_ORG_VAL', 'BRENT_ADJ_VAL']]

    brent_val_list = [current_p] + df_pred_hm_adjusted.BRENT_ADJ_VAL.tolist()
    brent_chgrat_list = [(brent_val_list[i] - brent_val_list[i-1])/brent_val_list[i-1] for i in range(1, len(brent_val_list))]
    df_pred_hm_adjusted['BRENT_DIREC'] = price_change_rate_labelling(brent_chgrat_list)

    current_datetime = create_update_date()
    df_pred_hm_adjusted['UPDATE_DATE'] = [current_datetime]*len(df_pred_hm_adjusted)

    return df_pred_hm_adjusted




if __name__ == '__main__':
    ''' data load '''
    df_brent = dbh.select_from_target_brent()
    
    
    ##### DBHelper Table Select #####
    # dbh.select_from_brent_pred_daily()
    # dbh.select_from_brent_pred_half_m()
    # dbh.select_from_real_brent_signal()
    
    # Parameter Setting
    args = {
        'pred_len': 77,
        'changepoint_range':1,
        'changepoint_prior_scale':0.3,
        'weekly_seasonality':True,
        'daily_seasonality':False,

        'seasonality_name': 'monthly',
        'seasonality_period': 10,
        'seasonality_order': 5,

        'inc_thre': 0.03,
        'dec_thre': 0.0
    }
    
    # 예측 시점 list 받아온 뒤, 예측 시점마다 예측 결과 생성하고 저장
    predict_date_list = create_predict_date_list()
    
    for predict_date in predict_date_list:
        df_tmp_brent = df_brent[df_brent.DATE <= predict_date] # 모델 학습을 위한 예측 시점까지의 실제값 데이터 
        
        # 예측 시점 기준 향후 77일 일별 가 예측하고 DB에 저장
        df_pred_daily = create_daily_pred_result(args, df_tmp_brent) 
        dbh.insert_into_brent_pred_daily(df_pred_daily)
        
        # DB에 저장된 daily 예측 값 다시 불러와 이번에 새로 예측한 데이터만 잘라오기
        df_pred_daily_from_db = dbh.select_from_brent_pred_daily() 
        df_pred_daily_from_db = df_pred_daily_from_db[(df_pred_daily_from_db.UPDATE_DATE.apply(lambda x: str(x)[:10])== datetime.now().strftime('%F')) & \
                                              (df_pred_daily_from_db.PRED_DATE==predict_date)].reset_index()[df_pred_daily_from_db.columns]
                              
        # Signal 데이터 생성
        df_signal = create_df_signal(df_tmp_brent, args['inc_thre'], args['dec_thre']) 
        tmp_signal = df_signal[df_signal.HALF_M==df_pred_daily_from_db.PRED_HALF_M.tolist()[0]].reset_index()[df_signal.columns]
        
        if len(tmp_signal)>0: # 예측 시점 포함한 반월에 시그널이 잡힌 경우 DB에 업데이트 하고 다시 불러와서 사용
            dbh.update_real_brent_signal(tmp_signal, DATE_START=tmp_signal.DATE[0], DATE_END=tmp_signal.DATE[0])
        df_signal_from_db = dbh.select_from_real_brent_signal()
            
        # 반월 예측값 생성하고 DB에 저장
        df_pred_hm_adjusted = create_hm_pred_result_adjusted(df_tmp_brent, df_signal_from_db, df_pred_daily_from_db) 
        dbh.insert_into_brent_pred_half_m(df_pred_hm_adjusted)
        
        
        


    
    
    
    
    
    
    
    
    
    