# -*- coding: utf-8 -*-
import subprocess
def install(name):
    subprocess.call(['pip', 'install', name])
install('catboost==1.1.1')


import pandas as pd
import numpy as np
from datetime import datetime
import dlp
import os

# Ensemble Model
import catboost as cb

# DB 함수
from crack_packages import DBOpenCrack
from crack_packages import DBHelper
dbh = DBOpenCrack.DBOpenCrack(True, 'RECENT')
dbh_mopj = DBHelper.DBHelper()


##############################################################################################################################################
# ##                                                                사용함수                                                                ###
# #############################################################################################################################################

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
    
    
    
def crack_half_m_pred_date_list(today='2024-10-02', check_days=30):
    '''
    반월 예측값 생성할 예측일자 리스트 생성
    
        check_days일 이전 부터 오늘까지 날짜들 중, 반월 예측값이 DB에 적재되지 않은 날짜와 
        반월 예측값이 DB 적재된 이후에 일별 예측값이 업데이트 된 날짜의 리스트를 리턴
        
        반월 예측값 업데이트 이후에 일별 예측값이 다시 업데이트 되었다면,
        일별 예측값이 업데이트 된 그 시점부터 오늘까지의 날짜를 리스트에 모두 포함
        (일별 예측값을 누적하여 앙상블 모델 인풋으로 사용하기 때문)
        
        Args:
            today(str): YYYY-mm-dd, 오늘 날짜 (default - 시스템 날짜)
            check_days(int): 반월예측값 업데이트 날짜와 일별예측값 업데이트 날짜를 비교할 구간
                                ex) 최근 20일 데이터 비교 check_days = 20
        Returns:
            list
    '''
    print("check")
    # 예측값 확인을 위한 이전 check_days(default=20)일 부터 오늘까지 working days 데이터 프레임 생성
    df_date_compared = pd.DataFrame(pd.bdate_range(end=today, periods = check_days).strftime('%Y-%m-%d'), columns=['PRED_DATE'])
    
    # 일별 예측 결과 가져오기
    daily_pred_rslt = dbh.select_from_crack_pred_daily()[['PRED_DATE', 'UPDATE_DATE']]
    # 모델(INF/DAR) 상관없이 하나의 예측일자에서 가장 최근에 예측값이 업데이트 된 날짜만 남김
    df_daily_update = daily_pred_rslt.drop_duplicates(keep='last').rename(columns={'UPDATE_DATE':'DAILY_UPDATE_DATE'}).reset_index(drop=True)
    
    # 반월 예측 결과 가져오기
    half_m_pred_rslt = dbh.select_from_crack_pred_ens_half_m()
    # 예측 일자와 예측 결과 업데이트 날짜만 추출
    df_half_m_update = half_m_pred_rslt[['PRED_DATE', 'UPDATE_DATE']]
    df_half_m_update = df_half_m_update.drop_duplicates().rename(columns={'UPDATE_DATE': 'HALF_M_UPDATE_DATE'}).reset_index(drop=True)
    
    # 위에서 만든 working days 데이터 프레임 날짜를 기준으로 일별 예측 결과 udpate date 데이터 프레임과 반월 예측 결과 update date 데이터 프레임을 merge
    df_date_compared = pd.merge(df_date_compared, df_daily_update, on='PRED_DATE', how='left')
    df_date_compared = pd.merge(df_date_compared, df_half_m_update, on='PRED_DATE', how='left')
    
    # 반월 예측값이 없는 (HALF_M_UPDATE_dATE nan인) dates list 생성
    no_pred_dates = df_date_compared[df_date_compared.HALF_M_UPDATE_DATE.isnull()].PRED_DATE.tolist()
    if len(no_pred_dates)>0:
        print(f"!!! THERE IS NO HALF MONTH PREDICTION RESULT ON {no_pred_dates} !!!")

    # nan 값을 포함한 row를 제거하고, 반월 예측 결과가 업데이트 된 이후에 일별 예측 결과가 업데이트 된 날짜 list 생성
    df_date_compared = df_date_compared.dropna().reset_index(drop=True)
    update_dates = [df_date_compared.PRED_DATE[i] for i in range(len(df_date_compared)) \
                        if df_date_compared.HALF_M_UPDATE_DATE[i] < df_date_compared.DAILY_UPDATE_DATE[i]]
    
    # 반월예측값 생성 이후에 일별예측값이 업데이트 된 최초 날짜부터 오늘까지 날짜들에 대해서 반월예측값을 다시 생성해야 함
    if len(update_dates)>0:
        print(f"!!! DAILY PRED RESULT ARE UPDATED ON {sorted(set(update_dates))} IN {check_days} DAYS AFTER HALF_M PRED RESULT UPDATED !!!")
        update_dates = pd.bdate_range(update_dates[0], today).strftime('%Y-%m-%d').tolist()

    
    # 위에서 생성된 두 리스트에 포함된 날짜 list (오늘 새롭게 반월 예측값을 채워 넣어야 하는 날짜들)
    pred_date_list = sorted(set(no_pred_dates+update_dates))
    
    return pred_date_list



def create_crack_signal(pred_date):
    '''
    현재 DB에 적재되어있는 Target 값으로 일별 Signal 데이터 생성
    
        Args:
            pred_date(str): YYYY-mm-dd (예측 시점)
        Returns:
            pandas.DataFrame
    '''
    
    # Crack 실제값 데이터 - working days 데이터 프레임을 먼저 만들고 target crack 테이블을 merge 하여 
    #                       데이터가 빈 날짜가 있더라도 forward fill로 채워주도록
    df_bdate = pd.DataFrame(pd.bdate_range(start='2015-01-01', end=pred_date).strftime('%Y-%m-%d'), columns=['DATE'])
    df_crack_signal = dbh.select_from_target_crack()[['DATE', 'CRACK_VAL']]
    df_crack_signal = pd.merge(df_bdate, df_crack_signal, on='DATE', how='left').fillna(method='ffill')
    
    
    # ------------------------------------------------------------ 1. MACD ------------------------------------------------------------ #
    df_crack_signal['MA_3_VAL'] = df_crack_signal.CRACK_VAL.rolling(3).mean() # 3일 이동평균
    df_crack_signal['MA_5_VAL'] = df_crack_signal.CRACK_VAL.rolling(5).mean() # 5일 이동평균
    df_crack_signal['MACD_VAL'] = df_crack_signal['MA_3_VAL'] - df_crack_signal['MA_5_VAL'] # MACD
    df_crack_signal['SIGNAL_VAL'] = df_crack_signal['MACD_VAL'].rolling(3).mean()
    df_crack_signal['DIFF_VAL'] = df_crack_signal['MACD_VAL'] - df_crack_signal['SIGNAL_VAL']

    df_crack_signal['CVR_P_MACD_VAL'] = [0]+[1 if df_crack_signal.DIFF_VAL[i]>0 and df_crack_signal.DIFF_VAL[i-1]<0 # 상승 전환점
                                              else -1 if df_crack_signal.DIFF_VAL[i]<0 and df_crack_signal.DIFF_VAL[i-1]>0 # 하락 전환점 
                                              else 0 for i in range(1, len(df_crack_signal))]

    df_crack_signal['BOUND_5P_VAL'] = [df_crack_signal.MACD_VAL[:i].quantile(q=0.05) for i in range(1, len(df_crack_signal)+1)]
    df_crack_signal['BOUND_95P_VAL'] = [df_crack_signal.MACD_VAL[:i].quantile(q=0.95) for i in range(1, len(df_crack_signal)+1)]
    
    
    # ----------------------------------------------------------- 2. MOMENTUM ----------------------------------------------------------- #
    df_crack_signal['MT_3_VAL'] = [0]*3 + [1 if df_crack_signal.CRACK_VAL[i]-df_crack_signal.CRACK_VAL[i-3]>0
                                                              else -1 if df_crack_signal.CRACK_VAL[i]-df_crack_signal.CRACK_VAL[i-3]<0 
                                                              else 0 for i in range(3, len(df_crack_signal))]
    df_crack_signal['MT_5_VAL'] = [0]*5 + [1 if df_crack_signal.CRACK_VAL[i]-df_crack_signal.CRACK_VAL[i-5]>0
                                                              else -1 if df_crack_signal.CRACK_VAL[i]-df_crack_signal.CRACK_VAL[i-5]<0 
                                                              else 0 for i in range(5, len(df_crack_signal))]

    df_crack_signal['SUM_MT_VAL'] = df_crack_signal['MT_3_VAL'] + df_crack_signal['MT_5_VAL']

    df_crack_signal['CVR_P_MT_VAL'] = [0]+[1 if df_crack_signal.SUM_MT_VAL[i]>0 and df_crack_signal.SUM_MT_VAL[i-1]<0 # 상승 전환점
                                              else -1 if df_crack_signal.SUM_MT_VAL[i]<0 and df_crack_signal.SUM_MT_VAL[i-1]>0 # 하락 전환점 
                                              else 0 for i in range(1, len(df_crack_signal))]
    
    
    # ------------------------------------------------------------- 3. RSI ------------------------------------------------------------- #
    df_crack_signal['CHANGE_VAL'] = df_crack_signal.CRACK_VAL.diff(1)
    df_crack_signal['GAIN_VAL'] = df_crack_signal.CHANGE_VAL.apply(lambda x: x if x>=0 else 0)
    df_crack_signal['LOSS_VAL'] = df_crack_signal.CHANGE_VAL.apply(lambda x: abs(x) if x<0 else 0)

    df_crack_signal['AVG_GAIN_VAL'] = df_crack_signal.GAIN_VAL.rolling(15).mean()
    df_crack_signal['AVG_LOSS_VAL'] = df_crack_signal.LOSS_VAL.rolling(15).mean()

    df_crack_signal['RS_VAL'] = df_crack_signal.AVG_GAIN_VAL/df_crack_signal.AVG_LOSS_VAL

    df_crack_signal['RSI_VAL'] = [100 if df_crack_signal.AVG_LOSS_VAL[i]==0 
                               else 100-(100/(1+df_crack_signal.RS_VAL[i])) for i in range(len(df_crack_signal))]

    df_crack_signal['CVR_P_RSI_VAL'] = df_crack_signal.RSI_VAL.apply(lambda x: 1 if x<30 else -1 if x>70 else 0)
    
    
    # ---------------------------------------- MACD + MOMENTUM + RSI 집계 후 저장 ---------------------------------------- #
    df_crack_signal['CVR_P_VAL'] = 2*df_crack_signal.CVR_P_MACD_VAL + df_crack_signal.CVR_P_MT_VAL + df_crack_signal.CVR_P_RSI_VAL # MACD signal에 가중치
    df_crack_signal['CVR_P_VAL_DIREC'] = df_crack_signal.CVR_P_VAL.apply(lambda x: -1 if x<=-2 else 1 if x>=2 else 0)
    
    df_crack_signal['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S') # 데이터 업데이트 날짜, 시간 추가

    return df_crack_signal



def crack_adj_half_m_pred(pred_date): 
    '''
    예측 시점의 일별 예측 데이터를 불러와서 반월 평균 예측값을 만들고 시그널 데이터 기반 보정
    
        Args:
            pred_date(str): YYYY-mm-dd (예측 시점)
        Returns:
            pandas.DataFrame
    '''
    
    print(f'******************** {pred_date} HALF MONTH PREDICTION RESULT ********************')
    # 예측 시점까지의 시그널 데이터 가져오기 
    # (함수가 실행되면 예측 시점의 시그널 데이터를 DB에 적재)
    #df_signal = dbh.select_from_real_crack_signal()[['DATE', 'MACD_VAL', 'BOUND_5P_VAL', 'BOUND_95P_VAL', 'CVR_P_VAL', 'CVR_P_VAL_DIREC']]
    df_signal = create_crack_signal(pred_date)[['DATE', 'MACD_VAL', 'BOUND_5P_VAL', 'BOUND_95P_VAL', 'CVR_P_VAL', 'CVR_P_VAL_DIREC']]
    
    # 예측 시점 이후 6반월의 예측값만 불러와서 (TARGET_PERIOD = 1~6) 모델별로 분리
    past_pred_daily = dbh.select_from_crack_pred_daily()
    past_pred_daily['MDL_NM'] = past_pred_daily.MDL_NM.apply(lambda x: 'INF' if x !='DAR' else x)

    past_pred_daily = past_pred_daily.query('TARGET_PERIOD>=1 & TARGET_PERIOD<=6')
    past_inf_pred_daily = past_pred_daily[past_pred_daily.MDL_NM=='INF']
    past_dar_pred_daily = past_pred_daily[past_pred_daily.MDL_NM=='DAR']

    # 모델 별 예측 시점 기준 최근 14일 일별 예측값만 불러오기 (예측 시점의 일별 예측값이 없는 경우 대비)
    inf_recent_date_lst = sorted(past_inf_pred_daily[past_inf_pred_daily.PRED_DATE<=pred_date].PRED_DATE.unique())[-14:] 
    dar_recent_date_lst = sorted(past_dar_pred_daily[past_dar_pred_daily.PRED_DATE<=pred_date].PRED_DATE.unique())[-14:] 

    past_inf_pred_daily = past_inf_pred_daily.query("PRED_DATE in @inf_recent_date_lst")
    past_dar_pred_daily = past_dar_pred_daily.query("PRED_DATE in @dar_recent_date_lst")

    # 일별 예측값 반월 평균하여 반월 예측값 생성
    past_inf_pred_half_m = past_inf_pred_daily.groupby(['PRED_DATE', 'TARGET_HALF_M']).mean().reset_index()
    past_dar_pred_half_m = past_dar_pred_daily.groupby(['PRED_DATE', 'TARGET_HALF_M']).mean().reset_index()

    
    # 시그널기반 보정이 한 번 일어나면, 이후 시그널 발생 여부 상관 없이 14일 동안 연속으로 보정하기 때문에
    # 예측 시점 이전 14일 동안 보정이 일어났는지 확인해야 함
    
    # ---------------------------------------- Informer 보정여부 확인하여 보정값 산출 ---------------------------------------- #
    inf_adj = False
    for past_date in past_inf_pred_half_m.PRED_DATE.unique():
        past_signal = df_signal.query("DATE==@past_date").reset_index(drop=True)
        past_signal_dict = past_signal.to_dict('records')[0]
        past_inf_tmp = past_inf_pred_half_m.query("PRED_DATE==@past_date").reset_index(drop=True)

        if past_signal_dict['CVR_P_VAL_DIREC'] != 0: # 집계 Convserion Point로 시그널이 잡힌 경우
            # MACD 변화 분포 누적 상위/하위 5% (급등락에 대해서만 Signal로 파악하기 위함)
            print('-------------', past_date, '-------------\n     > INF 시그널 잡힘')
            if (past_signal_dict['MACD_VAL']<past_signal_dict['BOUND_5P_VAL']) or \
                    (past_signal_dict['MACD_VAL']>past_signal_dict['BOUND_95P_VAL']):
                print('     > MACD 변화 분포 상위/하위 5% 이내')
                # INFORMER 보정 여부
                if np.sign(past_inf_tmp.CRACK_VAL.tolist()[1]-past_inf_tmp.CRACK_VAL.tolist()[0]) == past_signal_dict['CVR_P_VAL_DIREC']: 
                    inf_adj = True
                    print('     > 예측값과 시그널 방향 일치\n--------------- 보정 O --------------- \n')

                else: print('     > 예측값과 시그널 방향 불일치\n--------------- 보정 X ---------------\n')
            else: print('     > MACD 변화 분포 상위/하위 5% 초과\n--------------- 보정 X --------------- \n')

    # 예측 시점 반월 예측값 보정 결과 정리 
    # 예측 시점 기준 일별 예측 가장 최신 예측값으로 (예측 시점의 일별 예측값 없는 경우 대비)
    inf_recent_date = sorted(past_inf_pred_half_m.PRED_DATE.unique())[-1] 
    inf_org_val = past_inf_pred_half_m.query("PRED_DATE==@inf_recent_date").reset_index(drop=True).CRACK_VAL.tolist()
    if inf_adj: # 보정 해야하는 경우
        # 예측 시점 기준 가장 최근 일별 예측값 (예측 시점의 일별 예측값 없는 경우 대비)
        # 보정을 위해 T10-30 모델의 예측값만을 가지고 반월 평균 값 생성
        inf_tmp_daily = past_inf_pred_daily.query("PRED_DATE==@inf_recent_date") 
        inf_tmp_daily = inf_tmp_daily.query('PRED_TARGET_POINT.str.contains("T10|T20|T30")', engine='python')
        inf_tmp_half_m = inf_tmp_daily.groupby('TARGET_HALF_M').mean().reset_index()

        # 생성된 반월 예측값 중 첫 두 반월 예측값의 기울기로 6반월 예측값 모두 생성
        tmp_slope = inf_tmp_half_m.CRACK_VAL.tolist()[1] - inf_tmp_half_m.CRACK_VAL.tolist()[0] 
        inf_adj_val = [inf_tmp_half_m.CRACK_VAL.tolist()[0]]
        while len(inf_adj_val) < 6:
            inf_adj_val.append(inf_adj_val[-1]+tmp_slope)

    else: inf_adj_val = inf_org_val # 보정이 일어나지 않는 경우 


    # ---------------------------------------- DeepAR 보정여부 확인하여 보정값 산출 ---------------------------------------- #
    dar_adj = False
    for past_date in past_dar_pred_half_m.PRED_DATE.unique(): # 예측 시점 기준 일별 예측 가장 최신 값
        past_signal = df_signal.query("DATE==@past_date").reset_index(drop=True)
        past_signal_dict = past_signal.to_dict('records')[0]
        past_dar_tmp = past_dar_pred_half_m.query("PRED_DATE==@past_date").reset_index(drop=True)

        if past_signal_dict['CVR_P_VAL_DIREC'] != 0: # 집계 Convserion Point로 시그널이 잡힌 경우
            # MACD 변화 분포 누적 상위/하위 5% (급등락에 대해서만 Signal로 파악하기 위함)
            print('-------------', past_date, '-------------\n     > DAR 시그널 잡힘')
            if (past_signal_dict['MACD_VAL']<past_signal_dict['BOUND_5P_VAL']) or \
                    (past_signal_dict['MACD_VAL']>past_signal_dict['BOUND_95P_VAL']):
                print('     > MACD 변화 분포 상위/하위 5% 이내')
                # DeepAR 보정 여부
                if np.sign(past_dar_tmp.CRACK_VAL.tolist()[1]-past_dar_tmp.CRACK_VAL.tolist()[0]) == past_signal_dict['CVR_P_VAL_DIREC']: 
                    dar_adj = True
                    print('     > 예측값과 시그널 방향 일치\n--------------- 보정 O --------------- \n')

                else: print('     > 예측값과 시그널 방향 불일치\n--------------- 보정 X ---------------\n')
            else: print('     > MACD 변화 분포 상위/하위 5% 초과\n--------------- 보정 X --------------- \n')

    # 예측 시점 반월 예측값 보정 결과 정리 
    # 예측 시점 기준 일별 예측 가장 최신 예측값으로 (예측 시점의 일별 예측값 없는 경우 대비)
    dar_recent_date = sorted(past_dar_pred_half_m.PRED_DATE.unique())[-1]
    dar_org_val = past_dar_pred_half_m.query("PRED_DATE==@dar_recent_date").reset_index(drop=True).CRACK_VAL.tolist()
    if dar_adj: # 보정 해야하는 경우
        # 예측 시점 기준 가장 최근 일별 예측값 (예측 시점의 일별 예측값 없는 경우 대비)
        # 보정을 위해 T10-30 모델의 예측값만을 가지고 반월 평균 값 생성
        dar_tmp_daily = past_dar_pred_daily.query("PRED_DATE==@dar_recent_date") 
        dar_tmp_daily = dar_tmp_daily.query('PRED_TARGET_POINT.str.contains("T10|T20|T30")', engine='python')
        dar_tmp_half_m = dar_tmp_daily.groupby('TARGET_HALF_M').mean().reset_index()

        # 생성된 반월 예측값 중 첫 두 반월 예측값의 기울기로 6반월 예측값 모두 생성
        tmp_slope = dar_tmp_half_m.CRACK_VAL.tolist()[1] - dar_tmp_half_m.CRACK_VAL.tolist()[0] 
        dar_adj_val = [dar_tmp_half_m.CRACK_VAL.tolist()[0]]
        while len(dar_adj_val) < 6:
            dar_adj_val.append(dar_adj_val[-1]+tmp_slope)

    else: dar_adj_val = dar_org_val # 보정이 일어나지 않는 경우 


    # 최종 보정 결과
    target_half_m = sorted(set([tmp_date[:-3]+'_1H' if tmp_date[-2:] < '16' else tmp_date[:-3]+'_2H' \
                       for tmp_date in pd.bdate_range(start = pred_date, periods=70).strftime('%Y-%m-%d')])) # 예측 시점 부터 70일 Bdate에 상응하는 반월 리스트
    target_half_m = target_half_m[1:7] # 예측 시점 이후 6반월 (예측시점의 반월 포함 X)
    target_half_m

    pred_adj_half_m = pd.DataFrame({'PRED_DATE': [pred_date]*6, 'TARGET_HALF_M': target_half_m, 
                 'INF_ORG_VAL': inf_org_val, 'DAR_ORG_VAL': dar_org_val, 
                  'INF_ADJ_VAL': inf_adj_val, 'DAR_ADJ_VAL': dar_adj_val,
                 'UPDATE_DATE': datetime.today().strftime('%Y-%m-%d %H:%M:%S')})

    return pred_adj_half_m



def crack_ens_half_m_pred(pred_date): 
    '''
    예측시점에서의 보정까지 완료된 반월 예측값을 생성하고 (함수 crack_adj_half_m_pred 생성)
    그 결과 활용하여 앙상블 모델 학습/예측한 뒤 최종 반월 예측값 생성
    
        Args:
            pred_date(str): YYYY-mm-dd (예측 시점)
        Returns:
            pandas.DataFrame
    '''
    set_ver_q = get_set_ver_q(pred_date)
    
    # 크랙 실제 반월 값
    real_crack_daily = dbh.select_from_target_crack()[['DATE', 'CRACK_VAL']]
    real_crack_daily = real_crack_daily[real_crack_daily.DATE<=pred_date]
    real_crack_daily['TARGET_HALF_M'] = real_crack_daily.DATE.apply(lambda x: x[:-3]+'_1H' if x[-2:]<'16' else x[:-3]+'_2H')
    real_crack_half_hm = real_crack_daily.groupby('TARGET_HALF_M').mean().reset_index()
    real_crack_half_hm = real_crack_half_hm.iloc[:len(real_crack_half_hm)-1]
    
    pred_date_hm = pred_date[:-3]+'_1H' if pred_date[-2:]<'16' else pred_date[:-3]+'_2H'
    next_date = pd.bdate_range(start=pred_date, periods=2)[-1].strftime('%Y-%m-%d')
    next_date_hm = next_date[:-3]+'_1H' if next_date[-2:]<'16' else next_date[:-3]+'_2H'

    # pred_date이 반월 마지막 날일 때 해당 반월 실제값 모두 존재하므로 해당 반월까지 반월 평균값 가져올 수 있음
    # pred_date이 반월 마지막 날이 아닐 때, 해당 반월 실제값 모두 존재하지 않으므로 이전 반월의 평균값까지 가져오도록 함
    if pred_date_hm < next_date_hm: 
        real_crack_half_hm = real_crack_half_hm.iloc[:len(real_crack_half_hm)]
    else: 
        real_crack_half_hm = real_crack_half_hm.iloc[:len(real_crack_half_hm)-1]

    
    # 보정까지 끝난 예측시점의 반월예측값 생성
    pred_half_m_rslt =  crack_adj_half_m_pred(pred_date)
    pred_half_m_rslt = pred_half_m_rslt[pred_half_m_rslt.columns[:-1]] # UPDATE_DATE 컬럼 제거

      # 앙상블 모델에 활용할 데이터 셋 생성
    ens_dataset = dbh.select_from_crack_pred_ens_half_m()[['PRED_DATE', 'TARGET_HALF_M', 'INF_ADJ_VAL', 'DAR_ADJ_VAL']]
    ens_dataset = ens_dataset[ens_dataset.PRED_DATE < pred_date][['PRED_DATE', 'TARGET_HALF_M', 'INF_ADJ_VAL', 'DAR_ADJ_VAL']]
    ens_dataset = pd.concat((ens_dataset, pred_half_m_rslt[['PRED_DATE', 'TARGET_HALF_M', 'INF_ADJ_VAL', 'DAR_ADJ_VAL']]))
    ens_dataset['INF_ADJ_DIFF'] = ens_dataset.INF_ADJ_VAL.mean() - ens_dataset.INF_ADJ_VAL
    ens_dataset['DAR_ADJ_DIFF'] = ens_dataset.DAR_ADJ_VAL.mean() - ens_dataset.DAR_ADJ_VAL

    # MOPJ & Brent shift 변수 추가
    df_mopj = dbh_mopj.select_from_target()[['DATE', 'MOPJ']]
    df_mopj = df_mopj[df_mopj.DATE<=pred_date]
    df_mopj['TARGET_HALF_M'] = df_mopj.DATE.apply(lambda x: x[:-3]+'_1H' if x[-2:]<'16' else x[:-3]+'_2H')
    df_mopj_hm = df_mopj.groupby('TARGET_HALF_M').mean().reset_index()

    df_brent = dbh.select_from_target_brent()[['DATE', 'BRENT_VAL']]
    df_brent = df_brent[df_brent.DATE<=pred_date]
    df_brent['TARGET_HALF_M'] = df_brent.DATE.apply(lambda x: x[:-3]+'_1H' if x[-2:]<'16' else x[:-3]+'_2H')
    df_brent_hm = df_brent.groupby('TARGET_HALF_M').mean().reset_index()

    if pred_date_hm < next_date_hm: 
        df_mopj_hm = df_mopj_hm.iloc[:len(df_mopj_hm)]
        df_brent_hm = df_brent_hm.iloc[:len(df_brent_hm)]
    else: 
        df_mopj_hm = df_mopj_hm.iloc[:len(df_mopj_hm)-1]
        df_brent_hm = df_brent_hm.iloc[:len(df_brent_hm)-1]

    # shifted brent mopj 추가
    df_shifted_brent_mopj = ens_dataset[['TARGET_HALF_M']].drop_duplicates().sort_values(by='TARGET_HALF_M').reset_index(drop=True)
    df_shifted_brent_mopj['SHIFTED_BRENT'] = df_brent_hm[['BRENT_VAL']].tail(len(df_shifted_brent_mopj)).reset_index(drop=True)
    df_shifted_brent_mopj['SHIFTED_MOPJ'] = df_mopj_hm[['MOPJ']].tail(len(df_shifted_brent_mopj)).reset_index(drop=True)
    ens_dataset = pd.merge(ens_dataset, df_shifted_brent_mopj, on='TARGET_HALF_M', how='left')

    
    # 앙상블 Training Set 생성 (예측 시점의 예측값 제외한 반월 예측값)
    ens_train_set = ens_dataset[ens_dataset.PRED_DATE<pred_date]
    ens_train_set = pd.merge(ens_train_set, real_crack_half_hm, on='TARGET_HALF_M', how='left') # y_train으로 활용될  Crack 실제 반월 평균 값

    # 미래 시점에 Crack 실제 반월 평균 값이 없는 경우 해당일자에 예측한 DAR 보정 값으로 대체
    ens_train_set['CRACK_VAL'] = [ens_train_set.DAR_ADJ_VAL[i] if np.isnan(ens_train_set.CRACK_VAL[i]) 
                                else ens_train_set.CRACK_VAL[i]  for i in range(len(ens_train_set))]
    ens_train_set = ens_train_set.set_index(['PRED_DATE', 'TARGET_HALF_M']) 
    # X_train, y_train으로 나누어 주기
    X_train = ens_train_set[ens_train_set.columns[:-1]].iloc[-180:]#.reset_index(drop=True)
    y_train = ens_train_set[['CRACK_VAL']].iloc[-180:].reset_index(drop=True)

    # 앙상블 Test Set 생성 (실제 Crack값(y_test) 없이 X_test만 생성)
    X_test = ens_dataset[ens_dataset.PRED_DATE==pred_date]#.reset_index(drop=True)
    X_test = X_test.set_index(['PRED_DATE', 'TARGET_HALF_M']) 
    
    
    # 앙상블 모델 (CatBoostRegressor) Fitting
    model = cb.CatBoostRegressor(loss_function='RMSE',
                              random_state=2022,
                             iterations=150,
                             learning_rate=0.1,
                             depth=10,
                             l2_leaf_reg=6,
                             min_data_in_leaf=5,
                             border_count=64)
    train_dataset = cb.Pool(X_train, y_train)
    model.fit(train_dataset)
    
    
    pred = model.predict(X_train.iloc[-6*10:]) # 직전 10일 예측값을 valid set으로 
    actual = np.array(y_train.CRACK_VAL.iloc[-6*10:])

    # train loss
    mse = sum((np.array(actual)-pred)**2)/len(pred)
    rmse = np.sqrt(mse)
    
    # 앙상블 모델 예측값을 추가하여 최종 반월 예측값 테이블 생성
    pred_half_m_rslt['ENS_ADJ_VAL'] = model.predict(X_test)
    pred_half_m_rslt['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    
    
    return pred_half_m_rslt





##############################################################################################################################################
# ##                                                                실행코드                                                                ###
# #############################################################################################################################################

pred_date_list = crack_half_m_pred_date_list()
print(pred_date_list)
if len(pred_date_list)>0:
    for pred_date in pred_date_list:
        # 예측 시점의 시그널 데이터를 생성하고 DB 적재
        df_signal = create_crack_signal(pred_date)
        dbh.insert_into_real_crack_signal(df_signal[df_signal.DATE==pred_date]) # 예측 시점에 새로 만들어진 Signal, DB 저장


        # 예측 시점 반월 예측값 생성하고 DB 적재
        pred_half_m_rslt = crack_ens_half_m_pred(pred_date)
        dbh.insert_into_crack_pred_ens_half_m(pred_half_m_rslt)



    
