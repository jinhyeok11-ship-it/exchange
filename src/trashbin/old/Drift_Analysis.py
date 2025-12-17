# -*- coding: utf-8 -*-
import os
import torch
import glob
import pandas as pd
import numpy as np
import dlp
import sys
import matplotlib.pyplot as plt
import datetime
from datetime import datetime as dt
from pandas.tseries.offsets import BDay
from scipy.stats import pearsonr

path_RAW = dlp.dataset_paths['RAW']+'/data/'               # datasets : 환율 target
path_prep = dlp.dataset_paths['PREP']+'/data/'
path_FS = path_prep+'fs/'
path_prep_d = dlp.dataset_paths['PREP_D']+'/data/'
path_target = path_prep+'target/'

# 변수의 저장 위치 불러오기
def get_input_df(date, m, d_yn):
    """
    date : 불어올 csv의 버전
    m : M+1/M+4 모델 구분
    d_yn :계발계 운영계 구분
    """
    if d_yn == 'd': #계발계
        df_input = pd.read_csv('{}prep/DONE{}/df_input_{}_v{}.csv'.format(path_prep_d, date, m, date), index_col=0)
    else :
        df_input = pd.read_csv('{}prep/DONE{}/df_input_{}_v{}.csv'.format(path_prep, date, m, date), index_col=0)
    
    #중복 제거
    df_input = df_input.drop_duplicates()
    df_input.index.rename('DATE', inplace=True)
    df_input = df_input.reset_index()
    
    return df_input

# ======================================================================================================================================
# 1. Prediction Drift
def get_pred_summary(pred_df, mdl_nm, start_dt, end_dt):
    '''
    ------------------------------------------------------------------------------------------------------------------
    [모델 예측값의 Prediction Drift 항목 4가지를 예측수행일 기준으로 계산하는 함수]
    1. parameter
        - pred_df : 예측값 DataFrame
        - mdl_nm  : 모델명 기입 (예. 'PRO M+1')
        - start_dt: Drift 분석 시작일
        - end_dt  : Drift 분석 종료일
    
    2. output
        - df_result : 최종 Prediction Drift 결과 DataFrame
  
    3. 중간 과정 설명
        1) 예측수행일(DATE)별로 Prediction Drift 기준 4가지를 계산
          (조건 A) VAR         : 당일 예측값 Seq의 분산
          (조건 B) VAR_DIFF    : 당일 예측값 Seq의 분산 - 전일 예측값 Seq의 분산
          (조건 C) D1_DIFF_MAX : 당일 예측값 Seq의 일별 변화량 중 가장 큰 변화량의 절댓값
          (조건 D) CORR        : 당일 예측값 Seq와 전일 예측값 Seq의 Corr
        2) 예측수행일 별 Prediction Drift 결과 데이터 return
    ------------------------------------------------------------------------------------------------------------------
    '''
    df_input = pred_df[pred_df['MODEL_NM'] == mdl_nm].reset_index(drop=True)
    df_input = df_input[(df_input.DATE>=start_dt) & (df_input.DATE<=end_dt)]
    #날짜, 조건  A, 조건 c,  조건 D 
    dt_list, var_list, diff_max_list, corr_list = [], [], [], []

    for date in df_input[df_input.DATE>=start_dt].DATE.unique():
        
        df_temp = df_input[df_input.DATE==date][['DATE', 'PRED_TARGET_DATE', 'PRED_VAL']].reset_index(drop=True)

        dt_list.append(date)
        
        #예측값 분산
        pred_var = df_temp['PRED_VAL'].var()
        var_list.append(pred_var)
        
        #D1_DIFF_MAX
        df_temp['D1_SHIFT'] = df_temp['PRED_VAL'].shift(1)
        df_temp['D1_DIFF'] = np.abs(df_temp['PRED_VAL'] - df_temp['D1_SHIFT'])
        diff_max = df_temp['D1_DIFF'].max()
        diff_max_list.append(diff_max)
        
        #corr 사용XXX (사용시 코드 수정 필요 전날 현재 CORR)
        df_pred = df_temp['PRED_VAL']
        df_pred_old = df_input[df_input.DATE==start_dt]['PRED_VAL'] # 수정 필요 구간
        
        corr, _ = pearsonr(df_pred, df_pred_old)
        corr_list.append(corr)
        start_dt = date

#     결과물 산출
    df_result = pd.DataFrame({'DATE':dt_list, 'VAR':var_list, 'D1_DIFF_MAX':diff_max_list, 'CORR':corr_list})
    #VAR_Diff
    df_result['VAR_SHIFT'] = df_result['VAR'].shift(1)
    df_result['VAR_DIFF'] = df_result['VAR'] - df_result['VAR_SHIFT']
    df_result['MODEL_NM'] = mdl_nm
    df_result = df_result[['DATE', 'MODEL_NM', 'VAR', 'VAR_DIFF', 'D1_DIFF_MAX', 'CORR']]
    
    return df_result

# ======================================================================================================================================
# 2. Data Drift
def get_iqr_df(df_input, pred_df, meta_df, mdl_nm, start_dt, end_dt, test_len, train_period = '', data_drift_cutoff=0.5, df_pd_detail_old = pd.DataFrame(),  df_pd_detail_yn="N" ):
    '''
    ------------------------------------------------------------------------------------------------------------------
    [모델 중요변수의 Data Drift 기준을 계산하고 예측수행일, 변수 기준으로 Data Drift 상세 테이블 산출하는 함수]
    1. parameter
        - df_input: 중요변수 DataFrame
        - pred_df : 예측값 DataFrame
        - meta_df : META DataFrame
        - mdl_nm  : 모델명 기입 (예. 'PRO M+1')
        - start_dt: Drift 분석 시작일
        - end_dt  : Drift 분석 종료일
        - test_len : 모델의 예측 구간 길이 (Informer 모델의 경우, seq_len 길이와 test_len 길이가 달라짐)
        - train_period : 재학습 기간 고정 여부
            1) 'Y' = 재학습 기간이 고정되는 모델의 경우(Informer 등)
            2) 'N' = 재학습이 매일 실행되어 재학습 기간이 고정되지 않는 모델의 경우 (Prophet)
        - data_drift_cutoff (default=0.5) : Train의 IQR*3 분포 대비해서 Test 구간의 벗어난 지점의 비율 cut-off
           (예. PRO M+1 모델의 경우(test_len=20), Train의 IQR*3 범위를 벗어난 Test 구간의 지점이 10개 이상인 경우 해당 변수를 data drift 발생했다고 지정)
        - df_pd_detail_old = Drift를 구하는 과정 중 '지난 10일 동안 모니터링 '상' 횟수' 변수 생성 시에 지난 10일에 대한 drift 결과를 받아 오기 위해
        - df_pd_detail_yn = df_pd_detail_old 필요여부(daily drift 산출 시 "Y",cut-off 산출 시 "N" )
                       
    
    2. output
        - df_final : 최종 Data Drift 상세(변수별) 결과 DataFrame
  
    3. 중간 과정 설명 (변수별 계산)
        1) 학습 구간과 예측 구간을 분리
        2) 학습 데이터와 예측 데이터 각각 기초 통계 (MEAN, STD, Q1, Q2, Q3, 최빈값 등) 계산
        3) 예측 구간과 해당 시점의 예측값과의 Corr 계산 (CORR_WITH_PRED)
        4) 예측 구간의 각 포인트가 Train의 극단치(IQR*3) 범위를 넘는 시점이 몇 개인지 count (DATA_DRIFT_COUNT)
        5) 예측 구간의 이상치(IQR*1.5) 비율 계산 (TEST_OUTLIER_RATIO)
        6) 예측 구간의 최빈값 비율 계산 (TEST_MODE_RATIO)
        7) Drift 발생 혹은 예측 구간 내 문제 발생 원인 상세 기입 (중복 입력될 수 있음)
           (1) '학습-예측 분포 변화 탐지' : DATA_DRIFT_COUNT/test_len 값이 data_drift_cutoff(%)를 넘는 변수
           (2) '예측 구간 내 이상치 비율 25% 이상 존재' : 예측 구간 내 이상치 비율 25% 이상 존재하는 변수
           (3) '예측 구간 내 최빈값 비율 75% 이상 존재' : 예측 구간 내 최빈값 비율 75% 이상 존재하는 변수
        8) 모니터링 우선순위
           (1) '상' = 변수 특이사항 발생했고, 예측값과 상관성도 높은 변수 (예측값과의 Corr 절댓값이 0.7 이상)
           (2) '중' = 변수 특이사항 발생했으나, 예측값과 상관성이 높지 않은 변수
           (3) '하' = 문제 없는 변수
        9) 지난 10일 동안 모니터링 '상' 횟수
        10) META 데이터의 SRC1, SRC2, VAR_DESC 정보 합치기
        11) 예측수행일별, 변수별 해당 결과 데이터 return
    ------------------------------------------------------------------------------------------------------------------
    '''
    old_df = pd.DataFrame() #for문에서 결과 누적을 위한 데이터 프레임
    df_pred = pred_df[pred_df['MODEL_NM'] == mdl_nm].reset_index(drop=True) #모델 구분
    iqr_cutoff = 3 #극단치 IQR
    
    #DLN reference 구간
    if pd.to_datetime(start_dt).weekday() == 4: #금요일 여부 확인 
        fri_dt = start_dt
    
    #현재 Cutoff구간에서 데이터가 다 존재하지 않아 일괄 처리함
    #Cutoff 생성시 모든 정보가 한번에 계산되므로 무시
   ##############################################33
    elif df_pd_detail_yn=="Y": 
        
        import_variable= df_input.columns[1:]
        
        #비지니스 데이 기준 전날 변수 리스트
        yesterday_vaiable= df_pd_detail_old[df_pd_detail_old.DATE==(pd.to_datetime(start_dt)-BDay(1)).strftime('%Y-%m-%d')].VAR_NM.tolist()
        
        fri_dt = start_dt #비지니스 데이 기준 전날 변수와 현재 시점의  변수 리스트가 다른 경우 
        
        #  #증요변수 재선정 여부 확인 중요변수 재선정 있을 경우, DLN가 재학습 되기 때문에 그 시점부터 변수 컷오프를 재설정
        if len([col for col in import_variable if col not in yesterday_vaiable])==0 & len([col for col in yesterday_vaiable if col not in import_variable])==0: #비지니스 데이 기준 전날 변수와 현재 시점의  변수 리스트가 같은 경우
            while(1):
                # 금요일 중요변수 재선정 날짜로 이동
                fri_dt = (pd.to_datetime(fri_dt)-BDay(1)).strftime('%Y-%m-%d')
                if pd.to_datetime(fri_dt).weekday()==4:
                    print(fri_dt)
                    break 
        else :
            fix_dt=start_dt # 재학습 되지않는 모델의 reference 고정
    else:
        fri_dt = start_dt
        
    ###########################3
    
    
    for date in df_input[(df_input.DATE>=start_dt) & (df_input.DATE<=end_dt)].DATE:
        
        #reference 정의
        if train_period == 'W': # 주별 재학습이 실행되는 모델
            
            if pd.to_datetime(date).weekday() == 4:
                df_train = df_input[df_input['DATE']<=date][:-test_len]
                fri_dt = date
            else:
                df_train = df_input[df_input['DATE']<=fri_dt][:-test_len]
                
        elif train_period == 'N': # 재학습이 실행되지 않는 모델
            df_train = df_input[df_input['DATE']<=fix_dt][:-test_len]
        else : # 재학습이 매일 실행되는 모델
            df_train = df_input[df_input['DATE']<=date][:-test_len]
            
        #test구간 정의
        df_test = df_input[df_input['DATE']<= date][-test_len:]
        test_dt = str(df_test.DATE.min()) +' ~ ' + str(df_test.DATE.max()) #test구간 정보 기록
        
        # Train-Test 기초통계------------
        df_train_summary = df_train.describe().T.reset_index()
        df_train_summary = df_train_summary.drop(['count'], axis=1)
        df_train_summary.columns = ['VAR_NM', 'TRAIN_MEAN', 'TRAIN_STD', 'TRAIN_MIN', 'TRAIN_Q1', 'TRAIN_Q2', 'TRAIN_Q3', 'TRAIN_MAX']
        
        df_train_summary['TRAIN_IQR_3_LOWER'] = df_train_summary['TRAIN_Q1'] - iqr_cutoff*(df_train_summary['TRAIN_Q3'] - df_train_summary['TRAIN_Q1'])
        df_train_summary['TRAIN_IQR_3_UPPER'] = df_train_summary['TRAIN_Q3'] + iqr_cutoff*(df_train_summary['TRAIN_Q3'] - df_train_summary['TRAIN_Q1'])

        df_test_summary = df_test.describe().T.reset_index()
        df_test_summary = df_test_summary.drop(['count'], axis=1)
        df_test_summary.columns = ['VAR_NM', 'TEST_MEAN', 'TEST_STD', 'TEST_MIN', 'TEST_Q1', 'TEST_Q2', 'TEST_Q3', 'TEST_MAX']

        df_test_summary['DATA_DRIFT_COUNT'] = -1
        df_test_summary['DATE'] = date
        df_test_summary['TEST_DT'] = test_dt
        df_test_summary['TEST_IQR_3_LOWER'] = df_test_summary['TEST_Q1'] - iqr_cutoff*(df_test_summary['TEST_Q3'] - df_test_summary['TEST_Q1'])
        df_test_summary['TEST_IQR_3_UPPER'] = df_test_summary['TEST_Q3'] + iqr_cutoff*(df_test_summary['TEST_Q3'] - df_test_summary['TEST_Q1'])
        
        df_test_summary['TEST_IQR_1.5_LOWER'] = df_test_summary['TEST_Q1'] - 1.5*(df_test_summary['TEST_Q3'] - df_test_summary['TEST_Q1'])
        df_test_summary['TEST_IQR_1.5_UPPER'] = df_test_summary['TEST_Q3'] + 1.5*(df_test_summary['TEST_Q3'] - df_test_summary['TEST_Q1'])
        #-----------------------------------------------------
        # Test 구간 내 최빈값
        df_mode = df_test.mode().head(1).T.reset_index()
        df_mode.columns = ['VAR_NM', 'MODE']
        df_mode['DATE'] = date
        df_test_summary = pd.merge(df_test_summary, df_mode, how='left', on =['VAR_NM','DATE'])
        
        # 예측값과의 Corr
        df_test_pred = df_pred[(df_pred['DATE'] == date)]
        pred_len = len(df_test_pred)
        df_test_ = df_test.iloc[:pred_len,].reset_index(drop=True)      #Informer 모델의 경우 test_len test 구간 길이가 다름
        df_test_with_pred = pd.merge(df_test_, df_test_pred[['PRED_VAL']].reset_index(drop=True), how='left', left_index=True, right_index=True) #예측값과 합침
        
        df_corr = pd.DataFrame(df_test_with_pred.corr().iloc[:-1,])[['PRED_VAL']].reset_index()
        df_corr.columns = ['VAR_NM', 'CORR_WITH_PRED']
        df_corr['DATE'] = date

#         변수 이상여부 체크 -이상치 비율, 최빈값 비율
        df_test_summary = pd.merge(df_test_summary, df_corr, how='left', on =['VAR_NM','DATE'])
        df_test_summary['TEST_OUTLIER_RATIO'] = -1
        df_test_summary['TEST_MODE_RATIO'] = -1
        
        df_cols = df_test.drop(['DATE'], axis=1).columns
        
        for col in df_cols:
            # 기준치 계산
            train_iqr_lower = df_train_summary.loc[df_train_summary['VAR_NM']==col, 'TRAIN_IQR_3_LOWER'].iat[0]
            train_iqr_upper = df_train_summary.loc[df_train_summary['VAR_NM']==col, 'TRAIN_IQR_3_UPPER'].iat[0]
            test_iqr_lower  = df_test_summary.loc[df_test_summary['VAR_NM']==col, 'TEST_IQR_1.5_LOWER'].iat[0]
            test_iqr_upper  = df_test_summary.loc[df_test_summary['VAR_NM']==col, 'TEST_IQR_1.5_UPPER'].iat[0]
            mode_val        = df_test_summary.loc[df_test_summary['VAR_NM']==col, 'MODE'].iat[0]
            
            # 기준치 넘는 관측치 Count          
            iqr_over_cnt       = len(df_test[(df_test[col] < train_iqr_lower) | (df_test[col] > train_iqr_upper)])
            test_outlier_ratio = len(df_test[(df_test[col] < test_iqr_lower) | (df_test[col] > test_iqr_upper)]) / len(df_test)
            #최빈갑의 비율
            test_mode_ratio    = len(df_test[df_test[col] == mode_val]) / len(df_test)
            
            df_test_summary['DATA_DRIFT_COUNT']=np.where(df_test_summary['VAR_NM']==col,iqr_over_cnt,df_test_summary['DATA_DRIFT_COUNT'])
            df_test_summary['TEST_OUTLIER_RATIO']=np.where(df_test_summary['VAR_NM']==col,test_outlier_ratio,df_test_summary['TEST_OUTLIER_RATIO'])
            df_test_summary['TEST_MODE_RATIO']=np.where(df_test_summary['VAR_NM']==col,test_mode_ratio,df_test_summary['TEST_MODE_RATIO'])

#             df_test_summary['DATA_DRIFT_COUNT'][df_test_summary['VAR_NM']== col] = iqr_over_cnt
#             df_test_summary['TEST_OUTLIER_RATIO'][df_test_summary['VAR_NM']== col] = test_outlier_ratio
#             df_test_summary['TEST_MODE_RATIO'][df_test_summary['VAR_NM']== col] = test_mode_ratio

        new_df = pd.merge(df_train_summary, df_test_summary, how ='left', on ='VAR_NM')
#         이전 결과와 결합
        new_df = pd.concat([old_df, new_df])
        old_df = new_df.copy()
    
    # 모델별 열 순서 변경
    new_df['MODEL_NM'] = mdl_nm
    final_cols = ['DATE', 'MODEL_NM', 'VAR_NM', 'TEST_DT', 'TRAIN_IQR_3_LOWER', 'TRAIN_IQR_3_UPPER', 'TRAIN_MEAN', 'TRAIN_STD', 'TRAIN_Q1', 'TRAIN_Q2', 'TRAIN_Q3', 'TEST_IQR_3_LOWER', 'TEST_IQR_3_UPPER', 'DATA_DRIFT_COUNT', 'CORR_WITH_PRED', 'TEST_OUTLIER_RATIO', 'TEST_MODE_RATIO']
    df_result = new_df[final_cols].reset_index(drop=True)
    
    # Drift 발생 혹은 Test 구간 문제 원인 상세 기입 (변수 특이사항)
    df_result['DATA_DRIFT_YN'] = 0
    df_result['DATA_DRIFT_YN']=np.where(((df_result['DATA_DRIFT_COUNT']/test_len) >= data_drift_cutoff),1,df_result['DATA_DRIFT_YN'])
    
    #df_result['DATA_DRIFT_YN'][((df_result['DATA_DRIFT_COUNT']/test_len) >= data_drift_cutoff)] = 1
    
    df_result['COMMENT'] = ''


#     df_result['COMMENT'][(df_result['DATA_DRIFT_COUNT']/test_len) >= data_drift_cutoff] = 'Data Drift 발생'
#     df_result['COMMENT'][df_result['TEST_OUTLIER_RATIO'] >= 0.25] = df_result['COMMENT'] + ', ' + '예측 구간 내 이상치 비율 25% 이상 존재'
#     df_result['COMMENT'][df_result['TEST_MODE_RATIO'] >= 0.75]    = df_result['COMMENT'] + ', ' + '예측 구간 내 최빈값 비율 75% 이상 존재'

    df_result['COMMENT']=np.where((df_result['DATA_DRIFT_COUNT']/test_len) >= data_drift_cutoff, 'Data Drift 발생', df_result['COMMENT'])
    df_result['COMMENT']=np.where(df_result['TEST_OUTLIER_RATIO'] >= 0.25, df_result['COMMENT'] + ', ' + '예측 구간 내 이상치 비율 25% 이상 존재', df_result['COMMENT'])
    df_result['COMMENT']=np.where(df_result['TEST_MODE_RATIO'] >= 0.75, df_result['COMMENT'] + ', ' + '예측 구간 내 최빈값 비율 75% 이상 존재', df_result['COMMENT'])
    
    
    df_result['COMMENT'] = df_result['COMMENT'].apply(lambda x: x.strip(', '))
    
    df_result['ABS_CORR_WITH_PRED'] = abs(df_result['CORR_WITH_PRED'])
    
    # 모니터링 우선순위 구하기
    df_result['RANK_MNTR'] = '하'
    df_result['RANK_MNTR'] =np.where(df_result['COMMENT']!= '','중',df_result['RANK_MNTR'])
    df_result['RANK_MNTR'] =np.where((df_result['COMMENT']!= '') & (df_result['ABS_CORR_WITH_PRED'] >= 0.7),'상',df_result['RANK_MNTR'])

#     df_result['RANK_MNTR'][(df_result['COMMENT']!= '')] = '중'
#     df_result['RANK_MNTR'][(df_result['COMMENT']!= '') & (df_result['ABS_CORR_WITH_PRED'] >= 0.7)]  = '상'


     # 지난 10일 동안 모니터링 '상' 횟수 +Data Drift  횟수
    if df_pd_detail_yn=="Y":
        #daily Drift 계산
        df_result=df_result[df_result.DATE>start_dt]
        new_rank=df_result[["DATE","VAR_NM",'RANK_MNTR','DATA_DRIFT_YN']]
        old_rank=df_pd_detail_old[(df_pd_detail_old['DATE'] <= start_dt)&(pd.to_datetime(df_pd_detail_old['DATE']) >= pd.to_datetime(start_dt) - BDay(10))
                                 ][["DATE","VAR_NM","RANK_MNTR",'DATA_DRIFT_YN']]
        
        df_rank=pd.concat([old_rank,new_rank]).sort_values(['DATE']).reset_index(drop=True)#현재 정보와 기존 정보 결합
        df_rank['RANK_MNTR_SANG'] = 0
        df_rank['DRIFT_RANK_MNTR_SANG']=0
        df_rank['RANK_MNTR_SANG'][df_rank['RANK_MNTR'] == '상'] = 1
        df_rank['DRIFT_RANK_MNTR_SANG'][(df_rank['RANK_MNTR'] == '상')&(df_rank['DATA_DRIFT_YN'] == 1)]=1
        df_rank=df_rank[["DATE","VAR_NM",'RANK_MNTR_SANG','DATA_DRIFT_YN','DRIFT_RANK_MNTR_SANG']]
        
        df_rank_10 = df_rank.groupby(['VAR_NM'], as_index=False)['RANK_MNTR_SANG'].rolling(10).sum().reset_index()  #변수별 상횟수
        df_dirft_10 = df_rank.groupby(['VAR_NM'], as_index=False)['DATA_DRIFT_YN'].rolling(10).sum().reset_index()  #변수별 Drift횟수
        df_drift_rank_10 = df_rank.groupby(['VAR_NM'], as_index=False)['DRIFT_RANK_MNTR_SANG'].rolling(10).sum().reset_index()  #변수별 Drift&상횟수
        
        df_rank_10.columns = ['VAR_NM', 'index', 'RANK_MNTR_10DAYS'] #열이름 변경
        df_dirft_10.columns = ['VAR_NM', 'index', 'DATA_DRIFT_10DAYS'] #열이름 변경
        df_drift_rank_10.columns = ['VAR_NM', 'index', 'DATA_DRIFT_RANK_MNTR_10DAYS'] #열이름 변경
        
        df_rank_10.set_index(keys=['index'], inplace = True)
        df_dirft_10.set_index(keys=['index'], inplace = True)
        df_drift_rank_10.set_index(keys=['index'], inplace = True)
        
        #초반구간 10일 처리 - 중요변수 재선정 이후 변수 리스트가 변경 되기 때문에 Rolling 시 null값으로 존재 하여 cumsum을 통해서 값처리
        null_df_rank_10 = df_rank.groupby(['VAR_NM'], as_index=False)['RANK_MNTR_SANG'].cumsum().reset_index()  
        null_df_dirft_10 = df_rank.groupby(['VAR_NM'], as_index=False)['DATA_DRIFT_YN'].cumsum().reset_index()  
        null_df_drift_rank_10 = df_rank.groupby(['VAR_NM'], as_index=False)['DRIFT_RANK_MNTR_SANG'].cumsum().reset_index()
        #index 처리
        null_df_rank_10.set_index(keys=['index'], inplace = True)
        null_df_dirft_10.set_index(keys=['index'], inplace = True)
        null_df_drift_rank_10.set_index(keys=['index'], inplace = True)
        #열이름 변경
        null_df_rank_10.columns = ['temp']
        null_df_dirft_10.columns = ['temp']
        null_df_drift_rank_10.columns = ['temp']
        
        #10일 상횟수 와 변수 목록과 결합
        df_rank_10=pd.merge(df_rank, df_rank_10[['RANK_MNTR_10DAYS']], how='left', left_index=True, right_index=True)
        df_rank_10=df_rank_10[["DATE","VAR_NM",'RANK_MNTR_10DAYS']]
        df_rank_10=pd.merge(df_rank_10, null_df_rank_10, how='left', left_index=True, right_index=True)
        df_rank_10['RANK_MNTR_10DAYS'][df_rank_10['RANK_MNTR_10DAYS'].isna()]=df_rank_10['temp'][df_rank_10['RANK_MNTR_10DAYS'].isna()]
        df_rank_10=df_rank_10[["DATE","VAR_NM",'RANK_MNTR_10DAYS']]
        
        #10일 Drift 와 변수 목록과 결합
        df_dirft_10=pd.merge(df_rank, df_dirft_10[['DATA_DRIFT_10DAYS']], how='left', left_index=True, right_index=True)
        df_dirft_10=df_dirft_10[["DATE","VAR_NM",'DATA_DRIFT_10DAYS']]
        df_dirft_10=pd.merge(df_dirft_10, null_df_dirft_10, how='left', left_index=True, right_index=True)
        df_dirft_10['DATA_DRIFT_10DAYS'][df_dirft_10['DATA_DRIFT_10DAYS'].isna()]=df_dirft_10['temp'][df_dirft_10['DATA_DRIFT_10DAYS'].isna()]
        df_dirft_10=df_dirft_10[["DATE","VAR_NM",'DATA_DRIFT_10DAYS']]
        
        #10일 Drift & 상 횟수 목록과 결합
        df_drift_rank_10=pd.merge(df_rank, df_drift_rank_10[['DATA_DRIFT_RANK_MNTR_10DAYS']], how='left', left_index=True, right_index=True)
        df_drift_rank_10=df_drift_rank_10[["DATE","VAR_NM",'DATA_DRIFT_RANK_MNTR_10DAYS']]
        df_drift_rank_10=pd.merge(df_drift_rank_10, null_df_drift_rank_10, how='left', left_index=True, right_index=True)
        df_drift_rank_10['DATA_DRIFT_RANK_MNTR_10DAYS'][df_drift_rank_10['DATA_DRIFT_RANK_MNTR_10DAYS'].isna()]=df_drift_rank_10['temp'][df_drift_rank_10['DATA_DRIFT_RANK_MNTR_10DAYS'].isna()]
        df_drift_rank_10=df_drift_rank_10[["DATE","VAR_NM",'DATA_DRIFT_RANK_MNTR_10DAYS']]
        
        
        #Drift 결과와 상횟수 결합
        df_result = pd.merge(df_result, df_rank_10, how='left', on=["DATE","VAR_NM"])
        df_result = pd.merge(df_result, df_dirft_10, how='left', on=["DATE","VAR_NM"])
        df_result = pd.merge(df_result, df_drift_rank_10, how='left', on=["DATE","VAR_NM"])

    else: 
        #cut-off 설정 기간에 대한 계산을 위해
        df_result['RANK_MNTR_SANG'] = 0
        df_result['DRIFT_RANK_MNTR_SANG']=0
        df_result['RANK_MNTR_SANG'][df_result['RANK_MNTR'] == '상'] = 1 
        df_result['DRIFT_RANK_MNTR_SANG'][(df_result['RANK_MNTR'] == '상')&(df_result['DATA_DRIFT_YN'] == 1)]=1
        df_rank=df_result[["DATE","VAR_NM",'RANK_MNTR_SANG','DATA_DRIFT_YN','DRIFT_RANK_MNTR_SANG']]
        
        df_rank_10 = df_rank.groupby(['VAR_NM'], as_index=False)['RANK_MNTR_SANG'].rolling(10).sum().reset_index()  #변수별 상횟수
        df_dirft_10 = df_rank.groupby(['VAR_NM'], as_index=False)['DATA_DRIFT_YN'].rolling(10).sum().reset_index()  #변수별 Drift횟수
        df_drift_rank_10 = df_rank.groupby(['VAR_NM'], as_index=False)['DRIFT_RANK_MNTR_SANG'].rolling(10).sum().reset_index()  #변수별 Drift&상횟수    
        
        df_rank_10.columns = ['VAR_NM', 'index', 'RANK_MNTR_10DAYS'] #열이름 변경
        df_dirft_10.columns = ['VAR_NM', 'index', 'DATA_DRIFT_10DAYS'] #열이름 변경
        df_drift_rank_10.columns = ['VAR_NM', 'index', 'DATA_DRIFT_RANK_MNTR_10DAYS'] #열이름 변경
        
        df_rank_10.set_index(keys=['index'], inplace = True)
        df_dirft_10.set_index(keys=['index'], inplace = True)
        df_drift_rank_10.set_index(keys=['index'], inplace = True)
        
        #초반구간 10일 처리 - 중요변수 재선정 이후 변수 리스트가 변경 되기 때문에 Rolling 시 null값으로 존재 하여 cumsum을 통해서 값처리
        null_df_rank_10 = df_rank.groupby(['VAR_NM'], as_index=False)['RANK_MNTR_SANG'].cumsum().reset_index()  
        null_df_dirft_10 = df_rank.groupby(['VAR_NM'], as_index=False)['DATA_DRIFT_YN'].cumsum().reset_index()  
        null_df_drift_rank_10 = df_rank.groupby(['VAR_NM'], as_index=False)['DRIFT_RANK_MNTR_SANG'].cumsum().reset_index()
        #index 처리
        null_df_rank_10.set_index(keys=['index'], inplace = True)
        null_df_dirft_10.set_index(keys=['index'], inplace = True)
        null_df_drift_rank_10.set_index(keys=['index'], inplace = True)
        #열 이름 변경
        null_df_rank_10.columns = ['temp']
        null_df_dirft_10.columns = ['temp']
        null_df_drift_rank_10.columns = ['temp']
        
        #10일 상횟수 와 변수 목록과 결합
        df_rank_10=pd.merge(df_rank, df_rank_10[['RANK_MNTR_10DAYS']], how='left', left_index=True, right_index=True)
        df_rank_10=df_rank_10[["DATE","VAR_NM",'RANK_MNTR_10DAYS']]
        df_rank_10=pd.merge(df_rank_10, null_df_rank_10, how='left', left_index=True, right_index=True)
        df_rank_10['RANK_MNTR_10DAYS'][df_rank_10['RANK_MNTR_10DAYS'].isna()]=df_rank_10['temp'][df_rank_10['RANK_MNTR_10DAYS'].isna()]
        df_rank_10=df_rank_10[["DATE","VAR_NM",'RANK_MNTR_10DAYS']]
        
       #10일 Drift 와 변수 목록과 결합
        df_dirft_10=pd.merge(df_rank, df_dirft_10[['DATA_DRIFT_10DAYS']], how='left', left_index=True, right_index=True)
        df_dirft_10=df_dirft_10[["DATE","VAR_NM",'DATA_DRIFT_10DAYS']]
        df_dirft_10=pd.merge(df_dirft_10, null_df_dirft_10, how='left', left_index=True, right_index=True)
        df_dirft_10['DATA_DRIFT_10DAYS'][df_dirft_10['DATA_DRIFT_10DAYS'].isna()]=df_dirft_10['temp'][df_dirft_10['DATA_DRIFT_10DAYS'].isna()]
        df_dirft_10=df_dirft_10[["DATE","VAR_NM",'DATA_DRIFT_10DAYS']]
        
        #10일 Drift & 상 횟수 목록과 결합
        df_drift_rank_10=pd.merge(df_rank, df_drift_rank_10[['DATA_DRIFT_RANK_MNTR_10DAYS']], how='left', left_index=True, right_index=True)
        df_drift_rank_10=df_drift_rank_10[["DATE","VAR_NM",'DATA_DRIFT_RANK_MNTR_10DAYS']]
        df_drift_rank_10=pd.merge(df_drift_rank_10, null_df_drift_rank_10, how='left', left_index=True, right_index=True)
        df_drift_rank_10['DATA_DRIFT_RANK_MNTR_10DAYS'][df_drift_rank_10['DATA_DRIFT_RANK_MNTR_10DAYS'].isna()]=df_drift_rank_10['temp'][df_drift_rank_10['DATA_DRIFT_RANK_MNTR_10DAYS'].isna()]
        df_drift_rank_10=df_drift_rank_10[["DATE","VAR_NM",'DATA_DRIFT_RANK_MNTR_10DAYS']]
        
        #Drift 결과와 상횟수 결합
        df_result = pd.merge(df_result, df_rank_10, how='left', on=["DATE","VAR_NM"])
        df_result = pd.merge(df_result, df_dirft_10, how='left', on=["DATE","VAR_NM"])
        df_result = pd.merge(df_result, df_drift_rank_10, how='left', on=["DATE","VAR_NM"])
        
    #변수 상세
    df_result['VAR_NM_remove_'] = df_result['VAR_NM'].apply(lambda x: x.split('_')[0])
    df_result['VAR_ORG_NM'] = df_result['VAR_NM_remove_'].apply(lambda x: x.split('^')[0])
    
    #변수 메타 정보
    df_meta = meta_df[['VAR_NAME', 'SRC1', 'SRC2', 'VAR_DESC']]
    df_result = pd.merge(df_result, df_meta, how='left', left_on = 'VAR_ORG_NM', right_on = 'VAR_NAME')
    df_result = df_result.drop(['VAR_NAME','VAR_ORG_NM','VAR_NM_remove_'], axis=1)

    #예측 값과 Corr 절대값 필요없음으로 삭제
    df_final = df_result.sort_values(['MODEL_NM', 'DATE', 'DATA_DRIFT_YN', 'RANK_MNTR', 'RANK_MNTR_10DAYS', 'ABS_CORR_WITH_PRED'], ascending=[True, True, False, True, False, False])
    df_final = df_final.drop(['ABS_CORR_WITH_PRED'], axis=1)
    
    df_final = df_final[['DATE','MODEL_NM','VAR_NM','TEST_DT',
                        'TRAIN_IQR_3_LOWER','TRAIN_IQR_3_UPPER','TRAIN_MEAN','TRAIN_STD','TRAIN_Q1','TRAIN_Q2','TRAIN_Q3',
                        'TEST_IQR_3_LOWER','TEST_IQR_3_UPPER','DATA_DRIFT_COUNT','CORR_WITH_PRED',
                        'TEST_OUTLIER_RATIO','TEST_MODE_RATIO','DATA_DRIFT_YN','DATA_DRIFT_10DAYS',
                        'COMMENT','RANK_MNTR','RANK_MNTR_10DAYS','DATA_DRIFT_RANK_MNTR_10DAYS','SRC1','SRC2','VAR_DESC']]
    return df_final

def get_data_drift_summary(df_data_drift, mdl_nm, test_len, data_drift_cutoff=0.5):
    '''
    ------------------------------------------------------------------------------------------------------------------
    [get_iqr_df()에서 산출된 Data Drift 상세 테이블 -> 예측 수행일 기준으로, Dataset Drift 테이블을 산출하는 함수]
    1. parameter
        - df_data_drift: 최종 Data Drift 상세(변수별) 결과 DataFrame (get_iqr_df 함수 결과 DF)
        - mdl_nm  : 모델명 기입 (예. 'PRO M+1')
        - test_len : 모델의 예측 구간 길이
        - data_drift_cutoff (=0.5) : Train의 IQR*3 분포 대비해서 Test 구간의 벗어난 지점의 비율 cut-off
          (예. PRO M+1 모델의 경우(test_len=20), Train의 IQR*3 범위를 벗어난 Test 구간의 지점이 10개 이상인 경우 해당 변수를 data drift 발생했다고 지정)
    
    2. output
        - df_result : 최종 Data Drift 결과 DataFrame
  
    3. 중간 과정 설명 
        1) 변수별로 Data Drift 계산된 결과를 DATE별로 Data Drift 발생 변수를 Count
        2) 해당 결과 산출
    ------------------------------------------------------------------------------------------------------------------
    '''
    data_summary_df = df_data_drift[df_data_drift['MODEL_NM'] == mdl_nm]
    df_quantile = pd.DataFrame(data_summary_df.groupby(['DATE'])['DATA_DRIFT_COUNT'].apply(lambda x: x[x>=test_len*data_drift_cutoff].count())).reset_index()

    df_quantile.columns = ['DATE', 'DATA_DRIFT_COUNT']
    df_quantile['MODEL_NM'] = mdl_nm
    
    df_result = df_quantile[['DATE', 'MODEL_NM', 'DATA_DRIFT_COUNT']]
    
    return df_result

def get_multi_data_drift_df_alt(input_dfs, pred_df, meta_df, mdl_nm, fs_start_dt_list, end_dt, test_len, train_period, data_drift_cutoff=0.5):
    '''
    ------------------------------------------------------------------------------------------------------------------
    [get_data_drift_summary()함수에 input되는 테이블을 여러개 입력받아 Datset Drift 테이블 Concat한 최종 테이블을 산출하는 함수]
    1. parameter
        - *input_dfs: 중요변수 세트 입력, 개수 정해져있지 않고 모든 세트 입력 가능 (여러 세트 존재하는 경우에 사용)
        (아래부터는 파라미터명 지정 필수)
        - pred_df: 예측값 DataFrame 
        - meta_df : META DataFrame
        - mdl_nm  : 모델명 기입 (예. 'PRO M+1')
        - fs_start_dt_list: Drift 분석 시작일 list (중요변수 DF 세트 별로 시작일 list로 받아야 함)
        - end_dt  : Drift 분석 종료일
        - test_len : 모델의 예측 구간 길이
        - train_period : 재학습 기간 고정 여부
            1) 'N' = 재학습 기간이 고정되는 모델의 경우(Informer 등)
            2) 'D' = 재학습이 매일 실행되어 재학습 기간이 고정되지 않는 모델의 경우 (Prophet)
        - data_drift_cutoff (default=0.5) : Train의 IQR*3 분포 대비해서 Test 구간의 벗어난 지점의 비율 cut-off
           (예. PRO M+1 모델의 경우(test_len=20), Train의 IQR*3 범위를 벗어난 Test 구간의 지점이 10개 이상인 경우 해당 변수를 data drift 발생했다고 지정)
    
    2. output
        - new_df : 최종 Data Drift 결과 DataFrame
  
    3. 중간 과정 설명 
        1) 중요변수 세트별로 get_iqr_df() 함수 실행
        2) 해당 결과 concat 후 최종 DF 산출
    ------------------------------------------------------------------------------------------------------------------
    '''
    old_df = pd.DataFrame()
    
    for i, df in enumerate(input_dfs):
        
        new_df = get_iqr_df(df, pred_df, meta_df, mdl_nm, fs_start_dt_list[i], end_dt, test_len, train_period = train_period, data_drift_cutoff=data_drift_cutoff)
        new_df = pd.concat([old_df, new_df])
        old_df = new_df.copy()
    
    new_df = new_df.reset_index(drop=True)

    return new_df

def get_multi_data_drift_df(*input_dfs, pred_df, meta_df, mdl_nm, fs_start_dt_list, end_dt, test_len, train_period, data_drift_cutoff=0.5):
    '''
    ------------------------------------------------------------------------------------------------------------------
    [get_data_drift_summary()함수에 input되는 테이블을 여러개 입력받아 Datset Drift 테이블 Concat한 최종 테이블을 산출하는 함수]
    1. parameter
        - *input_dfs: 중요변수 세트 입력, 개수 정해져있지 않고 모든 세트 입력 가능 (여러 세트 존재하는 경우에 사용)
        (아래부터는 파라미터명 지정 필수)
        - pred_df: 예측값 DataFrame 
        - meta_df : META DataFrame
        - mdl_nm  : 모델명 기입 (예. 'PRO M+1')
        - fs_start_dt_list: Drift 분석 시작일 list (중요변수 DF 세트 별로 시작일 list로 받아야 함)
        - end_dt  : Drift 분석 종료일
        - test_len : 모델의 예측 구간 길이
        - train_period : 재학습 기간 고정 여부
            1) 'N' = 재학습 기간이 고정되는 모델의 경우(Informer 등)
            2) 'D' = 재학습이 매일 실행되어 재학습 기간이 고정되지 않는 모델의 경우 (Prophet)
        - data_drift_cutoff (default=0.5) : Train의 IQR*3 분포 대비해서 Test 구간의 벗어난 지점의 비율 cut-off
           (예. PRO M+1 모델의 경우(test_len=20), Train의 IQR*3 범위를 벗어난 Test 구간의 지점이 10개 이상인 경우 해당 변수를 data drift 발생했다고 지정)
    
    2. output
        - new_df : 최종 Data Drift 결과 DataFrame
  
    3. 중간 과정 설명 
        1) 중요변수 세트별로 get_iqr_df() 함수 실행
        2) 해당 결과 concat 후 최종 DF 산출
    ------------------------------------------------------------------------------------------------------------------
    '''
    old_df = pd.DataFrame()
    
    for i, df in enumerate(input_dfs):
        
        new_df = get_iqr_df(df, pred_df, meta_df, mdl_nm, fs_start_dt_list[i], end_dt, test_len, train_period = train_period, data_drift_cutoff=data_drift_cutoff)
        new_df = pd.concat([old_df, new_df])
        old_df = new_df.copy()
    
    new_df = new_df.reset_index(drop=True)

    return new_df

def get_pred_yn_df(pred_summary_df, pred_d_cutoff_a, pred_d_cutoff_b, pred_d_cutoff_c, corr_yn = 'N', pred_d_cutoff_d = None):
    '''
    ------------------------------------------------------------------------------------------------------------------
    [get_pred_summary() 결과 테이블과 Prediction Drift 항목 기준치를 입력받아, Daily Prediction Drift 발생 판단 정보 테이블 산출하는 함수]
    1. parameter
        - pred_summary_df: get_pred_summary() 결과 DataFrame
        - pred_d_cutoff_a  : Prediction Drift A 조건의 Cut-off 값 (당일 예측값 Seq의 분산)
        - pred_d_cutoff_b  : Prediction Drift B 조건의 Cut-off 값 (당일 예측값 Seq의 분산 - 전일 예측값 Seq의 분산)
        - pred_d_cutoff_c  : Prediction Drift C 조건의 Cut-off 값 (당일 예측값 Seq의 일별 변화량 중 가장 큰 변화량의 절댓값)
        - corr_yn : Predction Drift 조건에 전일 예측값 Seq의 Corr를 추가할 것인지 여부 (default = 'N')
        - pred_d_cutoff_d : corr_yn ='Y'인 경우, Prediction Drift D 조건의 Cut-off 값
    
    2. output
        - pred_df : 최종 Prediction Drift 판단 결과 DataFrame
  
    3. 중간 과정 설명
        1) 예측수행일(DATE)별로 Prediction Drift 기준 4가지에 따른 Daily의 Prediction Drift 유무 계산 (PRED_YN_DAILY 컬럼)
          (조건 A) VAR         : 당일 예측값 Seq의 분산
          (조건 B) VAR_DIFF    : 당일 예측값 Seq의 분산 - 전일 예측값 Seq의 분산
          (조건 C) D1_DIFF_MAX : 당일 예측값 Seq의 일별 변화량 중 가장 큰 변화량의 절댓값
          (조건 D) CORR        : 당일 예측값 Seq와 전일 예측값 Seq의 Corr
          -> 해당 조건의 OR 조건으로 하나라도 기준치 벗어났을 경우, PRED_YN_DAILY = 'Y' 입력
        2) 최종 Predcion Drift 판단 결과 DF 산출
    ------------------------------------------------------------------------------------------------------------------
    '''
    
    pred_df = pred_summary_df.copy()
    
    #Pred. Drift
    pred_df['VAR_YN'] = 0
    pred_df['VAR_YN'][pred_df['VAR'] >= pred_d_cutoff_a] = 1

    pred_df['VAR_DIFF_YN'] = 0
    pred_df['VAR_DIFF_YN'][pred_df['VAR_DIFF'] >= pred_d_cutoff_b] = 1

    pred_df['D1_DIFF_MAX_YN'] = 0
    pred_df['D1_DIFF_MAX_YN'][pred_df['D1_DIFF_MAX'] >= pred_d_cutoff_c] = 1
    
    #corr 체크 시 사용
    if corr_yn == 'Y':
        pred_df['CORR_YN'] = 0
        pred_df['CORR_YN'][pred_df['CORR'] <= pred_d_cutoff_d] = 1
        pred_df['PRED_SUM'] = pred_df['VAR_YN'] + pred_df['VAR_DIFF_YN'] + pred_df['D1_DIFF_MAX_YN'] + pred_df['CORR_YN']
    
    else:
        pred_df['PRED_SUM'] = pred_df['VAR_YN'] + pred_df['VAR_DIFF_YN'] + pred_df['D1_DIFF_MAX_YN']


    pred_df['PRED_YN_DAILY'] = 0
    pred_df['PRED_YN_DAILY'][pred_df['PRED_SUM']>=1] = 1 #Drift 발생
    pred_df = pred_df.drop(['PRED_SUM'], axis=1)
    
    return pred_df

# Dataset Drift Cut-off 
def view_data_drift(pred_summary_df, data_summary_df, mdl_nm, corr_yn = 'N', pred_d_cutoff_d = None):
    '''
    ------------------------------------------------------------------------------------------------------------------
    [Prediction & Data Drift 결과로 Dataset Drift Cut-off를 확인하는 함수]
    1. parameter
        - pred_summary_df: get_pred_summary() 결과 DataFrame
        - data_summary_df  : get_data_summary() 결과 DataFrame
        - mdl_nm  : 모델명 기입 (예. 'PRO M+1')
        - corr_yn : Predction Drift 조건에 전일 예측값 Seq의 Corr를 추가할 것인지 여부 (default = 'N')
        - pred_d_cutoff_d : corr_yn ='Y'인 경우, Prediction Drift D 조건의 Cut-off 값
    
    2. output
        - df_dataset_drift : Dataset Drift의 Cutoff를 하나씩 늘려가면서 산출된 count(D.D 발생 & P.D 발생), count(D.D 발생 & P.D 정상) 계산된 DataFrame
        - dataset_cutoff_default : (D.D 발생 & P.D 발생)/((D.D 발생 & P.D 발생)+(D.D 발생 & P.D 정상))의 비율이 1 미만이면서 가장 높은 cutoff 값
  
    3. 중간 과정 설명
        1) get_pred_yn_df() 함수로 Daily Predcion Drift 판단 결과 DF 산출
        2) Dataset Cut-off 하나씩 늘려가면서 count(D.D 발생 & P.D 발생), count(D.D 발생 & P.D 정상) 계산
        3) df_dataset_drift, dataset_cutoff_default 산출
    ------------------------------------------------------------------------------------------------------------------
    '''
    
    data_df = data_summary_df.copy()
    
    #Pred. Drift
    iqr_cutoff = 1.5
    pred_d_cutoff_a, pred_d_cutoff_b, pred_d_cutoff_c = pred_summary_df[['VAR', 'VAR_DIFF', 'D1_DIFF_MAX']].apply(lambda x: x.quantile(0.75) + iqr_cutoff*(x.quantile(0.75)-x.quantile(0.25)), axis=0)
    
    if corr_yn == 'Y':
        pred_df = get_pred_yn_df(pred_summary_df, pred_d_cutoff_a, pred_d_cutoff_b, pred_d_cutoff_c, corr_yn = 'Y', pred_d_cutoff_d = pred_d_cutoff_d)
    else:
        pred_df = get_pred_yn_df(pred_summary_df, pred_d_cutoff_a, pred_d_cutoff_b, pred_d_cutoff_c)
    
    # Pred. & Data Driff
    df_pd_drift_result = pd.merge(pred_df, data_df, how='left', on=['DATE', 'MODEL_NM'])
    
    # Dataset Drift Cut-off 확인
    dd_cutoff, pred_y_cnt, pred_n_cnt = [], [], []
    for i in range(int(df_pd_drift_result.DATA_DRIFT_COUNT.min()), int(df_pd_drift_result.DATA_DRIFT_COUNT.max()+1)):
        dd_cutoff.append(i)
        pred_y_cnt.append(len(df_pd_drift_result[(df_pd_drift_result['DATA_DRIFT_COUNT']>=i) & (df_pd_drift_result['PRED_YN_DAILY']==1)]))
        pred_n_cnt.append(len(df_pd_drift_result[(df_pd_drift_result['DATA_DRIFT_COUNT']>=i) & (df_pd_drift_result['PRED_YN_DAILY']==0)]))
        
    df_dataset_drift = pd.DataFrame({'DATASET_CUTOFF (>=)': dd_cutoff
                    , 'PRED_Y_COUNT': pred_y_cnt
                    , 'PRED_N_COUNT': pred_n_cnt})
    
    df_dataset_drift['PRED_COUNT_RATIO'] = df_dataset_drift['PRED_Y_COUNT']/(df_dataset_drift['PRED_Y_COUNT']+df_dataset_drift['PRED_N_COUNT'])
    
    #RATIO가 1이 넘지 않으면서, 최댓값을 추출
    print(df_dataset_drift[df_dataset_drift['PRED_COUNT_RATIO'] < 1].sort_values(['PRED_COUNT_RATIO'], ascending=False).head(1))   
    dataset_cutoff_default = df_dataset_drift[df_dataset_drift['PRED_COUNT_RATIO'] < 1].sort_values(['PRED_COUNT_RATIO'], ascending=False).head(1).iloc[0,0]
    
    return df_dataset_drift, dataset_cutoff_default



# ======================================================================================================================================
# 3. Performance Drift
def get_perf_drift(target_df, perf_df, mdl_nm, start_dt, end_dt, seq_len):
    '''
    ------------------------------------------------------------------------------------------------------------------
    [target 테이블과 Performance(RMSE) 테이블을 입력받아, Target의 일별 변화율 계산된 DF 산출하는 함수]
    1. parameter
        - target_df: 타겟 테이블
        - perf_df: 성능(RMSE) 테이블
        - mdl_nm  : 모델명 기입 (예. 'PRO M+1')
        - start_dt: Drift 분석 시작일
        - end_dt  : Drift 분석 종료일
        - seq_len : 예측 Seq.의 길이
    
    2. output
        - df_perf_summary : Target 일별 변동성 추가된 Performance DataFrame
  
    3. 중간 과정 설명
        1) 타겟의 일별 변화율 산출, 예측 길이만큼의 일별 변화율(절댓값)의 평균 산출 (타겟 변동성 지표)
        2) 성능과 타겟 테이블 Merge
        3) 최종 DF 산출
    ------------------------------------------------------------------------------------------------------------------
    ''' 
    # target_end_dt = target_df[target_df['DATE']> end_dt].DATE.iloc[seq_len]
    # df_target = target_df[(target_df['DATE']>=start_dt) & (target_df['DATE']<target_end_dt)][['DATE', 'TARGET']].reset_index(drop=True)
    df_target = target_df.copy()
    
    # 타겟 일별 변화율 구하기
    df_target['TARGET_D1_SHIFT'] = df_target['TARGET'].shift(1)
    
    
    df_target['TARGET_DOD'] = 100 * (df_target['TARGET'] - df_target['TARGET_D1_SHIFT'])/df_target['TARGET_D1_SHIFT']
    df_target['TARGET_DOD'] = df_target['TARGET_DOD'].fillna(0)
    
    # seq_len 만큼의 타겟 일별 변화율의 절대값 평균
    df_target['TARGET_DOD_MA'] = abs(df_target['TARGET_DOD']).rolling(seq_len).mean()
    df_target['TARGET_DOD_MA'] = df_target['TARGET_DOD_MA'].shift(-seq_len+1)
    
    df_target['MODEL_NM'] = mdl_nm

    
    df_target = df_target.drop(['TARGET', 'TARGET_D1_SHIFT', 'TARGET_DOD'], axis=1)
    
    # 필요 시점의 타겟 변동성만 추가
    df_performance = perf_df[(perf_df['DATE']>=start_dt) & (perf_df['DATE']<=end_dt)].reset_index(drop=True)
    df_performance = df_performance[df_performance['MODEL_NM']==mdl_nm][['DATE', 'TARGET_DATE_FROM', 'TARGET_DATE_TO', 'RMSE']].reset_index(drop=True)
    
    df_perf_summary = pd.merge(df_target, df_performance, how='left', on='DATE')
    df_perf_summary = df_perf_summary[(df_perf_summary['DATE']>=start_dt)&(df_perf_summary['DATE']<=end_dt)].reset_index(drop=True)    
    
    return df_perf_summary

def get_perf_yn_df(perf_summary_df, mdl_nm, alpha, upper, perf_d_cutoff_a, perf_d_cutoff_b):
    '''
    ------------------------------------------------------------------------------------------------------------------
    [get_perf_drift() 결과 테이블과 Performance Drift 항목 기준치를 입력받아, Daily Prediction Drift 발생 판단 정보 테이블 산출하는 함수]
    1. parameter
        - perf_summary_df: get_perf_drift() 결과 DataFrame
        - mdl_nm  : 모델명 기입 (예. 'PRO M+1')
        - alpha : 타겟 일별 변동성의 Cut-off
          (예. alpha=0.95인 경우, 타겟 일별 변동성 분포 중 상위 95%의 해당 날짜에 타겟 변동성이 있다고 판단)
        - upper : 타겟 변동성 지표의 상위 alpha%에 해당하는 값
          (예. alpha=0.95인 경우, upper는 타겟 변동성 지표 백분위수 95%의 값)
        - perf_d_cutoff_a  : Prediction Drift A 조건(타겟 변동성 있을 때)의 Cut-off 값 (타겟 변동성 존재할 때의 RMSE의 Q3)
        - perf_d_cutoff_b  : Prediction Drift B 조건(타겟 변동성 없을 때)의 Cut-off 값 (타겟 변동성 존재하지 않을 때의 RMSE의 Q3)
    
    2. output
        - perf_df : 최종 Performance Drift 판단 결과 DataFrame
  
    3. 중간 과정 설명
        1) 예측수행일(DATE)별, 타겟 변동성 유무별, 기준치 벗어났는지 Daily Performance Drift 판단 (PERF_YN_DAILY 컬럼)
        2) 최종 Performance Drift 판단 결과 DF 산출
    ------------------------------------------------------------------------------------------------------------------
    '''    

    # Performance Drift
    perf_df = perf_summary_df[perf_summary_df['MODEL_NM']==mdl_nm].reset_index(drop=True)

    perf_df['TARGET_VOLA_YN'] = 0
    perf_df['TARGET_VOLA_YN'][(perf_df['TARGET_DOD_MA'] >= upper)] = 1
    
    perf_df['PERF_YN_DAILY'] = 0
    perf_df['PERF_YN_DAILY'][(perf_df['TARGET_VOLA_YN'] == 1)&(perf_df['RMSE'] >= perf_d_cutoff_a)] = 1 
    perf_df['PERF_YN_DAILY'][(perf_df['TARGET_VOLA_YN'] == 0)&(perf_df['RMSE'] >= perf_d_cutoff_b)] = 1 
    
    return perf_df


# 타겟 일별 변동성 Cut-off를 입력받아서 RMSE 차이를 표로 확인할 수 있게 함
def view_perf_drift(perf_summary_df, mdl_nm, alpha = [0.90, 0.95, 0.99]):
    '''
    ------------------------------------------------------------------------------------------------------------------
    [Performance Drift 결과로 타겟 변동성 Cut-off(alpha)에 따른 RMSE 차이를 확인하는 함수]
    1. parameter
        - perf_summary_df: get_perf_yn_df() 결과 DataFrame
        - mdl_nm  : 모델명 기입 (예. 'PRO M+1')
        - alpha : 타겟 일별 변동성의 Cut-off list (default = [0.90, 0.95, 0.99])
    
    2. output
        - df_result : alpha에 따른 타겟 변동성 유/무 그룹의 RMSE Q3 확인 DF
  
    3. 중간 과정 설명
        1) alpha별로 타겟 변동성 유/무 그룹의 Q3 계산
        2) 해당 결과 DF 산출
    ------------------------------------------------------------------------------------------------------------------
    '''
    perf_df = perf_summary_df.copy()
    df_result = pd.DataFrame(columns = ['MODEL_NM', 'TARGET 변동성 CUT-OFF', 'TARGET_VOLA_Y', 'TARGET_VOLA_N'])
    for i in alpha:
        upper = perf_df['TARGET_DOD_MA'].quantile(i)
        perf_df['TARGET_VOLA_YN'] = 0
        perf_df['TARGET_VOLA_YN'][(perf_df['TARGET_DOD_MA'] >= upper)] = 1
#         변동성 그룹에 따라 Cutoff 산출
        cutoff_vola_y = perf_df[perf_df['TARGET_VOLA_YN']==1]['RMSE'].quantile(0.75)
        cutoff_vola_n = perf_df[perf_df['TARGET_VOLA_YN']==0]['RMSE'].quantile(0.75)

        new_df = [mdl_nm, i, cutoff_vola_y, cutoff_vola_n]
        df_result = df_result.append(pd.Series(new_df, index=df_result.columns), ignore_index=True)
    
    return df_result

# ======================================================================================================================================
# 4. Cut-off Table
def get_cutoff_df(pred_summary_df, perf_summary_df, mdl_nm, start_dt, end_dt, dataset_cutoff, alpha = 0.95, ens_cmb_yn = 'N', corr_yn = 'N', pred_d_cutoff_d = None):
    '''
    ------------------------------------------------------------------------------------------------------------------
    [Prediction, Data, Performance Drift의 Cut-off를 입력해 테이블을 만드는 함수]
    1. parameter
        - pred_summary_df: get_pred_summary() 결과 DataFrame (앙상블 모델의 경우 해당 데이터 없으므로 None으로 입력)
        - perf_summary_df: get_perf_yn_df() 결과 DataFrame
        - mdl_nm  : 모델명 기입 (예. 'PRO M+1')
        - start_dt: Drift 분석 시작일
        - end_dt  : Drift 분석 종료일
        - dataset_cutoff : Dataset Drift의 최종 Cut-off 입력 
          (view_data_drift() 함수에서 산출된 dataset_cutoff_default 입력하기를 권장, 수동입력 가능 / 앙상블 모델의 경우 None 입력)
        - alpha : 타겟 일별 변동성의 최종 Cut-off 입력
          (예. alpha=0.95인 경우, 타겟 일별 변동성 분포 중 상위 95%의 해당 날짜에 타겟 변동성이 있다고 판단)
        - ens_cmb_yn : 모델 앙상블, 컨비네션 여부 기입 (예. 앙상블 모델의 경우 'Y' 입력)
        - corr_yn : Predction Drift 조건에 전일 예측값 Seq의 Corr를 추가할 것인지 여부 (default = 'N')
        - pred_d_cutoff_d : corr_yn ='Y'인 경우, Prediction Drift D 조건의 Cut-off 값
    
    2. output
        - df_cutoff : Drift 영역별 최종 Cut-off DataFrame 
  
    3. 중간 과정 설명
        1) Prediction Drift의 기준 입력 (앙상블 모델의 경우 생략)
        2) Data Drift의 dataset_cutoff 기준 입력 (앙상블 모델의 경우 생략)
        3) Performance Drift의 alpha 입력
        4) Performance Drift의 alpha에 따른 (타겟 변동성 유/무) RMSE 기준 입력
        5) 모든 Cut-off 입력된 DF 산출
    ------------------------------------------------------------------------------------------------------------------
    '''

    old_df = pd.DataFrame()
    perf_df = perf_summary_df.copy()
    
    if ens_cmb_yn == 'Y': 
        pass
    else:
        pred_df = pred_summary_df.copy()
        # Prediction Drift Cut-off
        iqr_cutoff = 1.5
        pred_d_cutoff_a, pred_d_cutoff_b, pred_d_cutoff_c = pred_df[['VAR', 'VAR_DIFF', 'D1_DIFF_MAX']].apply(lambda x: x.quantile(0.75) + iqr_cutoff*(x.quantile(0.75)-x.quantile(0.25)), axis=0)

        pred_drift_a_cutoff = [mdl_nm, start_dt, end_dt, 'PRED_D', 'A', '>=', '분산', pred_d_cutoff_a]
        pred_drift_b_cutoff = [mdl_nm, start_dt, end_dt, 'PRED_D', 'B', '>=', '전일대비 분산 차', pred_d_cutoff_b]
        pred_drift_c_cutoff = [mdl_nm, start_dt, end_dt, 'PRED_D', 'C', '>=', '예측값 내 최대 변화량', pred_d_cutoff_c]
        
        if corr_yn == 'Y':
            pred_drift_d_cutoff = [mdl_nm, start_dt, end_dt, 'PRED_D', 'D', '<=', '전일 예측값과의 Correlation', pred_d_cutoff_d]
        
        else:
            pass
        
        # Data Drift Cut-off
        data_drift_cutoff = [mdl_nm, start_dt, end_dt, 'DATA_D', 'A', '>=', 'DATASET CUT-OFF', dataset_cutoff] # dataset cut-off 수동 입력 가능
    

    # Performance Drift Cut-off
    upper = perf_df['TARGET_DOD_MA'].quantile(alpha)
    perf_df['TARGET_VOLA_YN'] = 0
    perf_df['TARGET_VOLA_YN'][(perf_df['TARGET_DOD_MA'] >= upper)] = 1
    
    perf_cutoff_vola_y_mdl = perf_df[perf_df['TARGET_VOLA_YN']==1]['RMSE'].quantile(0.75)
    perf_cutoff_vola_n_mdl = perf_df[perf_df['TARGET_VOLA_YN']==0]['RMSE'].quantile(0.75)
    
    target_vola_cutoff       = [mdl_nm, start_dt, end_dt, 'TARGET_D', 'ALPHA', '', 'ALPHA', alpha]
    target_drift_vola_cutoff = [mdl_nm, start_dt, end_dt, 'TARGET_D', 'A', ">=", '타겟 변동성 높음 CUT-OFF', upper]

    mdl_perf_drift_vola_y_cutoff = [mdl_nm, start_dt, end_dt, 'PERF_D', 'A', ">=", 'RMSE CUT-OFF(타겟 변동성=높음)', perf_cutoff_vola_y_mdl]
    mdl_perf_drift_vola_n_cutoff = [mdl_nm, start_dt, end_dt, 'PERF_D', 'B', ">=", 'RMSE CUT-OFF(타겟 변동성=낮음)', perf_cutoff_vola_n_mdl]

    if ens_cmb_yn == 'Y':
        cutoffs = [target_vola_cutoff, target_drift_vola_cutoff, mdl_perf_drift_vola_y_cutoff, mdl_perf_drift_vola_n_cutoff]
        
    elif corr_yn == 'Y':
        cutoffs = [pred_drift_a_cutoff, pred_drift_b_cutoff, pred_drift_c_cutoff, pred_drift_d_cutoff, data_drift_cutoff, target_vola_cutoff, target_drift_vola_cutoff, mdl_perf_drift_vola_y_cutoff, mdl_perf_drift_vola_n_cutoff]
        
    else:
        cutoffs = [pred_drift_a_cutoff, pred_drift_b_cutoff, pred_drift_c_cutoff, data_drift_cutoff, target_vola_cutoff, target_drift_vola_cutoff, mdl_perf_drift_vola_y_cutoff, mdl_perf_drift_vola_n_cutoff]
    
    df_cutoff = pd.concat([old_df, pd.DataFrame(cutoffs, columns=['MODEL_NM', 'START_DT', 'END_DT', 'L1', 'L2', 'L3', 'INFO', 'CUTOFF'])])

    return df_cutoff

def get_pred_cutoff(cutoff_df, mdl_nm, corr_yn = 'N'):
    # cutoff 테이블에서 Prediction Drift의 cutoff를 return
    df_cutoff = cutoff_df[cutoff_df['MODEL_NM'] == mdl_nm]
    
    pred_d_cutoff_a = df_cutoff[(df_cutoff['L1'] == 'PRED_D')&(df_cutoff['L2'] == 'A')]['CUTOFF'].values[0]
    pred_d_cutoff_b = df_cutoff[(df_cutoff['L1'] == 'PRED_D')&(df_cutoff['L2'] == 'B')]['CUTOFF'].values[0]
    pred_d_cutoff_c = df_cutoff[(df_cutoff['L1'] == 'PRED_D')&(df_cutoff['L2'] == 'C')]['CUTOFF'].values[0]
    
    if corr_yn == 'Y':
        pred_d_cutoff_d = df_cutoff[(df_cutoff['L1'] == 'PRED_D')&(df_cutoff['L2'] == 'D')]['CUTOFF'].values[0]
        return pred_d_cutoff_a, pred_d_cutoff_b, pred_d_cutoff_c, pred_d_cutoff_d
    else:
        return pred_d_cutoff_a, pred_d_cutoff_b, pred_d_cutoff_c

def get_perf_cutoff(cutoff_df, mdl_nm):
    # cutoff 테이블에서 Performance Drift의 cutoff를 return
    df_cutoff = cutoff_df[cutoff_df['MODEL_NM'] == mdl_nm]
    
    alpha = df_cutoff[(df_cutoff['L1'] == 'TARGET_D')&(df_cutoff['L2'] == 'ALPHA')]['CUTOFF'].values[0]
    upper = df_cutoff[(df_cutoff['L1'] == 'TARGET_D')&(df_cutoff['L2'] == 'A')]['CUTOFF'].values[0]
    
    perf_d_cutoff_a = df_cutoff[(df_cutoff['L1'] == 'PERF_D')&(df_cutoff['L2'] == 'A')]['CUTOFF'].values[0]
    perf_d_cutoff_b = df_cutoff[(df_cutoff['L1'] == 'PERF_D')&(df_cutoff['L2'] == 'B')]['CUTOFF'].values[0]
    
    return alpha, upper, perf_d_cutoff_a, perf_d_cutoff_b

# ======================================================================================================================================
# 5. Final Table
def get_pd_drift_total(pred_summary_df, data_summary_df, cutoff_df, mdl_nm):
    '''
    ------------------------------------------------------------------------------------------------------------------
    [Prediction, Data Drift의 최종 Drift 판단 결과 테이블을 만드는 함수]
    1. parameter
        - pred_summary_df: get_pred_summary() 결과 DataFrame (앙상블 모델의 경우 해당 데이터 없으므로 None으로 입력)
        - data_summary_df: get_data_drift_summary() 결과 DataFrame
        - cutoff_df  : Drift 영역별 최종 Cut-off DataFrame 
        - mdl_nm  : 모델명 기입 (예. 'PRO M+1')
    
    2. output
        - df_result : Prediction, Data Drift 최종 결과 및 Drift 발생 여부 DataFrame 
  
    3. 중간 과정 설명
        1) Prediction Drift의 기준에 따른 Prediction Drift 판단 여부 
        (PRED_SUM_10DAYS: 지난 10일 중에 5일 이상 Daily Predction Drift 발생 시 최종 Pred.D 발생했다고 판단)
        2) Data Drift 기준에 따른 Data Drift 판단 여부
        3) 1,2에서 계산된 테이블 2개 Merge
    ------------------------------------------------------------------------------------------------------------------
    '''    
    # Prediction Drift
    pred_d_cutoff_a, pred_d_cutoff_b, pred_d_cutoff_c = get_pred_cutoff(cutoff_df, mdl_nm)
    pred_df = get_pred_yn_df(pred_summary_df, pred_d_cutoff_a, pred_d_cutoff_b, pred_d_cutoff_c)
    
    
    pred_df['PRED_YN_10DAYS'] = pred_df['PRED_YN_DAILY'].rolling(10).sum()
    pred_df['PRED_YN_10DAYS_YN'] = 0
    pred_df['PRED_YN_10DAYS_YN'][pred_df['PRED_YN_10DAYS']>=5] = 1 # Pred. Drift 발생
    
    # 최초 Predicton Drift check시점 여부 확인 -----
    if pred_df.DATE.min()=="2020-07-01" : 
        pred_df['PRED_YN_10DAYS'].iloc[:9]=pred_df.iloc[:9].PRED_YN_DAILY.cumsum()
    
    
    # Data Drift
    data_df = data_summary_df.copy()
    data_d_cutoff = cutoff_df[(cutoff_df['MODEL_NM'] == mdl_nm)&(cutoff_df['L1'] == 'DATA_D')&(cutoff_df['L2'] == 'A')]['CUTOFF'].values[0]
    
    data_df['DATA_YN'] = 0
    data_df['DATA_YN'][data_df['DATA_DRIFT_COUNT']>=data_d_cutoff] = 1 # Data Drift 발생
    
    # Merge
    df_result = pd.merge(pred_df, data_df, how='left', on=['DATE', 'MODEL_NM'])


    return df_result

def get_perf_drift_total(perf_summary_df, cutoff_df, mdl_nm):
    '''
    ------------------------------------------------------------------------------------------------------------------
    [Performance Drift의 최종 Drift 판단 결과 테이블을 만드는 함수]
    1. parameter
        - perf_summary_df: get_perf_yn_df() 결과 DataFrame
        - cutoff_df  : Drift 영역별 최종 Cut-off DataFrame 
        - mdl_nm  : 모델명 기입 (예. 'PRO M+1')
    
    2. output
        - df_result : Prediction, Data Drift 최종 결과 및 Drift 발생 여부 DataFrame 
  
    3. 중간 과정 설명
        1) Prediction Drift의 기준에 따른 Prediction Drift 판단 여부 
        (PRED_SUM_10DAYS: 지난 10일 중에 5일 이상 Daily Predction Drift 발생 시 최종 Pred.D 발생했다고 판단)
        2) Data Drift 기준에 따른 Data Drift 판단 여부
        3) 1,2에서 계산된 테이블 2개 Merge
    ------------------------------------------------------------------------------------------------------------------
    '''  
    
    alpha, upper, perf_d_cutoff_a, perf_d_cutoff_b = get_perf_cutoff(cutoff_df, mdl_nm)
    df_result = get_perf_yn_df(perf_summary_df, mdl_nm, alpha, upper, perf_d_cutoff_a, perf_d_cutoff_b)
    
    df_result['RMSE_PER_CUTOFF'] = 0
    df_result['RMSE_PER_CUTOFF'][(df_result['TARGET_VOLA_YN'] == 1)] = df_result['RMSE']/perf_d_cutoff_a
    df_result['RMSE_PER_CUTOFF'][(df_result['TARGET_VOLA_YN'] == 0)] = df_result['RMSE']/perf_d_cutoff_b


    final_cols = ['DATE', 'MODEL_NM', 'TARGET_DATE_FROM', 'TARGET_DATE_TO', 'TARGET_DOD_MA', 'TARGET_VOLA_YN', 'RMSE', 'PERF_YN_DAILY', 'RMSE_PER_CUTOFF']
    df_result = df_result[final_cols]
    
    return df_result

def get_ens_cmb_perf_rslt(perf_total_df, cutoff_df, ens_cmb_mdl_nm, mdl_nm_list):
    '''
    ------------------------------------------------------------------------------------------------------------------
    [앙상블 모델 기준 Performance Drift의 성능 악화 판단 구간 상세 결과를 만드는 함수]
    1. parameter
        - perf_total_df: get_perf_drift_total() 결과 DataFrame 
        (앙상블 모델과 관련 하위 모델의 get_ens_cmb_perf_rslt() 결과 테이블 concat해서 입력해야 함)
        - cutoff_df  : Drift 영역별 최종 Cut-off DataFrame 
        - ens_cmb_mdl_nm  : 앙상블, 컨비네션 모델명 기입 (예. 'ENS M+1')
        - mdl_nm_list : 앙상블 구성하는 하위모델 이름 리스트 기입 (예. ['PRO M+1', 'INF M+1'])
    
    2. output
        - df_result : 앙상블 모델 기준 성능 악화 판단 구간 상세 결과 DataFrame 
  
    3. 중간 과정 설명
        1) Prediction Drift의 기준에 따른 Prediction Drift 판단 여부 
          (PRED_SUM_10DAYS: 지난 10일 중에 5일 이상 Daily Predction Drift 발생 시 최종 Pred.D 발생했다고 판단)
        2) 앙상블 모델의 성능 악화 구간 시작, 끝 지점 구분 (PERF_YN_GB에서 START, END)
        3) 앙상블 모델의 성능 악화 구간 내 주의 모델 판단
          (지난 10일 중에 5일 이상 하위 모델 성능 Cut-off보다 높았던 모델 모두 주의 모델로 판단)
        4) 해당 결과 DF 산출
    ------------------------------------------------------------------------------------------------------------------
    '''    

    df_perf_ens_cmb = perf_total_df[perf_total_df['MODEL_NM'] == ens_cmb_mdl_nm]

#     성능 악화 구간 산출
    df_perf_ens_cmb['PERF_SUM_10DAYS'] = df_perf_ens_cmb['PERF_YN_DAILY'].rolling(10).mean()
    df_perf_ens_cmb['PERF_YN_10DAYS'] = 0
    df_perf_ens_cmb['PERF_YN_10DAYS'][df_perf_ens_cmb['PERF_SUM_10DAYS']==1] = 1 # Perf. Drift 발생 (성능악화구간)
    df_perf_ens_cmb['PERF_YN_10DAYS_DIFF'] = df_perf_ens_cmb['PERF_YN_10DAYS'].shift(1) - df_perf_ens_cmb['PERF_YN_10DAYS']
    
    # ENS 모델의 성능 악화 구간 시작 지점 & 끝 지점 구분
    df_perf_ens_cmb['PERF_YN_GB'] = ''
    df_perf_ens_cmb['PERF_YN_GB'][(df_perf_ens_cmb['PERF_YN_10DAYS']==1)&(df_perf_ens_cmb['PERF_YN_10DAYS_DIFF']==-1)] = 'START'
    df_perf_ens_cmb['PERF_YN_GB'][(df_perf_ens_cmb['PERF_YN_10DAYS']==0)&(df_perf_ens_cmb['PERF_YN_10DAYS_DIFF']==1)] = 'END'

    #불필요 항목 제거
    df_perf_ens_cmb = df_perf_ens_cmb.drop(['PERF_SUM_10DAYS', 'PERF_YN_10DAYS_DIFF'], axis=1)
    
    df_perf_ens_cmb['WARNING_MDL'] = ''
    
    #하위 문제 모델 확인
    for mdl_nm in mdl_nm_list:
        
        mdl_df = perf_total_df[perf_total_df['MODEL_NM'] == mdl_nm]
        
        alpha, upper, perf_d_cutoff_a, perf_d_cutoff_b = get_perf_cutoff(cutoff_df, mdl_nm)
        df_perf_mdl = get_perf_yn_df(mdl_df, mdl_nm, alpha, upper, perf_d_cutoff_a, perf_d_cutoff_b)
        
        #하위 모델에 성능 문제가 10일중 5일 발생시 문제
        df_perf_mdl['PERF_SUM_10DAYS'] = df_perf_mdl['PERF_YN_DAILY'].rolling(10).mean()
        df_perf_mdl[mdl_nm] = ''
        df_perf_mdl[mdl_nm][df_perf_mdl['PERF_SUM_10DAYS']>= 0.5] = mdl_nm
        
        df_perf_mdl = df_perf_mdl[['DATE', mdl_nm]]
        
        #문제 모델 정보 결합
        df_perf_ens_cmb = pd.merge(df_perf_ens_cmb, df_perf_mdl, how='left', on='DATE')
        df_perf_ens_cmb['WARNING_MDL'] = df_perf_ens_cmb['WARNING_MDL'] + df_perf_ens_cmb[mdl_nm] + ','

        df_perf_ens_cmb = df_perf_ens_cmb.drop([mdl_nm], axis=1)
    
    df_perf_ens_cmb['WARNING_MDL'] = df_perf_ens_cmb['WARNING_MDL'].astype(str).apply(lambda x: x.strip(','))
    df_perf_ens_cmb['WARNING_MDL'][df_perf_ens_cmb['PERF_YN_10DAYS'] == 0] = ''
    df_perf_ens_cmb['WARNING_MDL'][(df_perf_ens_cmb['PERF_YN_10DAYS'] == 1)&(df_perf_ens_cmb['WARNING_MDL'] == '')] = ens_cmb_mdl_nm #하위 모델이 없는 경우

    
    final_cols = ['DATE', 'MODEL_NM','TARGET_DATE_FROM', 'TARGET_DATE_TO', 'TARGET_DOD_MA', 'TARGET_VOLA_YN', 'RMSE', 'PERF_YN_DAILY', 'RMSE_PER_CUTOFF', 'PERF_YN_10DAYS', 'PERF_YN_GB', 'WARNING_MDL']
    df_result = df_perf_ens_cmb[final_cols]
    
    return df_result

# ======================================================================================================================================
# 6. Daily Table
def get_daily_drift_pd_df(params):
    df_cutoff                = params['TB_DRIFT_ALL_CUTOFF_RESULT']
    df_meta                  = params['META_DF']
    df_pd_result_old         = params['TB_DRIFT_PRDT_SUMMARY_RESULT']
    df_pd_detail_old         = params['TB_DRIFT_PRDT_DETAIL_RESULT']

    df_pred                  = params['TB_DRIFT_PRED_RAW_APPLY']
    df_input                 = params['TB_DRIFT_DATA_RAW_APPLY']
    
    mdl_nm                   = params['MODEL_NM']
    seq_len                  = params['SEQ_LEN']
    test_len                 = params['TEST_LEN']
    train_period             = params['TRAIN_PERIOD']
    pred_end_dt              = params['PRED_END_DT']
    
    
    df_pd_result_old = df_pd_result_old[df_pd_result_old['MODEL_NM'] == mdl_nm].reset_index(drop=True)
    df_pd_detail_old = df_pd_detail_old[df_pd_detail_old['MODEL_NM'] == mdl_nm].reset_index(drop=True)
    
    pred_result_start_dt       = df_pd_result_old.DATE.max()
    pred_detail_start_dt       = df_pd_detail_old.DATE.max()
    pred_start_dt = min(pred_result_start_dt,pred_detail_start_dt)
    pred_result_start_bf_10_dt = df_pd_result_old.iloc[-10:].DATE.min()
    
    
    print('Model Name: ', mdl_nm)
    print('pred_start_dt: ', pred_start_dt )
    print('pred_end_dt: ', pred_end_dt)
    
    #data drift 계산
    df_data_detail = get_iqr_df(df_input, df_pred, df_meta, mdl_nm, pred_start_dt, pred_end_dt, test_len, 
                                train_period,data_drift_cutoff=0.5, df_pd_detail_old=df_pd_detail_old,df_pd_detail_yn="Y")
    df_pd_detail     = df_data_detail[df_data_detail['DATE'] > pred_detail_start_dt ]
    df_pd_detail_new  = pd.concat([df_pd_detail_old, df_pd_detail]).sort_values(['MODEL_NM','DATE']).reset_index(drop=True)
    
    #pred_data Drift summary
    #get_pd_drift_total 함수는  data drift 요약 결과와 pred drift의 요약 결과의 시작일과 끝나는 일짜가 동일해야 계산 올바르게 됨
    #pred drift 평가를 위해서 최소 10일이 필요 함.
    
    #data Drift 요약 기간 정의
    df_pd_detail_recent=df_pd_detail_new[df_pd_detail_new.DATE>=pred_result_start_bf_10_dt]
    df_data_summary = get_data_drift_summary(df_pd_detail_recent, mdl_nm, test_len)
    
    #pred drift 요약 기간 정의
    df_pred_summary_new = get_pred_summary(df_pred, mdl_nm, pred_start_dt , pred_end_dt)
    df_pred_summary_new=df_pred_summary_new[df_pred_summary_new.DATE>pred_result_start_dt]
    df_pred_summary_old=df_pd_result_old[["DATE",'MODEL_NM','VAR','VAR_DIFF',"D1_DIFF_MAX","CORR"]]
    df_pred_summary = pd.concat([df_pred_summary_old, df_pred_summary_new]).sort_values(['MODEL_NM','DATE']).reset_index(drop=True)
    df_pred_summary = df_pred_summary[df_pred_summary.DATE>=pred_result_start_bf_10_dt]
    
    #pred data drift 요약 
    df_pd_total = get_pd_drift_total(df_pred_summary, df_data_summary, df_cutoff, mdl_nm)
    df_pd_result = df_pd_total[df_pd_total['DATE'] > pred_result_start_dt ]
    df_pd_result_new         = pd.concat([df_pd_result_old, df_pd_result]).sort_values(['MODEL_NM','DATE']).reset_index(drop=True)
    
    
    return df_pd_result_new, df_pd_detail_new

def get_daily_drift_perf_df(params):
    df_cutoff          = params['TB_DRIFT_ALL_CUTOFF_RESULT']
    df_perf_result_old = params['TB_DRIFT_PERF_SUMMARY_RESULT']
    
    df_target          = params['TB_DRIFT_TARGET_RAW_APPLY']
    df_performance     = params['TB_DRIFT_PERF_RAW_APPLY']

    mdl_nm           = params['MODEL_NM']
    seq_len          = params['SEQ_LEN']
    perf_end_dt      = params['PERF_END_DT']
    
    
    df_perf_result_old = df_perf_result_old[df_perf_result_old['MODEL_NM'] == mdl_nm].reset_index(drop=True)
    df_perf_result_old.reset_index(drop=True, inplace=True)
    perf_start_dt       = df_perf_result_old.DATE.max()
    perf_start_bf_10_dt = df_perf_result_old.iloc[-10:].DATE.min()

    print('Model Name: ', mdl_nm)
    print('perf_start_dt: ', perf_start_dt)
    print('perf_end_dt: ', perf_end_dt)
    
    #perf drift 요약 
    df_perf_summary = get_perf_drift(df_target, df_performance, mdl_nm, perf_start_bf_10_dt, perf_end_dt, seq_len)
    df_perf_total   = get_perf_drift_total(df_perf_summary, df_cutoff, mdl_nm)
    
    # 새로운 시점 결과만 기존 데이터와 결과
    df_perf_result = df_perf_total[df_perf_total['DATE'] > perf_start_dt]
    df_perf_result_new = pd.concat([df_perf_result_old, df_perf_result]).sort_values(['MODEL_NM','DATE']).reset_index(drop=True)
    
    return df_perf_result_new


def get_daily_drift_perf_detail_df(df_perf_result_total, params):
    #앙상블 컨비네션 모델 처리
    df_cutoff          = params['TB_DRIFT_ALL_CUTOFF_RESULT']
    mdl_nm             = params['MODEL_NM']
    sub_model_list     = params['SUB_MODEL_LIST']
    df_perf_detail_old = params['TB_DRIFT_PERF_DETAIL_RESULT']
    
    df_perf_detail_old = df_perf_detail_old[df_perf_detail_old['MODEL_NM'] == mdl_nm].reset_index(drop=True)
    df_perf_detail_old.reset_index(drop=True, inplace=True)

    perf_start_dt      = df_perf_detail_old.DATE.max()
    df_perf_detail  = get_ens_cmb_perf_rslt(df_perf_result_total, df_cutoff, mdl_nm, sub_model_list)

    return df_perf_detail
