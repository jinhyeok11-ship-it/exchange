# -*- coding: utf-8 -*-
'''

v0.1 --> v0.2 2024-06-19 수정

1. 보조지표 관련 라이브러리를 .zip 압축파일 해제 에서 직접 업로드로 변경
    1.1 : ac_opr_model_reliability_unzip.py 를 이제 사용하지 않음
    1.2 : sys.path.append('mr_packages') 를 이제 사용하지 않음
2. 기존 당일 실행에 대해서만 진행되던 코드를 MODEL_RELIABILITY_DLY 테이블의 DATE 와 비교해 당일 실행일 포함 비어있는 날까지 일괄적으로 실행함
3. 본 파일 관련 주석 추가

'''

'''

v2.0 --> v2.1 2024-10-22 수정

1. date_range_ls list 산출 방식 변경
    1.1 : 기존 '~ 코드 실행 일자' 인 내용을 '~ DCMB_PRED_RSLT 테이블의 마지막 예측 일자' 로 변경. 코드 실행일자와 마지막 예측 시점이 안맞을 경우 에러 발생
    
v2.1 --> v2.2 2024-10-25 수정

1. 최종 보조지표 산출 방식 변경
    1.1 : 10일 중 3일 이상 발생시 최종 보조지표 발생 --> 100점 중 25점 충족 시 발생
    1.2 : 변경사항
    
        (변경전)
        signal_sum=filtered_df['DLY_SIGNAL'].sum()
        if signal_sum >= 3:
            fnl_signal=1
        else:
            fnl_signal=0
            
        (변경후)
        signal_sum=filtered_df['DLY_SIGNAL'].sum()
        if signal_sum >= 25:
            fnl_signal=1
        else:
            fnl_signal=0

'''

import pandas as pd
from datetime import datetime
from dateutil.relativedelta import relativedelta

## 환경변수 추가
import sys
sys.path.append('./src/common')
sys.path.append('./src/reliability')

import DBHelper_AC as dbh
import get_stats_result as gstats
from data_management import GetPreprocessedData
from volatility_analysis import VolatilityAnalysis,MarketVolatilityAnalysis,ModelVolatilityAnalysis,TargetVolatilityAnalysis
from volatility_summary import volatility_summary

# target_db=1
target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)

'''
MODEL_RELIABILITY_DLY (보조지표 일일분석결과) 확인 후 DATE 중 가장 마지막 일자 확인 후, 
모델 실행일로부터의 주말을 제외한 일자를 추출함
'''
last_mr_update_date=dbh.select_data('MODEL_RELIABILITY_DLY',target_db)['DATE'].max()
max_pred_date = dbh.select_data('DCMB_PRED_RSLT',target_db)['PRED_DATE'].max()
date_range_pd=pd.date_range(pd.to_datetime(last_mr_update_date),pd.to_datetime(max_pred_date),freq='D')[1:] #DB에 있는 이미 분석이 완료된 마지막날 제외
date_range_ls=[pd.to_datetime(i) for i in date_range_pd if i.weekday() not in [5,6]] #sat is 5 and sun is 6

'''
주말 일자가 제외된 list에서 today_datetime 별 순차적으로 진행
'''
for today_datetime in date_range_ls:
    today_date=today_datetime.date() 
    today_date_str=str(today_date)
    
    '''
    실행 일자 기준 전처리 데이터 조회
        a. 이상치 처리
        b. 시계열 데이터 추출
            b-1) adfuller test 실행
            b-2) kpss test 실행
        c. 최빈값 데이터 필터
    '''

    today_gpd=GetPreprocessedData(today_date)
    vmt=today_gpd.return_vmt()
    std_preprocessed_data=today_gpd.return_std_preprocessed_data()
    
    '''
    군집화 2회 수행
        a. 1차 군집화 수행 군집 개수 40개
        b. 2차 군집화 수행 --> 1차 군집화에서 나온 각 군집의 중앙값 대상으로 재군집화
    '''
    cluster_df=gstats.cluster_twice(std_preprocessed_data,vmt)

    '''
    Bulk 데이터, Model Input 데이터, Target 데이터 조회
    '''
    bulk_df=today_gpd.return_bulk_df()
    model_data=today_gpd.return_model_input_df()
    target_data=today_gpd.return_target_df()
    
    '''
    시장 변동성 분석 인스턴스 생성 후 분석 실행
    '''
    market_vol=MarketVolatilityAnalysis(bulk_df,target_data,cluster_df)
    market_vol_res=market_vol.market_vol_analysis_concat()
    
    '''
    모델 변동성 분석 인스턴스 생성 후 분석 실행
    '''
    model_vol=ModelVolatilityAnalysis(bulk_df,model_data,target_data,cluster_df)
    model_vol_res=model_vol.model_vol_analysis_concat()

    '''
    Target(환율) 변동성 분석 인스턴스 생성 후 분석 실행
    '''
    target_vol=TargetVolatilityAnalysis(target_data)
    target_vol_res=target_vol.get_current_vol_status()

    '''
    시장/모델 변동성 분석 결과 종합 및 요약
    '''
    vol_sum=volatility_summary(market_vol_res,model_vol_res)
    '''
    시장/모델 변동성 요약본과 Target(환율) 변동성 분석결과 요약 병합
    '''
    merged_summary=target_vol_res.merge(vol_sum,how='left',left_index=True,right_index=True)
    merged_summary=merged_summary[['model','in_model_clusters','volatile']].reset_index()

    '''
    종합 변동성 분석 결과 formatting 실행
    '''
    merged_summary.columns=['DATE','MODEL_VOL','IN_MODEL_MARKET_VOL','TARGET_VOL_RATE']
    merged_summary["DATE"]=pd.to_datetime(merged_summary['DATE'].values[0]).date()

    '''
    당일 변동성 유무 판별
    '''
    merged_summary['DLY_SIGNAL']=VolatilityAnalysis.signal_criteria(merged_summary)
    
    '''
    당일 변동성 유무 판별 MODEL_RELIABILITY_DLY DB에 적재
    '''
    #1 적재 db
    dbh.save_data(merged_summary, 'MODEL_RELIABILITY_DLY', target_db)

    '''
    MODEL_RELIABILITY_DLY DB에서 최근 10일치 당일 변동성 판별 결과 조회 및 총계 3 이상일 경우
    MODEL_RELIABILITY_FNL에 최종 결과 적재
    '''
    #2 최종 db
    #기준일로부터 최근 10일치 산출
    date_info=list(bulk_df.index)
    merged_summary_index=date_info.index(merged_summary.loc[0,'DATE'])+1
    merged_summary_index_10d=merged_summary_index-10
    date_info_list=[i.date() for i in date_info[merged_summary_index_10d:merged_summary_index]]

    wanted_start_date=str(date_info_list[0])
    wanted_end_date=str(date_info_list[-1])
    
    filtered_df=dbh.select_data('MODEL_RELIABILITY_DLY', target_db,between_field_nm='DATE', DATE_START = wanted_start_date, DATE_END = wanted_end_date)
    filtered_df=filtered_df.sort_values(['DATE','UPDATE_DATE']).drop_duplicates(subset=['DATE'],keep='last')
    
    signal_sum=filtered_df['DLY_SIGNAL'].sum()
    if signal_sum >= 25:
        fnl_signal=1
    else:
        fnl_signal=0
    
    final_df=pd.DataFrame({
        'DATE':wanted_end_date,
        'SIGNAL_SUM':signal_sum,
        'FNL_SIGNAL':fnl_signal
    },index=[0])
    
    dbh.save_data(final_df, 'MODEL_RELIABILITY_FNL', target_db)