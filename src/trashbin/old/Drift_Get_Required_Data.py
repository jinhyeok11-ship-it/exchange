# -*- coding: utf-8 -*-
import dlp
import os
import pandas as pd
import glob
from datetime import date,datetime
import re

## 환경변수 추가
import sys
sys.path.append('./src/common')
sys.path.append('./src/load_data')
sys.path.append('./src/reliability')

import DBHelper_AC as dbh
import ac_preprocess_util as ac
import custom_utils as cu
from Var_func import calculate, rule, corr_df_calc, anomy_replace, estimate, sampling, sampling_2, assess_model

path_prep = dlp.dataset_paths['PREP']+'/data/'
path_prep_d = dlp.dataset_paths['PREP_D']+'/data/'

# 변수의 저장 위치 불러오기
def get_input_ver(path_prep, pred_target_point, path_fs, pred_date):
    '''
    모델 실행일자(pred_date) 기준으로 input 데이터 버전을 가져온다.

    input  : path_prep          : input 데이터 path
             pred_target_point  : 예측 시점 (ex. M+1, M+4)
             path_fs            : input 변수 선후행 정보 path
             pred_date          : 모델 실행일자 (ex. "2022-12-15")
    return : input_date_list[end_date_limit_index]       : input 데이터 버전 str
    '''
    input_file_list = sorted(glob.glob(path_prep+'DONE*/df_input_{}_v*.csv'.format(pred_target_point)))
    input_date_list = list(map(lambda x : x.split('/')[5].split('DONE')[1] , input_file_list))
    #print('pred_date : ',pred_date)
    if pred_date in input_date_list:
        msg_text=f'target model folder set to {pred_date}, as it is in the input_date_list'
        print(cu.msg_wrapper(msg_text))
        return pred_date

    end_date_limit_index = -1
    start_date_limit = ac.get_fs_ver(path_fs, pred_date)
    #print('start_date_limit :', start_date_limit)
    end_date_limit = ac.get_next_fs_ver(path_fs, pred_date)
    #print('next_start_date_limit', end_date_limit)

    input_date_list = [i for i in input_date_list if i >= start_date_limit]
    
    #print('input_date_list : ', input_date_list)
    
    if len(input_date_list) == 0: #에러
        return None
    
    if end_date_limit == None:
        pass
    else:
        if pred_date not in input_date_list:
            ########################################################################
            if len([i for i in input_date_list if i < end_date_limit]) != 0:
                input_date_list = [i for i in input_date_list if i < end_date_limit]
            ########################################################################
            #print('filtered_date_list : ',input_date_list)
            input_date_list.append(pred_date)
            input_date_list.sort()
            if pred_date < input_date_list[-1]:
                end_date_limit_index = input_date_list.index(pred_date) +1
            else:
                end_date_limit_index = input_date_list.index(pred_date) -1
    msg_text=f'target model folder set to {input_date_list[end_date_limit_index]}, as it is the closest to {pred_date}'
    print(cu.msg_wrapper(msg_text))
    
    return input_date_list[end_date_limit_index]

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

def wrapped_get_input_ver(pred_date,m_what):
    dir_info=get_input_directory_info(pred_date)
    path_FS=dir_info['path_FS']
    path_prep=dir_info['path_prep']
    input_ver = get_input_ver(path_prep, m_what, path_FS, pred_date)
    
    return input_ver

def get_model_input(pred_date,m_what='M+1'):
    path_prep=get_input_directory_info(pred_date)['path_prep']
    input_ver=wrapped_get_input_ver(pred_date,m_what)
    csv_glob_path=os.path.join(path_prep,f'DONE{input_ver}/df_input_{m_what}_v*.csv')
    model_input_df=pd.read_csv(list(sorted(glob.glob(csv_glob_path)))[-1])
    
    return (model_input_df,input_ver)

def get_input_directory_info(pred_date):
    pred_date_datetime=pd.to_datetime(pred_date).date()
    if pred_date_datetime>=datetime(2023,1,6).date(): #최초 다음분기 시작일
        pmo_path = dlp.dataset_paths['PREP']+'/data/'
    else:
        pmo_path = dlp.dataset_paths['PREP_D']+'/data/'
    path_FS = pmo_path+'fs/'                                    # datasets : 분기별 input 변수 선후행 정보
    path_prep = pmo_path+'prep/'
    
    return {'pmo_path':pmo_path,
           'path_FS':path_FS,
           'path_prep':path_prep}

def get_date_ver_bulk_file(date:str):
    if pd.to_datetime(date)>=datetime(2022,10,3).date(): 
        data_prep_directory=os.path.join(dlp.dataset_paths['PREP'],'data','prep')
    else : 
        data_prep_directory=os.path.join(dlp.dataset_paths['PREP_D'],'data','prep')
        
    original_date=pd.to_datetime(date).date()

    folder_list=os.listdir(data_prep_directory)
    folder_list=[i for i in folder_list if re.match(r'\bDONE\d{4}-\d{2}-\d{2}\b',i)]
    folder_df=pd.DataFrame({'folder_list':folder_list}).sort_values('folder_list').reset_index(drop=True)
    folder_df['folder_date']=pd.to_datetime([pd.to_datetime(i.replace('DONE','')) for i in folder_df['folder_list']])
    folder_df_subset=folder_df[folder_df['folder_date']>=pd.to_datetime(date)]
    date=str(folder_df_subset.iloc[0]['folder_date'].date())
    data_date_directory=os.path.join(data_prep_directory,'DONE'+date)
    
    msg_text=f'target bulk folder set to {date}, as it is the same (or closest) to {str(original_date)}'
    print(cu.msg_wrapper(msg_text))


    wanted_bulk_files=[os.path.join(data_date_directory,f_name) for f_name in os.listdir(data_date_directory) if ('_D' in f_name)|('_INV' in f_name)]

    daily_bulk_concat__df=pd.DataFrame()
    for file in wanted_bulk_files:
        f_directory=os.path.join(data_date_directory,file)
        if daily_bulk_concat__df.empty:
            daily_bulk_concat__df=pd.read_csv(f_directory)
            daily_bulk_concat__df['Date']=pd.to_datetime(daily_bulk_concat__df['Date'])
            daily_bulk_concat__df=daily_bulk_concat__df.set_index('Date')
        else:
            not_first_data=pd.read_csv(f_directory)
            not_first_data['Date']=pd.to_datetime(not_first_data['Date'])
            not_first_data=not_first_data.set_index('Date')
            daily_bulk_concat__df=daily_bulk_concat__df.merge(not_first_data,left_index=True,right_index=True,how='inner')
    
    return daily_bulk_concat__df.loc[:original_date]

# def get_date_ver_bulk_file(date:str):
#     if pd.to_datetime(date)>=datetime(2022,10,3).date(): 
#         data_prep_directory=os.path.join(dlp.dataset_paths['PREP'],'data','prep')
#     else : 
#         data_prep_directory=os.path.join(dlp.dataset_paths['PREP_D'],'data','prep')

#     data_date_directory=os.path.join(data_prep_directory,'DONE'+date)
#     wanted_bulk_files=[os.path.join(data_date_directory,f_name) for f_name in os.listdir(data_date_directory) if ('_D' in f_name)|('_INV' in f_name)]
#     daily_bulk_concat__df=pd.DataFrame()
#     for file in wanted_bulk_files:
#         f_directory=os.path.join(data_date_directory,file)
#         if daily_bulk_concat__df.empty:
#             daily_bulk_concat__df=pd.read_csv(f_directory)
#             daily_bulk_concat__df['Date']=pd.to_datetime(daily_bulk_concat__df['Date'])
#             daily_bulk_concat__df=daily_bulk_concat__df.set_index('Date')
#         else:
#             not_first_data=pd.read_csv(f_directory)
#             not_first_data['Date']=pd.to_datetime(not_first_data['Date'])
#             not_first_data=not_first_data.set_index('Date')
#             daily_bulk_concat__df=daily_bulk_concat__df.merge(not_first_data,left_index=True,right_index=True,how='inner')
#     return daily_bulk_concat__df

def get_latest_target_usdkrw(date_range=None):
    target_db = 1
    target = dbh.select_data('TARGET', dest=1)[['DATE','USDKRW']]
    target['DATE']=pd.to_datetime(target['DATE'])
    target=target.set_index('DATE')[['USDKRW']]
    
    if date_range==None:
        print('USDKRW for all date range')
        
    elif type(date_range)==tuple:
        target=target.loc[date_range[0]:date_range[1]]
        print(f'USDKRW between {date_range[0]} and {date_range[1]}')
    
    else:
        print('Check date_range type')
        
    return target

# get_model_assessment_info (Trend_Score)
def get_dcmb():
    CMB_PRED_RSLT = dbh.select_data('DCMB_PRED_RSLT', dest=1).copy()
    CMB_PRED_RSLT = CMB_PRED_RSLT[CMB_PRED_RSLT.CORRECT_YN==1]
    CMB_PRED_RSLT['KEY'] = CMB_PRED_RSLT['PRED_TARGET_DATE'] + CMB_PRED_RSLT['PRED_DATE'] + CMB_PRED_RSLT['PRED_TARGET_POINT']
    CMB_PRED_RSLT.drop_duplicates('KEY', keep='last', inplace=True)
    CMB_PRED_RSLT.drop(columns = ['KEY'], inplace=True)

    target = dbh.select_data('TARGET', 1)
    target.set_index('DATE',inplace = True)
    target = pd.DataFrame(target.loc[:,'USDKRW'])
    target.index = pd.to_datetime(target.index) # a가 추세정확도, d가 상승/하락 정확도, s가 20일씩의 예측값
    dcmb_a1, dcmb_a4, dcmb_d1, dcmb_d4, dcmb_s1, dcmb_s4 = assess_model(CMB_PRED_RSLT, 1, 1) # CORRECT_YN == 1 기준
    print('Tuple: dcmb_a1, dcmb_a4, dcmb_d1, dcmb_d4, dcmb_s1, dcmb_s4')
    return dcmb_a1, dcmb_a4, dcmb_d1, dcmb_d4, dcmb_s1, dcmb_s4
