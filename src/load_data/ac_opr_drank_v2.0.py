# -*- coding: utf-8 -*-

"""
####################
0. 라이브러리 임포트
####################
"""
import os
import dlp
import time
import re
import glob

import pandas as pd
import numpy as np

from scipy import stats
from datetime import datetime
from pandas.tseries.offsets import BDay

## 점수산출용
import shap
from xgboost import XGBRegressor

## 내부 유틸
## 환경변수 추가
import sys
sys.path.append('./src/common')

import ac_preprocess_util as prep
import DBHelper_AC as dbh
import feature_selection_util as fs
import datatable


'''
#######################################################################################
# 'RANK_FEAT_PRTN', 'RANK_FEAT_LIST' DB적재
# - 화면조회일(VIEW_DATE)를 기준, 예측값에 대한 변수별 기여도(혹은 압력)계산
#   --> XGB & Shap Value를 활용하여 각 변수별 영향도를 계산
# - RANK_FEAT_PRTN : 분기 중요변수 카테고리별 비중 반영
#######################################################################################
'''



'''
###########################
1. 경로 설정 및 실행일 설정
###########################
'''

##### 실행일
start = time.time()
today_real = datetime.today().strftime("%Y-%m-%d")
today = sys.argv[1]
target_db = int(sys.argv[2]) # DB의 개발계, 운영계 여부 (ex. 0:개발계, 1:운영계)

if target_db == 1:
    ##### 저장경로
    path_PREP = dlp.dataset_paths['PREP'] +'/data/'
    path_PREP_prep = path_PREP+'prep/'
    path_fs = path_PREP+'fs/'
    path_LOG_opr = dlp.dataset_paths['LOG'] +'/opr/'
else:
    ##### 저장경로
    path_PREP = dlp.dataset_paths['PREP_D'] +'/data/'
    path_PREP_prep = path_PREP+'prep/'
    path_fs = path_PREP+'fs/'
    path_LOG_opr = dlp.dataset_paths['LOG_D'] +'/opr/'


path_LOG_today =path_LOG_opr+ today_real+'/'
path_LOG_today_run_date ='{}{}/'.format(path_LOG_today,today)


'''
##################
1.1 Meta DB import
##################
'''

##### DB Import
var_meta = dbh.select_data('VAR_META', target_db)
ti_meta = dbh.select_data('TI_META', target_db) ## 파생변수 메타
pf_meta = dbh.select_data('POSTFIX_META', target_db) ## Value 구분 메타 
saved = dbh.select_data('RANK_FEAT_LIST', target_db)


shift_lens = [20,80] ## Hardcoded
df_rank_db = pd.DataFrame()


'''
#####################################
2. 일별 변수 Rank 추정(예측 포인트별)
#####################################
'''

for shift in shift_lens:

    pred_target_point = 'M+1' if shift == 20 else 'M+4'
    empty_dates = prep.check_empty_dates('RANK_FEAT_LIST', today, pred_target_point, '', target_db, check_length = 20, column_name = 'PRED_DATE')
    
    if target_db == 0:
        empty_dates = [today]

    for empty_date in empty_dates:
        '''
        ########################################
        2.1 일별 Input데이터 및 중요변수 불러오기
        ########################################
        '''
        input_date_version = prep.get_input_ver(path_PREP_prep, pred_target_point, path_fs, empty_date)
        done_path = path_PREP_prep+'DONE'+input_date_version+'/'
        df_input = pd.read_csv('{}df_input_{}_v{}.csv'.format(done_path, pred_target_point, input_date_version), index_col = 0)
        df_input.index.name = 'Date'

      
        imp_version = prep.get_imp_ver(path_PREP_prep, path_fs, empty_date)
        path_done_imp = path_PREP_prep+'DONE'+imp_version+'/'
        df_whole_gdelt = pd.read_csv(path_done_imp+'df_imp_ti_v'+imp_version+'.csv', index_col = 0)

        #** 중요 변수 선정일에는 새롭게 산출된 중요변수로 전처리 로직이 돌지 않기 때문에, 중요변수 산출 경로에서 df_imp_ti를 가져와야함
        if df_whole_gdelt.shape[0] ==0: ## Hardcoded
            df_whole_gdelt = datatable.fread(path_fs+f'FS{imp_version}/{shift}_df_imp_ti_v{imp_version}.csv').to_pandas()
            df_whole_gdelt = df_whole_gdelt.rename(columns = {'Date' : 'DATE'}).set_index('DATE')

        print(f"Version : {input_date_version}, {imp_version}")

        '''
        ###############################################################
        2.2 XGB 적합 및 Shap Value 산출
          1) 과거 1주일 전부터 empty_date 까지 예측값을 Import
          2) 예측값의 PRED_TARGET_DATE를 기준으로 df_input을 inner join
          3) 예측값을 타겟으로 XGB 적합
          4) Tree_explainer를 이용해 Shap Value를 추정
        ###############################################################       
        '''
        ##### 일주일간 예측값 불러오기
        before_1week = (pd.to_datetime(empty_date) -BDay(5)).strftime('%Y-%m-%d')

        cmb = dbh.select_data('DCMB_PRED_RSLT', target_db,'PRED_DATE',  DATE_START = before_1week, DATE_END = empty_date)
        cmb = cmb[cmb['PRED_TARGET_POINT'] == pred_target_point] if pred_target_point == 'M+1' else cmb
        cmb = cmb[cmb['CORRECT_YN'] == 1]

        xgb_target = cmb[['PRED_TARGET_DATE','PRED_VAL']]
        xgb_target['PRED_TARGET_DATE'] = xgb_target['PRED_TARGET_DATE'].apply(lambda x: (pd.to_datetime(x) - BDay(shift -1)).strftime('%Y-%m-%d')).values

        if xgb_target['PRED_TARGET_DATE'].max() == empty_date:
            print('GOOD')
            
        ##### XGB 데이터 셋 만들기
        xgb_input = pd.merge(xgb_target, df_input.reset_index(), how = 'inner', left_on = 'PRED_TARGET_DATE', right_on = 'Date').drop('Date', axis = 1)
        xgb_input = xgb_input.rename(columns = {'PRED_VAL' : 'DCMB_PRED'})
        xgb_X_df = xgb_input.drop(['DCMB_PRED', 'PRED_TARGET_DATE'], axis = 1).copy()
        xgb_Y_df = xgb_input[['DCMB_PRED']].copy()
        
        # hardcoded
        xgb_params = {'max_depth' : 20,
                      'learning_rate' : 0.2,
                      'reg_lambda' : 2.0,
                      'reg_alpha' : 1.0,                            
                      'eval_metric' : 'rmse',
                      'n_estimators':100}
        
        ##### XGB 적합 및 Shap Value 추정
        xgb_reg = XGBRegressor(**xgb_params).fit(xgb_X_df, xgb_Y_df)
        tree_explainer = shap.TreeExplainer(xgb_reg) ## TreeExplainer 객체 생성
        shap_values = tree_explainer.shap_values(xgb_X_df) ## SHAP Value
        last_shap_values = shap_values[-shift:,]
        feature_names = xgb_X_df.columns ## 변수명

        
        ##### Shape Value와 상방압력 비중 계산
        ##### 상방압력 = (((각 Shape value 중 양수 Sum) / (각 Shape value의 abs total sum) *2) -1) *100
        ##### --> 0 ~ 1 의 범위에서 -1 ~ 1의 범위로 변경함 -> 하방압력이 높은경우 음수값으로 표시되며, 50인 경우 0이됨
        xgb_result = pd.DataFrame()
        for i in range(len(feature_names)):
            feature_imp = np.mean(np.abs(last_shap_values[:, i]))
            upward_pressure = last_shap_values[:,i][np.where(last_shap_values[:,i] >0)].sum()/ np.sum(np.abs(last_shap_values[:, i]))
            xgb_result.loc[feature_names[i],'SHAP_SCORE'] = feature_imp
            xgb_result.loc[feature_names[i],'UPWARD_PRESSURE'] = round(100*((upward_pressure*2)-1),2)

        xgb_result = xgb_result.reset_index().rename(columns = {'index' : 'FEATURE_NAME'})
        xgb_result = xgb_result.fillna(0)
        
        
        '''
        #################################
        2.3 DB적재를 위한 DB 포멧으로 변환
        #################################
        '''        
        ##### 변수명 분해
        var_name = list(map(lambda x : prep.get_org_var_name(x), xgb_result.FEATURE_NAME))
        postfix_names = [x.split('^')[0].split('_')[1] if '_' in x.split('^')[0] else '' for x in xgb_result.FEATURE_NAME]
        ti_names = [x.split('^')[-1].split('_')[-1] if '^' in x else '' for x in xgb_result.FEATURE_NAME]

        xgb_result['VAR_NAME'] = var_name
        xgb_result['POSTFIX_NAME'] = postfix_names
        xgb_result['TI_NAME'] = ti_names

        day_before = (pd.to_datetime(empty_date) - BDay(2)).strftime('%Y-%m-%d')

        ##### 23.04.20 DOD 변경 (전일 - 전전일)
        features = xgb_result.copy()

        ##### features info setting
        features_name = features.FEATURE_NAME
        features_name_org = [x.split('^')[0] if 'GDELT$' not in x else x for x in features_name]
        features_name_ti = [x for x in features_name if ('^' in x) and ('GDELT$' not in x)]        

        ##### 본변수(파생화 전)값 병합 및 DOD산출
        features['FEATURE_NAME_ORG'] = features_name_org
        feature_val = df_whole_gdelt.loc[day_before:(pd.to_datetime(empty_date) - BDay(1)).strftime('%Y-%m-%d'),features_name_org].T.reset_index()
        feature_val.columns = ['FEATURE_NAME_ORG','FEATURE_VAL_BEFORE','FEATURE_VAL']

        feature_val['FEATURE_DOD'] = (feature_val['FEATURE_VAL'] - feature_val['FEATURE_VAL_BEFORE'])
        feature_val.drop_duplicates('FEATURE_NAME_ORG', inplace = True)

        features = pd.merge(features, feature_val, left_on = 'FEATURE_NAME_ORG', right_on = 'FEATURE_NAME_ORG',how = 'left')
        
        ##### 파생변수 값 병합 및 DOD산출
        derived_val = df_whole_gdelt.loc[day_before:(pd.to_datetime(empty_date) - BDay(1)).strftime('%Y-%m-%d'),features_name_ti].T.reset_index()
        derived_val.columns = ['FEATURE_NAME_DERIVED','DERIVED_VAL_BEFORE','DERIVED_VAL']
        derived_val['DERIVED_DOD'] = (derived_val['DERIVED_VAL'] - derived_val['DERIVED_VAL_BEFORE'])

        features = pd.merge(features, derived_val, left_on = 'FEATURE_NAME', right_on = 'FEATURE_NAME_DERIVED',how = 'left')

        ##### Var_meta 정보 병합
        var_meta_desc = var_meta.loc[:,['VAR_ID','VAR_NAME','CATEGORY_ID','CATEGORY_NAME','VAR_DESC']]
        var_meta_desc.columns = ['VAR_ID','VAR_NAME','CATEGORY_ID','CATEGORY_NAME','FEATURE_DESC']
        features = pd.merge(features, var_meta_desc, left_on= 'VAR_NAME', right_on = 'VAR_NAME', how = 'left')
        
        ##### Save DB 포멧으로 정렬
        features = features.loc[:,['CATEGORY_ID','CATEGORY_NAME','VAR_ID','VAR_NAME','POSTFIX_NAME','TI_NAME','FEATURE_NAME','FEATURE_DESC','FEATURE_VAL','FEATURE_DOD','DERIVED_VAL','DERIVED_DOD','SHAP_SCORE', 'UPWARD_PRESSURE']]
        features['PRED_DATE'] = empty_date
        features['PRED_TARGET_POINT'] = 'M+1' if shift == 20 else 'M+4'

        ##### 변수별 렝킹 산출
        features = features.sort_values(['SHAP_SCORE'], ascending = False)
        features = features.reset_index(drop=True)

        features['FEAT_RANK'] = list(range(1,features.shape[0]+1))

        ##### 랭킹 WOW 계산
        week_ago = (pd.to_datetime(empty_date)-BDay(5)).strftime('%Y-%m-%d')
        if len(saved.index) != 0:
            saved_week_ago = saved[saved.PRED_DATE == week_ago]
            if len(saved_week_ago.index) != 0:  
                saved_week_ago_tp = saved_week_ago[saved_week_ago.PRED_TARGET_POINT == pred_target_point]
                if (len(saved_week_ago_tp.index) != 0):
                    rank_week_ago = saved_week_ago_tp.loc[:,['FEATURE_NAME','FEAT_RANK']]
                    rank_week_ago.columns = ['FEATURE_NAME','FEAT_RANK_WEEK_AGO']
                    features = pd.merge(features,rank_week_ago,left_on='FEATURE_NAME', right_on = 'FEATURE_NAME', how = 'left')
                    features['RANK_WOW'] = features['FEAT_RANK'] - features['FEAT_RANK_WEEK_AGO']
                else:
                    print('no last week data')
                    features['RANK_WOW'] = float('nan') ## Hardcoded
            else:
                print('no last week data')
                features['RANK_WOW'] = float('nan') ## Hardcoded
        else:
            features['RANK_WOW']= float('nan') ## Hardcoded
        features = pd.merge(features,ti_meta, left_on = 'TI_NAME', right_on = 'TI_NAME', how = 'left')
        features = pd.merge(features,pf_meta, left_on = 'POSTFIX_NAME', right_on = 'POSTFIX_NAME', how = 'left')
        features['RANK_WOW'] = (-1) * features['RANK_WOW']
        features['RANK_WOW'] = features['RANK_WOW'].fillna(99999.99999) ## Hardcoded
        features.replace('','없음',inplace = True)
        
        ##### Save DB 포멧으로 정렬(최종)
        features = features.loc[:,['CATEGORY_ID','CATEGORY_NAME','VAR_ID','POSTFIX_ID','TI_ID','VAR_NAME','POSTFIX_NAME','TI_NAME','FEATURE_NAME','FEATURE_DESC','PRED_TARGET_POINT','PRED_DATE','FEATURE_VAL','FEATURE_DOD','DERIVED_VAL','DERIVED_DOD','SHAP_SCORE','UPWARD_PRESSURE','FEAT_RANK','RANK_WOW']]
        df_rank_db = df_rank_db.append(features)

'''
###############################################################
3. 결과값 종합 및 적재(empty_dates 모두 한번에)
###############################################################       
'''
df_rank_db = df_rank_db.apply(lambda x:round(x,3) if x.dtype == 'float64' else x) 
dbh.save_data(df_rank_db,'RANK_FEAT_LIST',target_db)


'''
###########################################################################
3.1 카테고리별 비중 계산 // RANK_FEAT_PRTN 
    - 기존에는 대시보드 상 일부 변수만 표출되어, 카테고리 비중을 계산했으나
      , 변경 후에는 모든 변수를 표출해주기에, 사실상 일별로 변경되지는 않음

    ++ 의견 : 중요도 비중으로 변경해도 될 것 같음
###########################################################################   
'''
empty_dates = prep.check_empty_dates('RANK_FEAT_PRTN', today, '', '', target_db, check_length = 20, column_name = 'PRED_DATE')
rank_feat = dbh.select_data('RANK_FEAT_LIST', target_db)
pred_target_points = ['M+1', 'M+4']
df_db_rank_feat_prtn = pd.DataFrame()
for pred_target_point in pred_target_points:
    empty_dates = prep.check_empty_dates('RANK_FEAT_PRTN', today, pred_target_point, '', target_db, check_length = 20, column_name = 'PRED_DATE')
    for empty_date in empty_dates:
        rank_feat_today = rank_feat[rank_feat.PRED_DATE == empty_date]
        rank_feat_today_target = rank_feat_today[rank_feat_today.PRED_TARGET_POINT == pred_target_point]

        category_count = rank_feat_today_target.groupby(['CATEGORY_ID','CATEGORY_NAME']).count().reset_index()
        category_count = category_count.loc[:,['CATEGORY_ID','CATEGORY_NAME','RANK_FEAT_ID']]
        
        ##### Count 및 비중 계산
        category_count['COUNT'] = len(rank_feat_today_target.index)
        category_count['PERCENTAGE'] = category_count['RANK_FEAT_ID'] / category_count['COUNT']
        category_count.sort_values(['PERCENTAGE','CATEGORY_ID'], ascending = False, inplace = True)
        category_count['PRED_DATE'] = empty_date
        category_count['PRED_TARGET_POINT'] = pred_target_point
        df_db_rank_feat_prtn = df_db_rank_feat_prtn.append(category_count)

if (len(empty_dates) != 0) | (len(df_db_rank_feat_prtn) != 0):
    df_db_rank_feat_prtn = df_db_rank_feat_prtn.loc[:,['PRED_DATE','PRED_TARGET_POINT','CATEGORY_ID','CATEGORY_NAME','PERCENTAGE']]
    dbh.save_data(df_db_rank_feat_prtn,'RANK_FEAT_PRTN',target_db)
else:
    dlp.logger.info('RANK is already full')                