# # -*- coding: utf-8 -*-
# def update_dbopencrack_file():
#     import os
#     import shutil
#     from pathlib import Path
#     import time

#     dir_to = os.getcwd()
#     dir_to = Path(dir_to)
#     dir_fr = dir_to.parent.parent.absolute()

#     file_fr = os.path.join(dir_fr, 'DBOpenCrack.py')
#     file_to = os.path.join(dir_to, 'DBOpenCrack.py')
#     print(f'file_fr: {file_fr}')
#     print(f'file_to: {file_to}')
#     shutil.copy(file_fr, file_to)
#     time.sleep(10)

# update_dbopencrack_file()

########################################################################################################################
# usage: DASHBOARD_1_2_7
# #######################################################################################################################
# test
def df_target_mopj():
    import os
    from crack_packages import DBHelper
    dbh = DBHelper.DBHelper()
    target = dbh.select_from_target()[['DATE','MOPJ']]
    return target

# def df_target_mopj():
#     '''
#     usage: DASHBOARD_1_2_7
#     '''
#     import os
#     import dlp
#     import pandas as pd
#     from datetime import datetime
#     import numpy as np
    
#     file_path = dlp.dataset_paths['BULKDATA']+f'/data/CRACK/'
#     recent_ver = sorted(os.listdir(file_path))[-1] # 가장 최근 날짜 폴더
    
#     df_all = pd.read_csv(file_path+recent_ver+f'/BULK/BULK_INT_DAILY_{recent_ver}.csv')
#     tmp_date = pd.DataFrame(pd.date_range('2015-01-01', datetime.today(), freq='B'), columns=['DATE'])
#     tmp_date['DATE'] = tmp_date.DATE.apply(lambda x: str(x)[:10])
#     target_mopj = pd.merge(tmp_date,
#                            df_all[['Date', 'DAILY$NAPH$MOPJ']].rename(columns={'Date':'DATE', 'DAILY$NAPH$MOPJ':'MOPJ'}),
#                            on='DATE', how='left')
#     mopj_fillna = []
#     for i in range(len(target_mopj)): # 2015-01-01일자 mopj값은 무조건 있어야 함 
#         if np.isnan(target_mopj.MOPJ[i]):
#             mopj_fillna.append(mopj_fillna[-1])
#         else:
#             mopj_fillna.append(target_mopj.MOPJ[i])

#     target_mopj['MOPJ'] = mopj_fillna
    
#     return target_mopj

def df_target(target=None, target_end_date=None):
    '''
    usage: DASHBOARD_1_2_7
    '''
    from crack_packages import DBOpenCrack
    import pandas as pd
    import numpy as np
    from functools import reduce
    from datetime import datetime

    if target_end_date == None:
        # target 데이터에서 end_date 지정하기
        raise ValueError('define target_end_date.. (YYYY-MM-DD)')
    else:
        target_end_date = str(target_end_date)

    target_var = f'{target}_VAL'

    dbo = DBOpenCrack.DBOpenCrack(True, 'RECENT')
    df = pd.DataFrame()
    if target == 'CRACK':
        df = pd.concat([df, dbo.select_from_target_crack()], axis=0, ignore_index=True)
    elif target == 'BRENT':
        df = pd.concat([df, dbo.select_from_target_brent()], axis=0, ignore_index=True)
    else:
        raise ValueError("Need to choose target between 'CRACK' and 'BRENT'..")

    # check date duplicates
    dup = df[df.duplicated(['DATE'], keep=False)].copy()
    if len(dup) != 0:
        raise ValueError(f'There are duplicates in DATE column.. {dup.DATE.unique()}')
    else:
        del dup

    # 2015-01-01 부터 오늘 Business day 날짜 없애기
    len_bizday = pd.DataFrame({'DATE': pd.date_range(start=df.DATE.min(), end=df.DATE.max(), freq='b').strftime('%F').tolist()})
    df = pd.merge(len_bizday, df, on='DATE', how='left')

    # Business Days 기준 )
    # DB 내 target 데이터의 [최근 날짜] 와 [조회시점 (target_end_date)] 사이에 데이터가 없을 경우,
    # 1. target 에서 [최근 날짜] 로 [조회시점 (today)] 까지 forward fill 실행
    # 2. CHGRAT 재산출
    missing_values = df[f'{target}_VAL'].isnull().sum()

    if missing_values != 0:

        result = df[['DATE', f'{target}_VAL']].fillna(method='ffill').copy()
        for shift_len in range(10, 80, 10):
            df_daily = df[['DATE', f'{target}_VAL']].fillna(method='ffill').copy()
            df_daily.drop(f'{target}_CHGRAT{shift_len}', axis=1, inplace=True, errors='ignore')
            df_daily[f'{target}_CHGVAL{shift_len}'] = df_daily[target_var] - df_daily[target_var].shift(shift_len)
            df_daily[f'{target}_CHGRAT{shift_len}'] = df_daily[f'{target}_CHGVAL{shift_len}'] / abs(df_daily[target_var].shift(shift_len))
            df_daily.drop([f'{target}_CHGVAL{shift_len}', target_var], axis=1, inplace=True)
            df_daily[f'{target}_CHGRAT{shift_len}'].fillna(method='bfill', inplace=True)

            result = pd.merge(result, df_daily, on='DATE', how='left')
        print('CHGRAT 재산출 완료!')
        result['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
        if target == 'BRENT':
            result = result[['DATE', 'BRENT_VAL', 'UPDATE_DATE']]
        return result
    else:
        del missing_values
        return df

def calc_mean(lst):
    '''
    usage: DASHBOARD_1_2_7
    '''
    import numpy as np
    num = list(np.cumsum(lst))
    den = list(range(1, len(lst)+1))
    return [i[0]/i[1] for i in zip(num, den)]

def col_minmax_val():
    '''
    usage: DASHBOARD_1_2_7
    '''
    return {3: ['CRACK_PREV_THREE_YR_MAX_VAL', 'CRACK_PREV_THREE_YR_MIN_VAL'],
            1: ['CRACK_PREV_YR_MAX_VAL', 'CRACK_PREV_YR_MIN_VAL'],
            0.5: ['CRACK_PREV_SIX_M_MAX_VAL', 'CRACK_PREV_SIX_M_MIN_VAL']}

def table_crack_daily(df_target=None, start_date=None, end_date=None):
    '''
    usage: DASHBOARD_1_2_7
    '''
    import pandas as pd
    from pandas.tseries.offsets import BDay
    from dateutil.relativedelta import relativedelta
    from datetime import datetime
    from crack_packages import DBOpenCrack
    dbo = DBOpenCrack.DBOpenCrack(True, 'RECENT')
    crack = dbo.select_from_target_crack()
    
    today = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    
    result = pd.DataFrame(columns=['DATE', 'DATE_HALF_M', 'CRACK_VAL', 'CRACK_PREV_DAY_VAL', 'CRACK_PREV_DAY_CHGVAL', 'CRACK_PREV_DAY_CHGRAT', 'CRACK_HALF_M_MEAN',
                                   'CRACK_PREV_THREE_YR_MAX_VAL', 'CRACK_PREV_YR_MAX_VAL', 'CRACK_PREV_SIX_M_MAX_VAL',
                                   'CRACK_PREV_THREE_YR_MIN_VAL', 'CRACK_PREV_YR_MIN_VAL', 'CRACK_PREV_SIX_M_MIN_VAL', 
                                   'UPDATE_DATE'])
    
    map_nm = col_minmax_val()
    df_target = df_target[['DATE', 'CRACK_VAL']]
    for date in pd.date_range(start=start_date, end=end_date, freq='B').strftime('%Y-%m-%d'):
        target = df_target[df_target.DATE <= date].copy()

        past_end = target.DATE.max()
        for yrs in map_nm:
            past_start = pd.to_datetime(past_end)
            past_start = (past_start - relativedelta(years=yrs)).strftime('%Y-%m-%d') if type(yrs) == int else (past_start - relativedelta(months=int(12*yrs))).strftime('%Y-%m-%d')
            past_len = len(pd.date_range(start=past_start, end=past_end, freq='B'))
            for l in map_nm[yrs]:
                print('CRACK_DAILY >> start:', past_start, 'end:', past_end, l)
                if past_len < len(target):
                    if 'MAX' in l:
                        target[l] = target['CRACK_VAL'].rolling(past_len).max()
                    elif 'MIN' in l:
                        target[l] = target['CRACK_VAL'].rolling(past_len).min()
                else:
                    if 'MAX' in l:
                        target[l] = target['CRACK_VAL'].max()
                    elif 'MIN' in l:
                        target[l] = target['CRACK_VAL'].min()
                del l
            del yrs, past_len

        result = pd.concat([result, target.iloc[[-1], :]], axis=0, ignore_index=True)
    
    result['DATE_HALF_M'] = [x[:-3]+'_1H' if int(x.split('-')[-1]) <= 15 else x[:-3]+'_2H' for x in result['DATE']]
    # result['CRACK_PREV_DAY_VAL'] = result['CRACK_VAL'].shift(1)
    result['PREV_DATE'] = result['DATE'].apply(lambda x: (pd.to_datetime(x) - BDay(1)).strftime('%F'))
    for dt in result.PREV_DATE:
        prev_c_val = df_target[df_target.DATE == dt].CRACK_VAL.unique()[0]
        result.loc[result[result.PREV_DATE == dt].index, 'CRACK_PREV_DAY_VAL'] = prev_c_val
        del dt, prev_c_val
    result.drop('PREV_DATE', axis=1, inplace=True, errors='ignore')
    result['CRACK_PREV_DAY_CHGVAL'] = result['CRACK_VAL'] - result['CRACK_PREV_DAY_VAL']
    result['CRACK_PREV_DAY_CHGRAT'] = result['CRACK_PREV_DAY_CHGVAL'] / abs(result['CRACK_PREV_DAY_VAL'])
    result['UPDATE_DATE'] = today
    
    # 반월 평균값 계산
    temp = result.groupby('DATE_HALF_M')['CRACK_VAL'].apply(calc_mean)
    temp = temp.reset_index().apply(pd.Series.explode).reset_index(drop=True)
    result['CRACK_HALF_M_MEAN'] = temp['CRACK_VAL'].copy()
    
    return result.drop('DATE_HALF_M', axis=1)

########################################################################################################################
# usage: DASHBOARD_3_4_5_6
# #######################################################################################################################
def ensemble_table(pred_date=None):
    '''
    usage: DASHBOARD_3_4_5_6
    '''
    from crack_packages import DBOpenCrack
    import pandas as pd
    import numpy as np
    from datetime import datetime
    from calendar import monthrange
    dbo = DBOpenCrack.DBOpenCrack(True, 'RECENT')

    today = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    cols_ = ['PRED_DATE', 'MDL_NM', 'TARGET_HALF_M', 'MDL_ADJ_VAL', f'MDL_ADJ_CHGVAL', f'MDL_ADJ_CHGRAT', 'UPDATE_DATE']
    result = pd.DataFrame(columns=cols_)

    ens = dbo.select_from_crack_pred_ens_half_m()
    lst_thm = ens.TARGET_HALF_M.unique().tolist()
    lst_thm.sort()
    
    # 중복 데이터 확인
    dup = ens[ens.duplicated(['PRED_DATE', 'TARGET_HALF_M'], keep=False)].copy().sort_values(by='PRED_DATE')
    print(f'Duplicates for date = {dup.PRED_DATE.unique().tolist()}')
    print(f'min pred_date: {ens.PRED_DATE.min()}, max pred_date: {ens.PRED_DATE.max()}')
    
    # ENS 데이터 필터 및 필요 COLUMN 산출
    df_ens_ = ens[['PRED_DATE', 'TARGET_HALF_M', 'ENS_ADJ_VAL', 'INF_ADJ_VAL', 'DAR_ADJ_VAL', 'UPDATE_DATE']].copy().sort_values(
        by=['PRED_DATE', 'TARGET_HALF_M', 'UPDATE_DATE'], ignore_index=True).drop_duplicates(
        ['PRED_DATE', 'TARGET_HALF_M'], keep='last')
    print(f'shape before dropping duplicates: {ens.shape}')
    print(f'shape after dropping duplicates: {df_ens_.shape}')
    df_ens_ = df_ens_[df_ens_.PRED_DATE == pred_date]

    for col_name in ['ENS_ADJ_VAL', 'INF_ADJ_VAL', 'DAR_ADJ_VAL']:
        df_ens = df_ens_.copy()
        cols = ['PRED_DATE', 'MDL_NM', 'TARGET_HALF_M', col_name, f'{col_name[:-4]}_CHGVAL', f'{col_name[:-4]}_CHGRAT', 'UPDATE_DATE']

        drop_col = []
        if col_name == 'ENS_ADJ_VAL':
            drop_col = ['INF_ADJ_VAL', 'DAR_ADJ_VAL']
        if col_name == 'INF_ADJ_VAL':
            drop_col = ['ENS_ADJ_VAL', 'DAR_ADJ_VAL']
        if col_name == 'DAR_ADJ_VAL':
            drop_col = ['INF_ADJ_VAL', 'ENS_ADJ_VAL']
        df_ens.drop(columns=drop_col, axis=1, inplace=True)

        first_thm = df_ens.TARGET_HALF_M.unique()[0]
        zero_thm = lst_thm[lst_thm.index(first_thm)-1]
        zero_ens = ens[ens.TARGET_HALF_M == zero_thm][['PRED_DATE', 'TARGET_HALF_M', col_name, 'UPDATE_DATE']].iloc[[-1], :]
        df_ens = pd.concat([zero_ens, df_ens], axis=0, ignore_index=True)
        df_ens[f'{col_name[:-4]}_CHGVAL'] = df_ens[col_name] - df_ens[col_name].shift(1)
        df_ens[f'{col_name[:-4]}_CHGRAT'] = df_ens[f'{col_name[:-4]}_CHGVAL'] / abs(df_ens[col_name].shift(1))
        df_ens = df_ens.iloc[1:, :]
        df_ens['MDL_NM'] = col_name[:3]
        df_ens = df_ens[cols]
        df_ens.columns = cols_
        result = pd.concat([result, df_ens], axis=0, ignore_index=True)
        del col_name, drop_col, zero_thm, zero_ens, cols

    return result



def cal_accr(pred_date, df=None, mdl_type='ADJ'):
    '''
    2023-01-18 ver. (기존 함수 수정)
    크랙 반월 예측값 정확도 산출 함수
    
    # ------------------------------------------------ 정확도 종류 ------------------------------------------------ #
    # 방향 정확도 (DIREC): 정확도 산출 기간에서, 예측한 6반월물과 실제 6반월의 Correlation이 0.5이상인 pred_date비율
    # 추세 정확도 (TREND): 정확도 산출 기간에서, 예측한 6반월의 변화 방향이 실제 6반월의 변화 방향과 일치하는 경우 
    # 구간 정확도 (BOUND):
    # 예측 정확도 (ACCR):
    
    (기존 함수에 df 인자 받아서 일단 추가 해 놓음 -> 아래에서 쓰이지 X)
    
    Args:
        pred_date(str): 현재 데이터 프레임의 Date 컬럼명 (해당 컬럼 데이터타입: datetime)
        mdl_type(str): 'ADJ' or 'ORG' 
                        ---> 정확도 산출할 모델 예측값 보정 전/후 버전 선택 (ORG 버전에는 앙상블 값 (ENS) 없음)
    Returns:
        pandas.DataFrame(columns=['DATE', 'MDL_NM', 'TARGET_HALF_M_FROM', 'TARGET_HALF_M_TO', 
                                    'ACCR', 'BOUND', 'DIREC', 'TREND', 'UPDATE_DATE'])
                                    
        + return을 crack_pred 로 설정할 경우 (대시보드 버전)
        pandas.DataFrame(columns=['DATE', 'MDL_NM', 'ACCR_TYPE', 'TARGET_HALF_M_FROM', 'TARGET_HALF_M_TO', 'VALUE', 'UPDATE_DATE'])
    '''
    
    from crack_packages import DBOpenCrack
    import pandas as pd
    import numpy as np
    from datetime import datetime
    from calendar import monthrange
    
    dbh = DBOpenCrack.DBOpenCrack(False, 'RECENT')
    
    pred_half_m = pred_date[:-3]+'_1H' if pred_date[-2:]<='15' else pred_date[:-3]+'_2H' # 예측 시점을 포함한 반월 명
    mdl_type = 'ADJ' # or 'ORG' # 보정 전/후, 정확도 산출 위한 예측값 타입 설정
    
    # 보정 전/후 (mdl_type)에 따른 예측 값 컬럼 명 가져올 수 있도록
    if mdl_type == 'ADJ': # default
        mdl_col_dict = {'ENS': 'ENS_ADJ_VAL', 'DAR': 'DAR_ADJ_VAL', 'INF':'INF_ADJ_VAL'} 
    elif mdl_type == 'ORG':
        mdl_col_dict = {'DAR': 'DAR_ORG_VAL', 'INF':'INF_ORG_VAL'} 
        
        
    # 정확도 산출을 위한 크랙 실제값 데이터 정리
    df_crack = dbh.select_from_target_crack()[['DATE', 'CRACK_VAL']]
    # 반월 컬럼 생성
    df_crack['HALF_M'] = [date[:-3]+'_1H' if int(date[-2:])<=15 else date[:-3]+'_2H' for date in df_crack.DATE] 

    # 크랙 반월물 데이터 생성
    df_crack_half_m = df_crack.groupby('HALF_M').mean().reset_index()
    # 예측값데이터와 merge 할 수 있도록 col_name 맞춰주기
    df_crack_half_m.rename(columns={'HALF_M':'TARGET_HALF_M'}, inplace=True) 
    # 구간정확도 산출을 위한 ±$13 바운더리 컬럼 추가 (약 $9인 크랙 일별 변동폭 ± 오차 50% (9*1.5 = 13.5))
    df_crack_half_m['UPPER'] = df_crack_half_m.CRACK_VAL+13 
    df_crack_half_m['LOWER'] = df_crack_half_m.CRACK_VAL-13
    
    
    # 아래 for문에서 생성되는 모든 모델의 정확도 결과 DF하나로 취합
    crack_pred_accr = pd.DataFrame()
    result = pd.DataFrame()
    
    for mdl_nm in mdl_col_dict: # 모델별 정확도 산출
        # 예측 결과 불러오기 (정확도 산출할 모델의 결과만 추출)
        pred_half_m_rslt = dbh.select_from_crack_pred_ens_half_m()[['PRED_DATE', 'TARGET_HALF_M', mdl_col_dict[mdl_nm], 'UPDATE_DATE']]
        
        # update date이 다른 중복데이터가 있을 경우를 대비하여, update date기준 최근 예측값을 남기고 중복데이터 제거
        pred_half_m_rslt = pred_half_m_rslt.sort_values(by=['PRED_DATE', 'TARGET_HALF_M', 'UPDATE_DATE'], ignore_index=True) 
        pred_half_m_rslt = pred_half_m_rslt.drop_duplicates(['PRED_DATE', 'TARGET_HALF_M'], keep='last').drop(columns=['UPDATE_DATE'])

        # 예측 시점을 포함한 반월 기준, 그 이전 12개 반월 리스트 (6개월)
        acc_target_half_m_lst = sorted(pred_half_m_rslt[pred_half_m_rslt.TARGET_HALF_M<pred_half_m].TARGET_HALF_M.unique())[-12:]

        # 위의 12개 반월만을 타겟 반월로 예측한 예측 시점 (pred_date) 리스트
        # (하나의 예측 시점에서 예측한 6개의 반월이 모두 위의 12개 반월에 포함되어야 함)
        df_tmp_pred_date = pd.DataFrame(pred_half_m_rslt.query("TARGET_HALF_M in @acc_target_half_m_lst").PRED_DATE.value_counts() == 6)
        acc_pred_date_lst = sorted(df_tmp_pred_date[df_tmp_pred_date.PRED_DATE==True].index.tolist())

        # 위의 조건을 모두 만족한 예측 시점들의 예측결과만 추출
        # (예측 시점 기준 3개월 반, 타겟 반월 기준 6개월 (12반월))
        df_tmp_pred_rslt = pred_half_m_rslt.query("PRED_DATE in @acc_pred_date_lst").reset_index(drop=True)
        # TARGET_HALF_M 기준으로 예측값 데이터에 크랙 실제값 데이터 merge (TARGET_HALF_M별 비교 위해)
        df_tmp_pred_rslt = pd.merge(df_tmp_pred_rslt, df_crack_half_m, on='TARGET_HALF_M', how='left') 


        
        #------------------------------------- 1. 방향정확도 산출 (방향/추세) --> DIREC/TREND -------------------------------------#
        # 방향 정확도 (DIREC): 정확도 산출 기간에서, 예측한 6반월물과 실제 6반월의 Correlation이 0.5이상인 pred_date비율
        # 추세 정확도 (TREND): 정확도 산출 기간에서, 예측한 6반월의 변화 방향이 실제 6반월의 변화 방향과 일치하는 경우 
        #                            (상승/하락 2개 기준으로 첫반월->끝반월 방향 일치 여부 판별)

        # 반월 예측 결과에서 필요한 컬럼만 가지고 오기
        df_direc_trent_rslt = df_tmp_pred_rslt[['PRED_DATE', 'TARGET_HALF_M', mdl_col_dict[mdl_nm], 'CRACK_VAL']].copy() 
        # 예측 시점 별 데이터 모으기 (하나의 예측 일자에 대하여 (row) 각각의 6반월물 값들이 하나의 컬럼에 리스트 형식으로 들어가도록)
        df_direc_trent_rslt = df_direc_trent_rslt.groupby(['PRED_DATE']).agg({'TARGET_HALF_M': list, mdl_col_dict[mdl_nm]: list, 'CRACK_VAL': list}).reset_index() 

        # 방향 정확도
        df_direc_trent_rslt['CRACK_CORR'] = [np.corrcoef(actual, pred)[0][1] for actual, pred \
                                             in zip(df_direc_trent_rslt['CRACK_VAL'], df_direc_trent_rslt[mdl_col_dict[mdl_nm]])]
        df_direc_trent_rslt['DIREC'] = df_direc_trent_rslt['CRACK_CORR'].apply(lambda x: 1 if x>=0.5 else 0) # corr. coef.가 0.5 이상이면 1, 미만이면 0

        # 추세 정확도
        df_direc_trent_rslt['CRACK_VAL_TREND'] = [1 if real_crack[0]<real_crack[-1] else -1 for real_crack in df_direc_trent_rslt.CRACK_VAL]
        df_direc_trent_rslt[f'{mdl_col_dict[mdl_nm]}_TREND'] = [1 if pred_crack[0]<pred_crack[-1] else -1 for pred_crack in df_direc_trent_rslt[mdl_col_dict[mdl_nm]]]
        df_direc_trent_rslt['TREND'] = [1 if actual==pred else 0 for actual, pred \
                                               in zip(df_direc_trent_rslt['CRACK_VAL_TREND'], df_direc_trent_rslt[f'{mdl_col_dict[mdl_nm]}_TREND'])]


        #---------------------------------------------- 2. 구간 정확도 산출 --> BOUND ----------------------------------------------#
        # Crack 실제값 ±$13 사이에 예측값 존재 여부

        # 예측값 별 정확도 조건 만족 여부
        df_tmp_bound_rslt = df_tmp_pred_rslt.copy()
        df_tmp_bound_rslt['BOUND'] = [1 if (df_tmp_bound_rslt[mdl_col_dict[mdl_nm]][i]<=df_tmp_bound_rslt['UPPER'][i]) and \
                                          (df_tmp_bound_rslt[mdl_col_dict[mdl_nm]][i]>=df_tmp_bound_rslt['LOWER'][i]) else 0 for i in range(len(df_tmp_bound_rslt))]
        # 예측 시점 별 구간 정확도
        df_bound_rslt = df_tmp_bound_rslt.groupby('PRED_DATE').mean().reset_index()[['PRED_DATE','BOUND']]

        
        #---------------------------------------------- 2. 예측 정확도 산출 --> ACCR ----------------------------------------------#
        # 100 - 예측오차율(MAPE)

        # 예측값 별 정확도 예측 정확도 산출
        df_tmp_accr_rslt = df_tmp_pred_rslt.drop(columns=['UPPER', 'LOWER']).copy()
        df_tmp_accr_rslt['CRACK_ACCR_ACTUAL'] = 1  - abs((df_tmp_accr_rslt[mdl_col_dict[mdl_nm]]-df_tmp_accr_rslt.CRACK_VAL)/df_tmp_accr_rslt.CRACK_VAL) # 1-MAPE
        df_tmp_accr_rslt['ACCR'] = df_tmp_accr_rslt['CRACK_ACCR_ACTUAL'].apply(lambda x: x if x<1 and x>=0 else 0) # 1-MAPE가 1이상, 0미만인 값들을 모두 0으로 

        # 예측 시점 별 예측 정확도 
        df_accr_rslt = df_tmp_accr_rslt.groupby('PRED_DATE').mean().reset_index()[['PRED_DATE', 'ACCR']]


        #################################################### 예측 시점 별 정확도 ####################################################
        df_pred_result = pd.merge(df_direc_trent_rslt[['PRED_DATE', 'DIREC', 'TREND']], df_bound_rslt, on='PRED_DATE')
        df_pred_result = pd.merge(df_pred_result, df_accr_rslt, on = 'PRED_DATE')
        df_pred_result['TARGET_HALF_M_FROM'] = [min(half_m) for half_m in df_direc_trent_rslt.TARGET_HALF_M]
        df_pred_result['TARGET_HALF_M_TO'] = [max(half_m) for half_m in df_direc_trent_rslt.TARGET_HALF_M]

        ########################################### 예측 시점 별 정확도 평균 (대시보드용) ############################################
        # -----> 필요시 return 값 수정해서 사용할 것
        df_crack_pred_accr = pd.DataFrame({'DATE':[pred_date]*4, 'MDL_NM':[mdl_nm]*4, # 4 --> Crack 정확도 종류
                                            'ACCR_TYPE':df_pred_result.mean().index.tolist(),
                                            'TARGET_HALF_M_FROM':[df_pred_result.TARGET_HALF_M_FROM.min()]*4, 
                                            'TARGET_HALF_M_TO':[df_pred_result.TARGET_HALF_M_TO.max()]*4,
                                            'VALUE': df_pred_result.mean().values.tolist(),
                                            'UPDATE_DATE':[datetime.today().strftime('%Y-%m-%d %H:%M:%S')]*4})
        crack_pred_accr = pd.concat((crack_pred_accr, df_crack_pred_accr))
        
        ####################################### 예측 시점 별 정확도 평균 (기존 함수 return 값) #######################################

        df_result = pd.DataFrame({'DATE':[pred_date], 'MDL_NM':[mdl_nm], 
                               'TARGET_HALF_M_FROM':[df_pred_result.TARGET_HALF_M_FROM.min()],
                               'TARGET_HALF_M_TO':[df_pred_result.TARGET_HALF_M_TO.max()],
                               'DIREC': [df_pred_result.DIREC.mean()], 'TREND': [df_pred_result.TREND.mean()],
                               'BOUND': [df_pred_result.BOUND.mean()], 'ACCR': [df_pred_result.ACCR.mean()], 
                               'UPDATE_DATE':[datetime.today().strftime('%Y-%m-%d %H:%M:%S')]})
        result = pd.concat((result, df_result))
        
    return result 
    # return df_crack_pred_accr

def cal_accr2(pred_date=None, df=None, type_=None):
    '''
    usage: DASHBOARD_3_4_5_6
    '''
    from crack_packages import DBOpenCrack
    import pandas as pd
    import numpy as np
    from datetime import datetime
    from calendar import monthrange
    dbo = DBOpenCrack.DBOpenCrack(True, 'RECENT')

    today = datetime.today().strftime('%Y-%m-%d %H:%M:%S')

    result = pd.DataFrame()
    
    map_mdl_col = {}
    if type_ == 'ADJ':
        map_mdl_col.update({'ENS': 'ENS_ADJ_VAL', 'DAR': 'DAR_ADJ_VAL', 'INF':'INF_ADJ_VAL'})
    if type_ == 'BRENT':
        map_mdl_col.update({'BRENT': 'BRENT_ADJ_VAL'})
    
    for mdl_nm in map_mdl_col:
        ##########################################################
        # 최근 6개월 반월 기준, 6개의 반월물 값이 있는 pred_date 찾기
        lst_half_m = pd.date_range(start='2015-01-01', end=datetime.today().strftime('%F')).strftime('%F').tolist()
        lst_half_m = [x for x in lst_half_m if x <= pred_date]
        lst_half_m = [x[:-3]+'_1H' if int(x[-2:]) <= 15 else x[:-3]+'_2H' for x in lst_half_m]
        lst_half_m = sorted(list(set(lst_half_m)))

        pred_date_start = lst_half_m[-14].replace('_1H', '-01').replace('_2H', '-16')
        pred_date_end = lst_half_m[-8]
        pred_date_end = pred_date_end[:-2] + str(monthrange(year=int(pred_date_end.split('-')[0]), month=int(pred_date_end.split('-')[1][:2]))[1])
        contains_half_m = lst_half_m[-13:-1]
        print(f'pred_date_start: {pred_date_start}')
        print(f'pred_date_end: {pred_date_end}')
        print(f'TARGET_HALF_M: {contains_half_m}')

        # 정확도 산출
        # 1. 예측정확도,  2. 구간정확도,  3. 방향정확도 (방향, 추세)
        crack = df_target(target='CRACK', target_end_date=pred_date)
        crack = crack[['DATE', 'CRACK_VAL']]
        crack['TARGET_HALF_M'] = [x[:-3]+'_1H' if int(x[-2:]) <= 15 else x[:-3]+'_2H' for x in crack['DATE']]
        crack = crack.groupby('TARGET_HALF_M', as_index=False).CRACK_VAL.mean()
        crack['UPPER'] = crack.CRACK_VAL + 13
        crack['LOWER'] = crack.CRACK_VAL - 13

        ##########################################################
        # 정확도 테이블 산출시, DB 에 적재되어 있는 데이터 사용
        # INF, DAR, INF - df parameter 미사용
        ens = dbo.select_from_crack_pred_ens_half_m()
        # BRENT - df parameter 사용
        if type_ == 'BRENT':
            ens = df.copy()
        accu = ens[['PRED_DATE', 'TARGET_HALF_M', map_mdl_col[mdl_nm], 'UPDATE_DATE']].copy().sort_values(
            by=['PRED_DATE', 'TARGET_HALF_M', 'UPDATE_DATE'], ignore_index=True).drop_duplicates(
            ['PRED_DATE', 'TARGET_HALF_M'], keep='last')
        accu = accu[(accu.PRED_DATE >= pred_date_start) & (accu.PRED_DATE <= pred_date_end)]
        accu = accu[accu.TARGET_HALF_M.str.contains('|'.join(lst_half_m))]
        accu = pd.merge(accu, crack, on='TARGET_HALF_M', how='left').rename(columns={'TARGET_HALF_M': 'HALF_M'})

        # > 1. 예측정확도
        accu['CRACK_ACCR'] = 1 - (accu[map_mdl_col[mdl_nm]] - accu['CRACK_VAL']).abs() / accu['CRACK_VAL']
        accu['CRACK_ACCR'] = [0 if x >= 1 else 0 if x < 0 else x for x in accu['CRACK_ACCR'].tolist()]

        # > 2. 구간정확도
        accu['CRACK_BOUND'] = (accu[map_mdl_col[mdl_nm]] <= accu['UPPER']) & (accu[map_mdl_col[mdl_nm]] >= accu['LOWER'])
        accu['CRACK_BOUND'] = [1 if x==True else 0 for x in accu['CRACK_BOUND']]

        # > 3. 방향정확도
        temp = accu.groupby(['PRED_DATE']).agg({'HALF_M': list, map_mdl_col[mdl_nm]: list, 'CRACK_VAL': list}).reset_index()
        temp['CORR'] = np.nan
        for ind in temp.index:
            lst_adj_val = temp.loc[ind, map_mdl_col[mdl_nm]]
            lst_crack_val = temp.loc[ind, 'CRACK_VAL']
            temp.loc[ind, 'CORR'] = pd.DataFrame(lst_adj_val).corrwith(pd.DataFrame(lst_crack_val)).values[0]
            del ind, lst_adj_val, lst_crack_val
        temp['CORR_'] = [1 if x > 1 else 0 if x < 0 else x for x in temp['CORR'].tolist()]
        temp['CORR_'] = [1 if x >= 0.5 else 0 for x in temp['CORR_'].tolist()]

        # 답지
        # > (첫 반월물 실제값 < 마지막 반월물 실제값 = 1 (상승))
        answer = temp['CRACK_VAL'].apply(lambda x: x[0]) < temp['CRACK_VAL'].apply(lambda x: x[-1]) 
        answer = [1 if x == True else 0 for x in answer.values]

        # 답지 -> 예측 (방향정확도 - 방향)
        # > (첫 반월물 실제값 < 마지막 반월물 예측값 = 1 (상승))
        answer_direc = temp['CRACK_VAL'].apply(lambda x: x[0]) < temp[map_mdl_col[mdl_nm]].apply(lambda x: x[-1]) 
        answer_direc = [1 if x == True else 0 for x in answer_direc.values]
        answer_direc = [x==y for x,y in zip(answer, answer_direc)]

        # 예측 -> 예측 (방향정확도 - 추세)
        # > (첫 반월물 예측값 < 마지막 반월물 예측값 = 1 (상승))
        answer_trend = temp[map_mdl_col[mdl_nm]].apply(lambda x: x[0]) < temp[map_mdl_col[mdl_nm]].apply(lambda x: x[-1]) 
        answer_trend = [1 if x == True else 0 for x in answer_trend.values]
        answer_trend = [x==y for x,y in zip(answer, answer_trend)]

        result_ = pd.DataFrame({'DATE': [pred_date], 'MDL_NM': [mdl_nm], 'TARGET_HALF_M_FROM': [contains_half_m[0]], 'TARGET_HALF_M_TO': [contains_half_m[-1]],
                                 'ACCR': [accu['CRACK_ACCR'].mean()], 'BOUND': [accu['CRACK_BOUND'].mean()],
                                 'DIREC': [np.mean(temp.CORR_)], 'TREND': [np.mean(answer_trend)], 'UPDATE_DATE': [today]})
        result = pd.concat([result, result_], axis=0, ignore_index=True)

        del mdl_nm, lst_half_m, pred_date_start, pred_date_end, contains_half_m, crack, ens, accu, temp, answer, answer_direc, answer_trend, result_

    return result

def Crack_Trend(pred_date):
    '''
    usage: DASHBOARD_3_4_5_6
    '''
    from crack_packages import DBOpenCrack
    import pandas as pd
    import numpy as np
    from datetime import datetime
    from calendar import monthrange
    dbo = DBOpenCrack.DBOpenCrack(True, 'RECENT')
    
    #########################################################################
    # Method 4
    #########################################################################
    # 1. ENS Data
    ens = dbo.select_from_crack_pred_ens_half_m()
    
    ## 중복 제거 
    dup = ens[ens.duplicated(['PRED_DATE', 'TARGET_HALF_M'], keep=False)].copy().sort_values(by='PRED_DATE')
    #print(f'Duplicates for date = {dup.PRED_DATE.unique().tolist()}')

    df_ens = ens[['PRED_DATE', 'TARGET_HALF_M', 'ENS_ADJ_VAL']].copy().sort_values(
        by=['PRED_DATE', 'TARGET_HALF_M'], ignore_index=True).drop_duplicates(
        ['PRED_DATE', 'TARGET_HALF_M'], keep='last')
    #print(f'shape before dropping duplicates: {ens.shape}')
    #print(f'shape after dropping duplicates: {df_ens.shape}')

    # 2. Import 날짜
    date = pred_date
    
    # 3. 상위 90%/하위 10% 산출
    TARGET_M_list = df_ens.query('PRED_DATE == @date').TARGET_HALF_M.unique().tolist()

    ens_t = df_ens.query('PRED_DATE == @date')

    bottom = pd.DataFrame({'bottom': df_ens.query('PRED_DATE <= @date and TARGET_HALF_M in @TARGET_M_list').groupby('TARGET_HALF_M')['ENS_ADJ_VAL'].quantile(0.1)})
    top = pd.DataFrame({'top': df_ens.query('PRED_DATE <= @date and TARGET_HALF_M in @TARGET_M_list').groupby('TARGET_HALF_M')['ENS_ADJ_VAL'].quantile(0.9)})

    result = pd.concat([ens_t.set_index('TARGET_HALF_M'), bottom, top], axis=1, join='outer')
    
    if (result.ENS_ADJ_VAL < result.bottom).any():
        ## 예외 처리 (신뢰구간 벗어나는 값 수정)
        for lower_target in result.query('ENS_ADJ_VAL < bottom').index:
            result.loc[lower_target, 'bottom'] = df_ens.query('PRED_DATE <= @date and TARGET_HALF_M in @lower_target').groupby('TARGET_HALF_M')['ENS_ADJ_VAL'].min().values

    if (result.ENS_ADJ_VAL > result.top).any():
        for higher_target in result.query('ENS_ADJ_VAL > bottom').index:
            result.loc[higher_target, 'top'] = df_ens.query('PRED_DATE <= @date and TARGET_HALF_M in @higher_target').groupby('TARGET_HALF_M')['ENS_ADJ_VAL'].max().values

    return(result)

def Crack_Trend_Detail(pred_date):
    '''
    usage: DASHBOARD_3_4_5_6
    '''
    from crack_packages import DBOpenCrack
    import pandas as pd
    import numpy as np
    from datetime import datetime
    from calendar import monthrange
    dbo = DBOpenCrack.DBOpenCrack(True, 'RECENT')
    
    today = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    #########################################################################
    # Method 5
    #########################################################################
    # 1. ENS Data
    ens = dbo.select_from_crack_pred_ens_half_m()

    ## 중복 제거 
    dup = ens[ens.duplicated(['PRED_DATE', 'TARGET_HALF_M'], keep=False)].copy().sort_values(by='PRED_DATE')
    #print(f'Duplicates for date = {dup.PRED_DATE.unique().tolist()}')

    df_ens = ens[['PRED_DATE', 'TARGET_HALF_M', 'ENS_ADJ_VAL']].copy().sort_values(
        by=['PRED_DATE', 'TARGET_HALF_M'], ignore_index=True).drop_duplicates(
        ['PRED_DATE', 'TARGET_HALF_M'], keep='last')
    
    df_ens.PRED_DATE = pd.to_datetime(df_ens.PRED_DATE)

    # 2. Import 날짜
    date = pred_date
    TARGET_M_list = df_ens.query('PRED_DATE == @date').TARGET_HALF_M.unique().tolist()

    ens_t = df_ens.query('PRED_DATE <= @date and TARGET_HALF_M in @TARGET_M_list')
    
    ## 20 ~ 40
    ens_t['DAY'] = df_ens.query('PRED_DATE <= @date and TARGET_HALF_M in @TARGET_M_list').groupby('TARGET_HALF_M')[['PRED_DATE']].rank(method='min', ascending=False).astype('int')
    ens_t['RANGE'] = ens_t.DAY.apply(lambda x: 20 if x <= 20 else 40 if x <= 40 else 60)

    
    
    ens_t = ens_t.set_index('TARGET_HALF_M')
    ens_t = ens_t[['PRED_DATE', 'ENS_ADJ_VAL', 'RANGE']]
    ens_t['UPDATE_DATE'] = today
    ens_t.PRED_DATE = ens_t.PRED_DATE.apply(lambda x: x.strftime('%F'))
    
    return(ens_t)

########################################################################################################################
# usage: DASHBOARD_8
# #######################################################################################################################
def calc_mopj_pred_half_m(start_date=None, end_date=None):
    '''
    TODO: export csv to local 확인하기
    
    usage: DASHBOARD_8
    '''
    import datetime
    import pandas as pd
    import numpy as np
    from crack_packages import DBHelper
    dbh = DBHelper.DBHelper()

    base_pred_rslt = dbh.select_from_base_pred_rslt()
    base_pred_rslt = base_pred_rslt[base_pred_rslt.MODEL_ID.str.contains('CMB')].copy().reset_index(drop=True)
    cols = ['PRED_DATE', 'PRED_TARGET_POINT', 'PRED_TARGET_DATE', 'UPDATE_DATE']
    result = pd.DataFrame()
    for date in pd.date_range(start=start_date, end=end_date, freq='b').strftime('%F'):
        filt = base_pred_rslt[base_pred_rslt.PRED_DATE == date].copy()
        filt = filt[filt.UPDATE_DATE==filt.UPDATE_DATE.max()] # 추가
        filt = filt.sort_values(by=cols).drop_duplicates(cols, keep='last')
        filt['TARGET_HALF_M'] = [col[:-3]+'_1H' if int(col[-2:])<=15 else col[:-3]+'_2H' \
                                 for col in filt['PRED_TARGET_DATE']]
        pred_half_m = date[:-3]+'_1H' if int(date[-2:])<=15 else date[:-3]+'_2H' 
        group_pred_mopj_half_m = filt.groupby(['PRED_DATE', 'TARGET_HALF_M'], as_index=False)['PRED_VAL'].mean()
        group_pred_mopj_half_m = group_pred_mopj_half_m[group_pred_mopj_half_m.TARGET_HALF_M>pred_half_m]
        group_pred_mopj_half_m['PRED_HALF_M'] = [date[:-3]+'_1H' if int(date[-2:]) else date[:-3]+'_2H' for date in group_pred_mopj_half_m.PRED_DATE]
        df_mopj = df_target_mopj()
        real_mopj_val = df_mopj[df_mopj.DATE==date].MOPJ.tolist()[0]
        val_list = [real_mopj_val]+ group_pred_mopj_half_m.PRED_VAL.tolist()
        cr_list = [(val_list[i]-val_list[i-1])/val_list[i-1] for i in range(1, len(val_list))]
        dir_list = []
        for rate in cr_list:
            if(rate >= 0.12) :
                dir_type = 9 # '비정상'
            elif(rate >= 0.06) :
                dir_type = 2 # '강상승'
            elif(rate >= 0) :
                dir_type = 1 # '상승'
            elif(rate >= -0.06) :
                dir_type = -1 # '하락'
            elif(rate >= -0.12) :
                dir_type = -2 # '강하락'
            else :
                dir_type = 9 # '비정상'
            dir_list.append(dir_type)
        group_pred_mopj_half_m['MOPJ_DIREC'] = dir_list
        group_pred_mopj_half_m = group_pred_mopj_half_m[['PRED_DATE', 'PRED_HALF_M', 'TARGET_HALF_M', 'PRED_VAL', 'MOPJ_DIREC']].rename(columns={'PRED_VAL': 'MOPJ_PRED_VAL'})

        while len(group_pred_mopj_half_m) < 6: # 6 반월 평균가가 모두 산출되지 않는 경우 6반월 데이터가 모두 있도록 만들어 주기
            add_half_m = sorted(list(set([pred_date[:-3]+'_1H' if int(pred_date[-2:])<=15 else pred_date[:-3]+'_2H' \
                            for pred_date in pd.date_range(start=date, periods=80, freq='b').strftime('%F').tolist()])))[len(group_pred_mopj_half_m)+1]
            group_pred_mopj_half_m.loc[len(group_pred_mopj_half_m)+1] = [group_pred_mopj_half_m.PRED_DATE.max(), group_pred_mopj_half_m.PRED_HALF_M.max(),
                                                                      add_half_m, 0, -9]

        group_pred_mopj_half_m['UPDATE_DATE'] = datetime.datetime.today().strftime('%Y-%m-%d %H:%M:%S')
        group_pred_mopj_half_m = group_pred_mopj_half_m.head(6)
        result = pd.concat((result, group_pred_mopj_half_m), ignore_index=True)
        print(date, group_pred_mopj_half_m.shape)
        
    return result

def real_crack_signal_direc(date=None):
    '''
    usage: DASHBOARD_8
    
    select_from_real_crack_signal 에서
    CVR Point
    - CVR_P_VAL >= 2 → CVR_P_VAL_DIREC = '상승'
    - CVR_P_VAL <= -2 → CVR_P_VAL_DIREC = '하락'
    '''

    from crack_packages import DBOpenCrack
    import numpy as np

    col = 'CVR_P_VAL'
    col_direc = 'CVR_P_VAL_DIREC'

    dbo = DBOpenCrack.DBOpenCrack(True, 'RECENT')

    signal = dbo.select_from_real_crack_signal()

    # temp = signal[signal[col] != b'\x01\x00\x00\x00\x00\x00\x00\x00'].copy()
    # temp = signal[signal[col] != b'\\x01\\x00\\x00\\x00\\x00\\x00\\x00\\x00'].copy()
    print(col, 'contains', signal[col].apply(lambda x: type(x)).unique(), '\n')
    mask = signal[col].apply(lambda x: type(x)) == float
    temp = signal[mask]
    temp[col] = temp[col].astype(int)

    asc = temp[temp[col] >= 2].copy().index
    dsc = temp[temp[col] <= -2].copy().index

    # signal.insert(signal.shape[1]-1, col_direc, np.nan)
    signal.loc[asc, col_direc] = '상승'
    signal.loc[dsc, col_direc] = '하락'

    return signal[signal.DATE == date].copy().reset_index(drop=True)

########################################################################################################################
# usage: DASHBOARD_9
# #######################################################################################################################
def select_index_influence(path_crack_var_data, date, sl):
    '''
    TODO: scores_filtered path 변경하기!!!!
    TODO: meta_new path 변경하기 ????
    
    usage: DASHBOARD_9
    '''
    import dlp
    import pandas as pd
#     ##############################
#     # date parameter 사용
#     # > 운영시 변경 필요
#     from datetime import datetime
#     map_date = pd.DataFrame({'KEY': pd.date_range(start='2019-12-31', end=datetime.today())}) # TODO
#     map_date['Q'] = map_date['KEY'].dt.year.astype(str) + '-' + map_date['KEY'].dt.quarter.astype(str)
#     map_date = pd.merge(map_date, map_date.groupby('Q', as_index=False).KEY.max().rename(columns={'KEY': 'VAL'}),
#                         on='Q', how='left').fillna(method='bfill')
#     map_date = dict(zip(map_date.KEY.astype(str), map_date.VAL.astype(str)))

#     date = map_date[date]
#     print(date)
#     ##############################
    today = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    sl = str(sl)

    meta_new = pd.read_excel(f"{dlp.dataset_paths['BULKDATA'] + '/meta/'}LGC_AI 가격예측_Crack대시보드변수_20221017.xlsx", engine='openpyxl')
    print(meta_new.shape)
    # meta_new['ORG'] = meta_new['VAR_NAME_SEARCH'].copy()
    meta_new['ORG'] = meta_new['VAR_NAME'].str.split('$').apply(lambda x: '$'.join(x[1:]))
    meta_new = meta_new[['ORG', '대시보드 대분류', '대시보드 중분류', 'SRC1', 'SRC2', 'DESC']]


    # result = pd.read_csv(dlp.dataset_paths['CRACK_VAR'] + f'/data/TEST6/BATCH/v{date}/result/scores_filtered_CRACK_{date}_DAILY_ratio_{sl}_3.csv')
    result = pd.read_csv(f'{path_crack_var_data}v{test_end_date_check}/result/scores_filtered_CRACK_{test_end_date_check}_DAILY_ratio_{sl}_3.csv')
    result = result[['Field', 'Xgb_score_abs']].sort_values(by='Xgb_score_abs', ascending=False, ignore_index=True)
    result.columns = [f.upper() for f in result.columns]
    result.insert(0, 'TARGET_PERIOD', sl)
    result.insert(0, 'DATE', date)
    print(result.shape)
    result['PRED_TARGET_POINT'] = result['TARGET_PERIOD'].map({'20': 'M+1', '40': 'M+2', '60': 'M+3'})
    result['ORG'] = result['FIELD'].str.split('$').apply(lambda x: '$'.join(x[1:]))
    result['ORG'] = result['ORG'].str.split('^').apply(lambda x: x[0])
    result['ORG'] = result['ORG'].str.split('_').apply(lambda x: x[0])
    result = pd.merge(result, meta_new, on='ORG', how='left')
    if len(result[result['대시보드 대분류'].isnull()]) != 0:
        raise ValueError('Need to check data..')
    result['COUNT'] = 1

    ##### 좌측 파이 차트
    # 1. 파이 차트 비율
    pie_chart = result.groupby(['DATE', 'PRED_TARGET_POINT', 'TARGET_PERIOD', '대시보드 대분류'], as_index=False).COUNT.sum()
    pie_chart['TOTAL'] = len(result)
    pie_chart['RATIO'] = pie_chart.COUNT / pie_chart.TOTAL

    # 2. 파이 차트에서 대분류별 TOP1
    pie_chart_top = result.sort_values(by=['대시보드 대분류', 'XGB_SCORE_ABS'], ascending=[True, False]).drop_duplicates(
        ['DATE', 'PRED_TARGET_POINT', 'TARGET_PERIOD', '대시보드 대분류'], keep='first').drop(['ORG', 'COUNT'], axis=1)

    
    col_rename = {'대시보드 대분류': 'VAR_SRC', '대시보드 중분류': 'VAR_TYPE', 'FIELD': 'VAR_NAME'}
    
    # 좌측 파이 차트 (1+2)
    pie = pd.merge(pie_chart, pie_chart_top, on=['DATE', 'PRED_TARGET_POINT', 'TARGET_PERIOD', '대시보드 대분류'], how='outer')
    pie = pie[['DATE', 'PRED_TARGET_POINT', 'TARGET_PERIOD', '대시보드 대분류', '대시보드 중분류', 'FIELD', 'SRC1', 'SRC2', 'DESC', 'RATIO']].rename(columns=col_rename)

    ##### 우측 순위
    # 우측 순위
    rank = result[['DATE', 'PRED_TARGET_POINT', 'TARGET_PERIOD', '대시보드 대분류', '대시보드 중분류', 'FIELD', 'SRC1', 'SRC2', 'DESC']].rename(columns=col_rename)
    rank['RANK'] = rank.index+1

    pie['TARGET_PERIOD'] = pie['TARGET_PERIOD'].astype(int)
    rank['TARGET_PERIOD'] = rank['TARGET_PERIOD'].astype(int)
    
    pie['UPDATE_DATE'] = today
    rank['UPDATE_DATE'] = today
    
    return pie, rank


########################################################################################################################
# usage: DASHBOARD_10
# #######################################################################################################################
def customize_df_past(file_date, df):
    import pandas as pd
    from datetime import datetime
    df.columns = ['DATE', 'CRACK_VAL']
    df.DATE = pd.to_datetime(df.DATE).astype(str)
    df['TARGET_M'] = df.DATE.apply(lambda x: x[:-3])
    df['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    df['DATE'] = file_date
    
    return df[['DATE', 'TARGET_M', 'CRACK_VAL', 'UPDATE_DATE']]

def customize_df_past2(file_date, df):
    import pandas as pd
    from datetime import datetime
    df.columns = ['DATE', 'CRACK_VAL']
    # df.DATE = pd.to_datetime(df.DATE).astype(str)
    # df['TARGET_M'] = df.DATE.apply(lambda x: x[:-3])
    
    dict_month = dict(zip(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],
                      [str(m).zfill(2) for m in range(1,13)]))
    for key in dict_month:
        df.DATE = df.DATE.str.replace(key, dict_month[key])
        del key
    df.DATE = '20' + df.DATE.str.split('-').apply(lambda x: x[-1]) + '-' + df.DATE.str.split('-').apply(lambda x: x[0])
    df['TARGET_M'] = df.DATE.copy()
    
    df['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    df['DATE'] = file_date
    
    return df[['DATE', 'TARGET_M', 'CRACK_VAL', 'UPDATE_DATE']]

def read_ob_data_past(file_date, file_name):
    '''
    ASIA CRACK 계산 방법 (8월에 9월 도착도 구매 고려)
    > 사용 COLUMN : CAL BRENT SWAP, MOPJ FP
    > 예시
      1) 9월 MOPJ = $665.67 (※ 9월 도착도이기 때문에 9월 MOPJ 사용, 8월 MOPJ 사용해도 되나 $5 내외로 큰 차이 없음)
      2) 10월 Brent × 7.5 = $91.35 × 7.5 = $684.825
      3) Hedging Cost = 약 $5
      4) 수수료 = 약 $3
      → 665.67 - 91.31 * 7.5 + 5 + 3 = 약 -$11
    '''
    import pandas as pd
    from datetime import datetime
    ob_data = pd.read_excel(file_name, engine='openpyxl', skiprows=7, header=2)#.head(16)
    mask = ob_data['Months'].apply(lambda x: type(x)) == datetime
    ob_data = ob_data[mask]

    # EURO CRACK
    ob_euro = ob_data[['Months', 'NAP CRACK']].copy()
    ob_euro = customize_df(file_date, ob_euro)
    # ASIA CRACK
    ob_asia = ob_data[['Months.1', 'CAL BRENT SWAP', 'MOPJ FP']].copy()
    ob_asia['CRACK'] = ob_asia['MOPJ FP'] - ob_asia['CAL BRENT SWAP'].shift(-1)*7.5 + 5 + 3
    ob_asia.drop(['CAL BRENT SWAP', 'MOPJ FP'], axis=1, inplace=True)
    ob_asia = customize_df(file_date, ob_asia)
    
    return ob_euro, ob_asia

def customize_df(file_date, df):
    import pandas as pd
    from datetime import datetime
    df.columns = ['DATE', 'CRACK_VAL']
    df.reset_index(drop=True, inplace=True)
    # df.DATE = pd.to_datetime(df.DATE).astype(str)
    # df['TARGET_M'] = df.DATE.apply(lambda x: x[:-3])
    df.DATE = df.DATE.astype(str).str.split(' ').apply(lambda x: x[0])
    
    dict_month = dict(zip(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],
                      [str(m).zfill(2) for m in range(1,13)]))
    for key in dict_month:
        df.DATE = df.DATE.astype(str).str.replace(key, dict_month[key])
        del key
    if len(df.loc[0, 'DATE']) != 10:
        df.DATE = '20' + df.DATE.str.split('-').apply(lambda x: x[-1]) + '-' + df.DATE.str.split('-').apply(lambda x: x[0])
    df['TARGET_M'] = df.DATE.copy()
    if len(df.loc[0, 'TARGET_M']) == 10:
        df.TARGET_M = df.TARGET_M.apply(lambda x: x[:-3])
    df = df[df.TARGET_M.str.len() == 7]

    
    df['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    df['DATE'] = file_date
    
    return df[['DATE', 'TARGET_M', 'CRACK_VAL', 'UPDATE_DATE']]

def read_ob_data_old(file_date, file_name):
    '''
    ASIA CRACK 계산 방법 (8월에 9월 도착도 구매 고려)
    > 사용 COLUMN : CAL BRENT SWAP, MOPJ FP
    > 예시
      1) 9월 MOPJ = $665.67 (※ 9월 도착도이기 때문에 9월 MOPJ 사용, 8월 MOPJ 사용해도 되나 $5 내외로 큰 차이 없음)
      2) 10월 Brent × 7.5 = $91.35 × 7.5 = $684.825
      3) Hedging Cost = 약 $5
      4) 수수료 = 약 $3
      → 665.67 - 91.31 * 7.5 + 5 + 3 = 약 -$11
    '''
    import pandas as pd
    from datetime import datetime
    # ob_data = pd.read_excel(file_name, engine='openpyxl', skiprows=7, header=2).head(16)
    ob_data = pd.read_csv(file_name, skiprows=7, header=1).head(16)

    # EURO CRACK
    ob_euro = ob_data[['Months', 'NAP CRACK']].copy()
    ob_euro = customize_df(file_date, ob_euro)
    ob_euro.drop('LEN', axis=1, errors='ignore', inplace=True)

    # ASIA CRACK
    ob_asia = ob_data[['Months.1', 'CAL BRENT SWAP', 'MOPJ FP']].copy()
    ob_asia['CRACK'] = ob_asia['MOPJ FP'] - ob_asia['CAL BRENT SWAP'].shift(-1)*7.5 + 5 + 3
    ob_asia.drop(['CAL BRENT SWAP', 'MOPJ FP'], axis=1, inplace=True)
    ob_asia = customize_df(file_date, ob_asia)
    ob_asia.drop('LEN', axis=1, errors='ignore', inplace=True)
    ob_asia.dropna(axis=0, how='any', inplace=True)
    
    return ob_euro, ob_asia


def read_ob_data(file_date, file_name):
    '''
    ASIA CRACK 계산 방법 (8월에 9월 도착도 구매 고려)
    > 사용 COLUMN : CAL BRENT SWAP, MOPJ FP
    > 예시
      1) 9월 MOPJ = $665.67 (※ 9월 도착도이기 때문에 9월 MOPJ 사용, 8월 MOPJ 사용해도 되나 $5 내외로 큰 차이 없음)
      2) 10월 Brent × 7.5 = $91.35 × 7.5 = $684.825
      3) Hedging Cost = 약 $5
      4) 수수료 = 약 $3
      → 665.67 - 91.31 * 7.5 + 5 + 3 = 약 -$11
    '''
    import pandas as pd
    from datetime import datetime
    ob_data = pd.read_csv(file_name).drop(['Unnamed: 0', '\\'], axis=1, errors='ignore')
    index = ob_data[ob_data.eq("NAP CRACK").any(1)].index.item()
    columns = ob_data.iloc[[index], :].values[0].tolist()
    ob_data.columns = columns
    if columns.index('Months', 5) > 5:
        ob_data.columns = ob_data.columns[:columns.index('Months', 5)].tolist() + ['Months.1'] + ob_data.columns[columns.index('Months', 5)+1:].tolist()
    ob_data = ob_data.iloc[index+1: index+18]

    # EURO CRACK
    ob_euro = ob_data[['Months', 'NAP CRACK']].copy()
    ob_euro = customize_df(file_date, ob_euro)
    ob_euro.drop('LEN', axis=1, errors='ignore', inplace=True)

    # ASIA CRACK
    ob_asia = ob_data[['Months.1', 'CAL BRENT SWAP', 'MOPJ FP']].copy()
    ob_asia['CRACK'] = ob_asia['MOPJ FP'].astype(float) - ob_asia['CAL BRENT SWAP'].astype(float).shift(-1)*7.5 + 5 + 3
    ob_asia.drop(['CAL BRENT SWAP', 'MOPJ FP'], axis=1, inplace=True)
    ob_asia = customize_df(file_date, ob_asia)
    ob_asia.drop('LEN', axis=1, errors='ignore', inplace=True)
    ob_asia.dropna(axis=0, how='any', inplace=True)
    
    return ob_euro, ob_asia


def price_change_rate_labelling(change_rate_list):
    '''
    ※ brent_prophet.py 에 있는 함수
    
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
    import math
    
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


def brent_accr(pred_date):
    '''
    2023-01-18 ver. (기존 함수 수정)
    브렌트 반월 예측값 방향 관련 정확도 산출 함수
    
    # ------------------------------------------------ 정확도 종류 ------------------------------------------------ #
    # 방향정확도 (DIREC): (5개 방향 정답 개수) / (전체 데이터 개수)              
    # 상승정확도 (DIREC_INC): (상승 방향 정답 개수) / (실제 상승 데이터 개수) - 예측/실제 비정상 데이터 제외
    # 하락정확도 (DIREC_DEC): (하락 방향 정답 개수) / (실제 하락 데이터 개수) - 예측/실제 비정상 데이터 제외
    # 상승하락방향정확도 (DIREC_ACCR): (상승 & 하락 정답 개수) / (전체 데이터 개수) - 예측/실제 비정상 데이터 제외
    # ------------------------------------------------------------------------------------------------------------- #
    
    Args:
        pred_date(str): 예측시점 '%Y=%m-%d'
    Returns:
        pandas.DataFrame(columns=['DATE', 'ACCR_TYPE', 'MDL_NM', 
                                    'TARGET_HALF_M_FROM', 'TARGET_HALF_M_TO','VALUE', 'UPDATE_DATE'])
    '''
    
    from datetime import datetime
    import pandas as pd
    import numpy as np
    from calendar import monthrange

    from crack_packages import DBOpenCrack
    dbh = DBOpenCrack.DBOpenCrack(False, 'RECENT')
    
    pred_half_m = pred_date[:-3]+'_1H' if pred_date[-2:]<='15' else pred_date[:-3]+'_2H'
    
    # -------------------------- 정확도 산출을 위한 BRENT 실제값 데이터 정리 -------------------------- #
    df_brent = dbh.select_from_target_brent()[['DATE', 'BRENT_VAL']]
    df_brent['HALF_M'] = [date[:-3]+'_1H' if int(date[-2:])<=15 else date[:-3]+'_2H' for date in df_brent.DATE] # 반월 컬럼 생성

    # BRENT 반월물 데이터 생성
    df_brent_half_m = df_brent.groupby('HALF_M').mean().reset_index()
    df_brent_half_m.rename(columns={'HALF_M':'TARGET_HALF_M'}, inplace=True) # 예측값데이터와 merge 할 수 있도록 col_name 맞춰주기
    df_brent_half_m['BRENT_CHGRAT'] = [np.nan] + [(df_brent_half_m.BRENT_VAL[i]-df_brent_half_m.BRENT_VAL[i-1])/df_brent_half_m.BRENT_VAL[i-1] \
                                                     for i in range(1, len(df_brent_half_m))] # 반월 평균값 변동률
    # 반월 평균값 변동률에 따른 반월 평균값 변동 방향
    df_brent_half_m['BRENT_ACTUAL_DIREC'] = price_change_rate_labelling(df_brent_half_m.BRENT_CHGRAT.tolist())
    
    
    # ----------------------------- 정확도 산출 구간의 예측 결과 불러오기 ----------------------------- #
    brent_pred_half_m_rslt = dbh.select_from_brent_pred_half_m()

    # update date이 다른 중복데이터가 있을 경우를 대비하여, update date기준 최근 예측값을 남기고 중복데이터 제거
    brent_pred_half_m_rslt = brent_pred_half_m_rslt.sort_values(by=['PRED_DATE', 'TARGET_HALF_M', 'UPDATE_DATE'], ignore_index=True)
    brent_pred_half_m_rslt = brent_pred_half_m_rslt.drop_duplicates(['PRED_DATE', 'TARGET_HALF_M'], keep='last').drop(columns=['UPDATE_DATE'])

    # 예측 시점을 포함한 반월 기준, 그 이전 12개 반월 리스트 (6개월)
    brent_acc_target_half_m_lst = sorted(brent_pred_half_m_rslt[brent_pred_half_m_rslt.TARGET_HALF_M<pred_half_m].TARGET_HALF_M.unique())[-12:]

    # 위의 12개 반월만을 타겟 반월로 예측한 예측 시점 (pred_date) 리스트
    # (하나의 예측 시점에서 예측한 6개의 반월이 모두 위의 12개 반월에 포함되어야 함)
    df_tmp_pred_date = pd.DataFrame(brent_pred_half_m_rslt.query("TARGET_HALF_M in @brent_acc_target_half_m_lst").PRED_DATE.value_counts() == 6)
    brent_acc_pred_date_lst = sorted(df_tmp_pred_date[df_tmp_pred_date.PRED_DATE==True].index.tolist())

    # 위의 조건을 모두 만족한 예측 시점들의 예측결과만 추출
    # (예측 시점 기준 3개월 반, 타겟 반월 기준 6개월 (12반월))
    df_tmp_pred_rslt = brent_pred_half_m_rslt.query("PRED_DATE in @brent_acc_pred_date_lst").reset_index(drop=True)
    # TARGET_HALF_M 기준으로 예측값 데이터에 크랙 실제값 데이터 merge (TARGET_HALF_M별 비교 위해)
    df_tmp_pred_rslt = pd.merge(df_tmp_pred_rslt, df_brent_half_m, on='TARGET_HALF_M', how='left') 

    
    # ------------------------------- 필요한 컬럼만 불러와서 정확도 산출 ------------------------------- #
    df_tmp_pred_accr = df_tmp_pred_rslt[['PRED_DATE', 'TARGET_HALF_M', 'BRENT_ADJ_VAL', 'BRENT_VAL',
                                       'BRENT_DIREC', 'BRENT_ACTUAL_DIREC']].copy()
    # 실제값 예측값 전체 5개 방향 라벨 비교
    df_tmp_pred_accr['DIREC'] = [1 if actual==pred else 0 \
                                  for actual, pred in zip(df_tmp_pred_accr.BRENT_ACTUAL_DIREC, df_tmp_pred_accr.BRENT_DIREC)]

    # 비정상 데이터 제거 하고 상승/하락 방향정확도를 위한 방향 비교
    df_tmp_pred_accr_no_abnormal = df_tmp_pred_accr[(df_tmp_pred_accr.BRENT_DIREC != 9) & \
                                                    (df_tmp_pred_accr.BRENT_ACTUAL_DIREC != 9)].reset_index(drop=True)

    df_tmp_pred_accr_no_abnormal['DIREC_INC'] = [np.nan if actual<0 else 1 if np.sign(actual)==np.sign(pred) else 0 for actual, pred \
                                        in zip(df_tmp_pred_accr_no_abnormal.BRENT_ACTUAL_DIREC, df_tmp_pred_accr_no_abnormal.BRENT_DIREC)]
    df_tmp_pred_accr_no_abnormal['DIREC_DEC'] = [np.nan if actual>0 else 1 if np.sign(actual)==np.sign(pred) else 0 for actual, pred \
                                        in zip(df_tmp_pred_accr_no_abnormal.BRENT_ACTUAL_DIREC, df_tmp_pred_accr_no_abnormal.BRENT_DIREC)]
    df_tmp_pred_accr_no_abnormal['DIREC_ACCR'] = [1 if np.sign(actual)==np.sign(pred) else 0 for actual, pred \
                                        in zip(df_tmp_pred_accr_no_abnormal.BRENT_ACTUAL_DIREC, df_tmp_pred_accr_no_abnormal.BRENT_DIREC)]

    
    
    ######################################### 예측 시점별 정확도 #########################################
    
    df_pred_accr = df_tmp_pred_accr.groupby('PRED_DATE').mean().reset_index()[['PRED_DATE', 'DIREC']]
    df_pred_accr_no_abnormal = df_tmp_pred_accr_no_abnormal.groupby('PRED_DATE').mean().reset_index()[['PRED_DATE', 'DIREC_INC', 
                                                                                                       'DIREC_DEC', 'DIREC_ACCR']]
    df_pred_result = pd.merge(df_pred_accr, df_pred_accr_no_abnormal, on='PRED_DATE')

    ####################################### 예측 일자별 정확도 평균 #######################################
    result = pd.DataFrame({'DATE':[pred_date]*4,  # 4 --> BRENT 정확도 개수 (DIREC, DIREC_INC, DIREC_DEC, DEIREC_ACCR)
                                   'ACCR_TYPE': df_pred_result.mean().index.tolist(), 'MDL_NM':['BRENT']*4, 
                                  'TARGET_HALF_M_FROM': [df_tmp_pred_rslt.TARGET_HALF_M.min()]*4,
                                  'TARGET_HALF_M_TO': [df_tmp_pred_rslt.TARGET_HALF_M.max()]*4,
                                  'VALUE': df_pred_result.mean().values.tolist(),
                                  'UPDATE_DATE': [datetime.today().strftime('%Y-%m-%d %H:%M:%S')]*4})

    return result


def add_half_month_col(df, date_colname, hm_colname):
    '''
    ※ brent_prophet.py 에 있는 함수
    ※ 2023-01-18 ver. brent_acc 함수가 잘 작동하면 이 함수 삭제해야함 
    
    데이터 프레임에 Date 컬럼에 맞는 Half Month 컬럼 추가 ex) 2022-01_1H
    
    Args:
        date_colname(str): 현재 데이터 프레임의 Date 컬럼명 (해당 컬럼 데이터타입: datetime)
        hm_colnmae(str): 만들어질 half month 컬럼명
    Returns:
        DataFrame
    '''
    from datetime import datetime
    import pandas as pd
    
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

def brent_accr2(PRED_DATE):
    from datetime import datetime
    import pandas as pd
    import numpy as np
    from calendar import monthrange
    from crack_packages import DBOpenCrack
    
    dbh_crack = DBOpenCrack.DBOpenCrack(True, 'RECENT')

    df_brent = dbh_crack.select_from_target_brent()
    brent_pred_half_m = dbh_crack.select_from_brent_pred_half_m()

    # 최근 6개월 반월 기준, 6개의 반월물 값이 있는 pred_date 찾기 (기존 코드와 동일)
    today = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    # pred_date = today

    lst_half_m = pd.date_range(start='2015-01-01', end=datetime.today().strftime('%F')).strftime('%F').tolist()
    lst_half_m = [x for x in lst_half_m if x <= PRED_DATE]
    lst_half_m = [x[:-3]+'_1H' if int(x[-2:]) <= 15 else x[:-3]+'_2H' for x in lst_half_m]
    lst_half_m = sorted(list(set(lst_half_m)))

    pred_date_start = lst_half_m[-14].replace('_1H', '-01').replace('_2H', '-16')
    pred_date_end = lst_half_m[-8]
    pred_date_end = pred_date_end[:-2] + str(monthrange(year=int(pred_date_end.split('-')[0]), month=int(pred_date_end.split('-')[1][:2]))[1])
    contains_half_m = lst_half_m[-13:-1]

    # 정확도 산출할 예측결과 데이터만 가져오기
    df_brent_result = brent_pred_half_m[(brent_pred_half_m.PRED_HALF_M>=lst_half_m[-14]) & (brent_pred_half_m.PRED_HALF_M<=lst_half_m[-8])].reset_index(drop=True)

    tmp_result = pd.DataFrame()
    for pred_date in df_brent_result.PRED_DATE.unique():
        tmp_result = pd.concat([tmp_result, df_brent_result[df_brent_result.PRED_DATE==pred_date].tail(6)])
    df_brent_result = tmp_result.reset_index(drop=True)

    # 정확도 산출하기 위해 실제 라벨 데이터 생성
    brent_real_half_m = add_half_month_col(df_brent, 'DATE', 'TARGET_HALF_M').groupby('TARGET_HALF_M').mean().reset_index()
    brent_real_half_m = brent_real_half_m[(brent_real_half_m.TARGET_HALF_M>=lst_half_m[-14])  & (brent_real_half_m.TARGET_HALF_M<=lst_half_m[-2])].reset_index(drop=True)

    change_rate_list = [np.nan] + [(brent_real_half_m.BRENT_VAL[i]-brent_real_half_m.BRENT_VAL[i-1])/brent_real_half_m.BRENT_VAL[i-1] \
                                                    for i in range(1, len(brent_real_half_m))]
    brent_real_half_m['BRENT_DIREC_ANS'] = price_change_rate_labelling(change_rate_list)

    # 결과 비교 위한 임시 데이터 셋
    df_result = pd.merge(df_brent_result[['TARGET_HALF_M', 'BRENT_DIREC']], brent_real_half_m[['TARGET_HALF_M','BRENT_DIREC_ANS']],
            on='TARGET_HALF_M', how='left')

    # 정답 개수 계산
    dir_cnt, inc_cnt, dec_cnt = 0, 0, 0
    for  pred, actual in zip(df_result.BRENT_DIREC, df_result.BRENT_DIREC_ANS):
        if pred == actual:
            dir_cnt += 1

    df_result_no_abnormal = df_result[(df_result.BRENT_DIREC!=9) & (df_result.BRENT_DIREC_ANS!=9)].reset_index(drop=True) # 비정상 데이터 제외
    for  pred, actual in zip(df_result_no_abnormal.BRENT_DIREC, df_result_no_abnormal.BRENT_DIREC_ANS):
        if (pred>0) and (actual>0):
            inc_cnt += 1
        if (pred<0) and (actual<0):
            dec_cnt += 1

    # 각각 방향정확도/ 상승정확도/ 하락정확도/ 상승하락방향정확도.... 변수명 수정 너무 가능,,,,,
    acc_dirc = dir_cnt/len(df_result)
    acc_inc = inc_cnt/len(df_result[df_result.BRENT_DIREC_ANS>0])
    acc_dec = dec_cnt/len(df_result[df_result.BRENT_DIREC_ANS<0])
    acc_inc_dec_dirc = (inc_cnt+dec_cnt)/len(df_result_no_abnormal)
    # acc_dirc, acc_inc, acc_dec, acc_inc_dec_dirc
    
    # 방향정확도 (DIREC) / 상승정확도 (DIREC_INC) / 하락정확도 (DIREC_DEC) / 상승하락방향정확도 (DIREC_ACCR)
    res = pd.DataFrame({'ACCR_TYPE': ['DIREC', 'DIREC_INC', 'DIREC_DEC', 'DIREC_ACCR'],
                    'VALUE': [acc_dirc, acc_inc, acc_dec, acc_inc_dec_dirc]})
    res['DATE'] = PRED_DATE # pred_date
    res['MDL_NM'] = 'BRENT'
    res['TARGET_HALF_M_FROM'] = df_result.TARGET_HALF_M.min()
    res['TARGET_HALF_M_TO'] = df_result.TARGET_HALF_M.max()
    res['UPDATE_DATE'] = today
    
    return res[['DATE', 'MDL_NM', 'ACCR_TYPE', 'TARGET_HALF_M_FROM', 'TARGET_HALF_M_TO', 'VALUE', 'UPDATE_DATE']]
