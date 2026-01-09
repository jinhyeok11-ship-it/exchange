# -*- coding: utf-8 -*-
'''
    dashboard_function & dashboard_main 1차 수정 완료 및 통합본
    불필요한 함수 제외 및 코드 간결화
    오류 수정 (e.g., Crack_Trend --> bottom값보다 클 때 top_10의 값을 top값으로 대체 --> top값보다 클 때 ~ 로 변경 등)
'''

def moving_window_(df,start_date, yrs, sep):
    end_date = (pd.to_datetime(start_date) - relativedelta(months=int(12*yrs))).strftime('%Y-%m-%d')
    if sep == 'max':
        return df[(df.DATE >= end_date) & (df.DATE <= start_date)].CRACK_VAL.max()
    elif sep == 'min':
        return df[(df.DATE >= end_date) & (df.DATE <= start_date)].CRACK_VAL.min()
    else:
        print('set seperator')

def table_crack_daily(crack, start_date, end_date):

    today = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    df_target = crack.copy()
    df_target = df_target[['DATE','CRACK_VAL']]
    df_target['HALF_M'] = [x[:-3]+'_1H' if int(x.split('-')[-1]) <= 15 else x[:-3]+'_2H' for x in df_target['DATE']]

    final = pd.DataFrame()
    for target_date in pd.date_range(start=start_date, end=end_date, freq='B').strftime('%Y-%m-%d'):
        if target_date in df_target.DATE.to_list():
            print(f'CRACK_REAL_VAL >> {target_date} is in progress')
            today_crack = df_target[df_target.DATE == target_date].CRACK_VAL.item()
            prev_crack = df_target[df_target.DATE == (pd.to_datetime(target_date) - BDay(1)).strftime('%F')].CRACK_VAL.item()
            half_m = df_target[df_target.DATE == target_date].HALF_M.item()
            if prev_crack != 0:
                
                result = pd.DataFrame([
                target_date,
                prev_crack,
                today_crack - prev_crack,
                (today_crack - prev_crack)/abs(prev_crack),
                df_target[(df_target.HALF_M == half_m) & (df_target.DATE <= target_date)].CRACK_VAL.mean(),
                moving_window_(df_target,target_date,3,'max'),
                moving_window_(df_target,target_date,1,'max'),
                moving_window_(df_target,target_date,0.5,'max'),
                moving_window_(df_target,target_date,3,'min'),
                moving_window_(df_target,target_date,1,'min'),
                moving_window_(df_target,target_date,0.5,'min'),
                today]).T
            else:
                result = pd.DataFrame([
                target_date,
                prev_crack,
                today_crack - prev_crack,
                (today_crack - prev_crack)/(abs(prev_crack)+1),
                df_target[(df_target.HALF_M == half_m) & (df_target.DATE <= target_date)].CRACK_VAL.mean(),
                moving_window_(df_target,target_date,3,'max'),
                moving_window_(df_target,target_date,1,'max'),
                moving_window_(df_target,target_date,0.5,'max'),
                moving_window_(df_target,target_date,3,'min'),
                moving_window_(df_target,target_date,1,'min'),
                moving_window_(df_target,target_date,0.5,'min'),
                today]).T
                
            final = pd.concat([final,result],axis=0)
        else:
            print(f'CRACK_REAL_VAL >> {target_date} does not exist in the Database')
            
    final.columns = ['DATE', 'CRACK_PREV_DAY_VAL', 'CRACK_PREV_DAY_CHGVAL',
           'CRACK_PREV_DAY_CHGRAT', 'CRACK_HALF_M_MEAN',
           'CRACK_PREV_THREE_YR_MAX_VAL', 'CRACK_PREV_YR_MAX_VAL',
           'CRACK_PREV_SIX_M_MAX_VAL', 'CRACK_PREV_THREE_YR_MIN_VAL',
           'CRACK_PREV_YR_MIN_VAL', 'CRACK_PREV_SIX_M_MIN_VAL', 'UPDATE_DATE']

    return final.iloc[1:,:] # 첫 줄 제외

def ensemble_table(ens, pred_date = None):
#     ens = dbo.select_from_crack_pred_ens_half_m()
    today = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    basket = ens[ens.PRED_DATE <= pred_date].drop_duplicates('TARGET_HALF_M',keep='last').iloc[-7:]
    
    if pred_date in basket.PRED_DATE.to_list():

        basket.drop(['PRED_DATE','INF_ORG_VAL','DAR_ORG_VAL','UPDATE_DATE'],axis=1,inplace=True)
        basket = basket.set_index('TARGET_HALF_M').T.stack().reset_index().rename(columns={'level_0':'MDL_NM',0:'MDL_ADJ_VAL'})
        basket['PRED_DATE'] = pred_date
        basket['MDL_ADJ_CHGVAL'] = basket.MDL_ADJ_VAL - basket.MDL_ADJ_VAL.shift(1)
        basket['MDL_ADJ_CHGRAT'] = basket.MDL_ADJ_CHGVAL / abs(basket.MDL_ADJ_VAL.shift(1))
        basket['UPDATE_DATE'] = today
        basket['MDL_NM'] = basket.MDL_NM.apply(lambda x:x.split('_')[0])
        basket = basket[basket.TARGET_HALF_M != basket.TARGET_HALF_M.min()]
        basket = basket[['PRED_DATE', 'MDL_NM', 'TARGET_HALF_M','MDL_ADJ_VAL','MDL_ADJ_CHGVAL', 'MDL_ADJ_CHGRAT', 'UPDATE_DATE']]
        return basket
    else:
        print(f'{pred_date} >> is not business day')
        pass
    
def Crack_Trend(ens, pred_date):
#     pred_date = '2023-01-30'
    ens = ens[['PRED_DATE', 'TARGET_HALF_M', 'ENS_ADJ_VAL']]
    if pred_date in ens.PRED_DATE.to_list():
        print(f'CRACK_Trend >> {pred_date} is in progress')
        THM_list = ens[ens.PRED_DATE == pred_date].TARGET_HALF_M.to_list()

        basket = ens[ens.PRED_DATE == pred_date].set_index('TARGET_HALF_M')
        top = ens[(ens.PRED_DATE <= pred_date) & (ens.TARGET_HALF_M.isin(THM_list))].groupby('TARGET_HALF_M')['ENS_ADJ_VAL'].quantile(0.9).rename('top')
        bottom = ens[(ens.PRED_DATE <= pred_date) & (ens.TARGET_HALF_M.isin(THM_list))].groupby('TARGET_HALF_M')['ENS_ADJ_VAL'].quantile(0.1).rename('bottom')
        basket = pd.concat([basket,bottom,top],axis=1,join='outer')
        
        if (basket.ENS_ADJ_VAL < basket.bottom).any():
        ## 예외 처리 (신뢰구간 벗어나는 값 수정)
            for lower_target in basket.query('ENS_ADJ_VAL < bottom').index:
                basket.loc[lower_target, 'bottom'] = ens.query('PRED_DATE <= @pred_date and TARGET_HALF_M in @lower_target').groupby('TARGET_HALF_M')['ENS_ADJ_VAL'].min().values

        if (basket.ENS_ADJ_VAL > basket.top).any():
            ### 수정 완료 (2023-01-30)
            for higher_target in basket.query('ENS_ADJ_VAL > top').index:
                basket.loc[higher_target, 'top'] = ens.query('PRED_DATE <= @pred_date and TARGET_HALF_M in @higher_target').groupby('TARGET_HALF_M')['ENS_ADJ_VAL'].max().values
        
        return basket
    else:
        print(f'CRACK_Trend >> {pred_date} does not exist in the Database')
        
def Crack_Trend_Detail(ens, pred_date):
    if pred_date in ens.PRED_DATE.to_list():
        print(f'CRACK_Trend_Detail >> {pred_date} is in progress')
        ens = ens[['PRED_DATE', 'TARGET_HALF_M', 'ENS_ADJ_VAL']]
    #     ens.PRED_DATE = pd.to_datetime(ens.PRED_DATE)
        THM_list = ens[ens.PRED_DATE == pred_date].TARGET_HALF_M.to_list()
        basket = ens[(ens.PRED_DATE <= pred_date) & (ens.TARGET_HALF_M.isin(THM_list))]
        basket.PRED_DATE = pd.to_datetime(basket.PRED_DATE)
    #     basket['DAY'] = basket.groupby('TARGET_HALF_M')['PRED_DATE'].rank(method='min', ascending=False).astype('int')
    #     basket['RANGE'] = basket.DAY.apply(lambda x: 20 if x <= 20 else 40 if x <= 40 else 60)
        basket['RANGE'] = basket.groupby('TARGET_HALF_M')['PRED_DATE'].rank(method='min', ascending=False).astype('int').apply(lambda x: 20 if x <= 20 else 40 if x <= 40 else 60)

        basket = basket.set_index('TARGET_HALF_M')[['PRED_DATE', 'ENS_ADJ_VAL', 'RANGE']]
    #     basket = basket
        
        basket['DATE'] = pred_date
        basket['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
        basket.PRED_DATE = basket.PRED_DATE.apply(lambda x: x.strftime('%F'))
        return basket
    else:
        print(f'CRACK_Trend_Detail >> {pred_date} does not exist in the Database')
        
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
    
    pred_half_m = pred_date[:-3]+'_1H' if pred_date[-2:]<='15' else pred_date[:-3]+'_2H' # 예측 시점을 포함한 반월 명
    mdl_type = 'ADJ' # or 'ORG' # 보정 전/후, 정확도 산출 위한 예측값 타입 설정
    
    # 보정 전/후 (mdl_type)에 따른 예측 값 컬럼 명 가져올 수 있도록
    if mdl_type == 'ADJ': # default
        mdl_col_dict = {'ENS': 'ENS_ADJ_VAL', 'DAR': 'DAR_ADJ_VAL', 'INF':'INF_ADJ_VAL'} 
    elif mdl_type == 'ORG':
        mdl_col_dict = {'DAR': 'DAR_ORG_VAL', 'INF':'INF_ORG_VAL'} 
        
        
    # 정확도 산출을 위한 크랙 실제값 데이터 정리
    df_crack = dbo.select_from_target_crack()[['DATE', 'CRACK_VAL']]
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
        pred_half_m_rslt = dbo.select_from_crack_pred_ens_half_m()[['PRED_DATE', 'TARGET_HALF_M', mdl_col_dict[mdl_nm], 'UPDATE_DATE']]
        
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
    

    pred_half_m = pred_date[:-3]+'_1H' if pred_date[-2:]<='15' else pred_date[:-3]+'_2H'
    
    # -------------------------- 정확도 산출을 위한 BRENT 실제값 데이터 정리 -------------------------- #
    df_brent = dbo.select_from_target_brent()[['DATE', 'BRENT_VAL']]
    df_brent['HALF_M'] = [date[:-3]+'_1H' if int(date[-2:])<=15 else date[:-3]+'_2H' for date in df_brent.DATE] # 반월 컬럼 생성

    # BRENT 반월물 데이터 생성
    df_brent_half_m = df_brent.groupby('HALF_M').mean().reset_index()
    df_brent_half_m.rename(columns={'HALF_M':'TARGET_HALF_M'}, inplace=True) # 예측값데이터와 merge 할 수 있도록 col_name 맞춰주기
    df_brent_half_m['BRENT_CHGRAT'] = [np.nan] + [(df_brent_half_m.BRENT_VAL[i]-df_brent_half_m.BRENT_VAL[i-1])/df_brent_half_m.BRENT_VAL[i-1] \
                                                     for i in range(1, len(df_brent_half_m))] # 반월 평균값 변동률
    # 반월 평균값 변동률에 따른 반월 평균값 변동 방향
    df_brent_half_m['BRENT_ACTUAL_DIREC'] = price_change_rate_labelling(df_brent_half_m.BRENT_CHGRAT.tolist())
    
    
    # ----------------------------- 정확도 산출 구간의 예측 결과 불러오기 ----------------------------- #
    brent_pred_half_m_rslt = dbo.select_from_brent_pred_half_m()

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

def real_value_converter(df, target_type, pred_date, shift_len):
    temp = df[df.DATE <= pred_date].copy()
    temp['HALF_M'] = [i[:-3]+'_1H' if int(i[-2:]) <= 15 else i[:-3]+'_2H' for i in temp.DATE]
    temp.DATE = pred_date
    temp = temp.groupby(['DATE', 'HALF_M'], as_index=False)[f'{target_type}_VAL'].mean()
    temp[f'{target_type}_CHGRAT'] = (temp[f'{target_type}_VAL'] - temp[f'{target_type}_VAL'].shift(shift_len)) / abs(temp[f'{target_type}_VAL'].shift(shift_len))
    return temp

def calc_mopj_pred_half_m(base_pred_rslt, mopj, date):
    '''
    TODO: export csv to local 확인하기
    
    usage: DASHBOARD_8
    '''
    base_pred_rslt = base_pred_rslt[base_pred_rslt.MODEL_ID.str.contains('CMB')].copy().reset_index(drop=True)
    cols = ['PRED_DATE', 'PRED_TARGET_POINT', 'PRED_TARGET_DATE', 'UPDATE_DATE']
    result = pd.DataFrame()
#     for date in pd.date_range(start=start_date, end=end_date, freq='b').strftime('%F'):
        
    filt = base_pred_rslt[base_pred_rslt.PRED_DATE == date].copy()
    filt = filt[filt.UPDATE_DATE==filt.UPDATE_DATE.max()] # 추가
    filt = filt.sort_values(by=cols).drop_duplicates(cols, keep='last')
    filt['TARGET_HALF_M'] = [col[:-3]+'_1H' if int(col[-2:])<=15 else col[:-3]+'_2H' \
                             for col in filt['PRED_TARGET_DATE']]
    pred_half_m = date[:-3]+'_1H' if int(date[-2:])<=15 else date[:-3]+'_2H' 
    group_pred_mopj_half_m = filt.groupby(['PRED_DATE', 'TARGET_HALF_M'], as_index=False)['PRED_VAL'].mean()
    group_pred_mopj_half_m = group_pred_mopj_half_m[group_pred_mopj_half_m.TARGET_HALF_M>pred_half_m]
    group_pred_mopj_half_m['PRED_HALF_M'] = [date[:-3]+'_1H' if int(date[-2:]) else date[:-3]+'_2H' for date in group_pred_mopj_half_m.PRED_DATE]

    real_mopj_val = mopj[mopj.DATE==date].MOPJ.tolist()[0]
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

    group_pred_mopj_half_m['UPDATE_DATE'] = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    group_pred_mopj_half_m = group_pred_mopj_half_m.head(6)
    result = pd.concat((result, group_pred_mopj_half_m), ignore_index=True)
    print(date, group_pred_mopj_half_m.shape)
        
    return result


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

def customize_df(file_date, df):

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

# -*- coding: utf-8 -*-

import subprocess
def install(name):
    subprocess.call(['pip', 'install', name])
install('openpyxl')

from pandas.tseries.offsets import BDay
from crack_packages import DBOpenCrack
from crack_packages import DBHelper
from functools import reduce
from dateutil.relativedelta import relativedelta
import math
import dlp
import pandas as pd
import numpy as np

from glob import glob
from datetime import datetime
import sys

import warnings
warnings.filterwarnings(action='ignore')

dbo = DBOpenCrack.DBOpenCrack(True, 'RECENT')
dbh = DBHelper.DBHelper()

today = datetime.today().strftime('%F')
today_ = datetime.today().strftime('%Y-%m-%d %H:%M:%S')

print(today_)

mopj = dbh.select_from_target()
crack = dbo.select_from_target_crack()
brent = dbo.select_from_target_brent()
ens = dbo.select_from_crack_pred_ens_half_m()
base_pred_rslt = dbh.select_from_base_pred_rslt()

print(f'target shape >> crack : {crack.shape} / brent : {brent.shape} / ens : {ens.shape} / mopj : {mopj.shape}')


######################################################################################################################
# DASHBOARD - 1,2번 데이터 - 산출 및 적재
print('######################################DASHBOARD - 1,2 calculate & update')
past_crack = table_crack_daily(crack, start_date=(pd.to_datetime(today) - BDay(21)).strftime('%F'), end_date=today)

if len(past_crack) != 0:
    dbo.update_crack_real_val(past_crack, DATE_START=past_crack.DATE.min(), DATE_END=past_crack.DATE.max())

    
    
######################################################################################################################
# DASHBOARD - 3,4,5,6번 데이터 - 산출
print('######################################DASHBOARD - 3,4,5,6 calculate')
df_merge = pd.DataFrame()
df_model_accr = pd.DataFrame()
df_crack_trend_detail = pd.DataFrame()
df_model_brent_accr = pd.DataFrame()

for pred_date in pd.date_range(start=(pd.to_datetime(today) - BDay(20)).strftime('%F'), end=today, freq='b').strftime('%F'):

    
    # BRENT 모델 정확도 산출
    model_brent_accr = brent_accr(pred_date)
    df_model_brent_accr = pd.concat([df_model_brent_accr, model_brent_accr], axis=0, ignore_index=True)

    # INF, DAR, ENS 모델 정확도 산출
    model_table = ensemble_table(ens,pred_date)
    model_accr = cal_accr(pred_date, df=model_table, mdl_type='ADJ')
    df_model_accr = pd.concat([df_model_accr, model_accr], axis=0, ignore_index=True)
    
    crack_trend = Crack_Trend(ens,pred_date).reset_index()
    crack_trend['MDL_NM'] = 'ENS'
    crack_trend.rename(columns={'bottom': 'MDL_ADJ_VAL_BOT', 'top': 'MDL_ADJ_VAL_TOP'}, inplace=True)

    merge = pd.merge(model_table, crack_trend.drop('ENS_ADJ_VAL', axis=1), on=['PRED_DATE' ,'MDL_NM', 'TARGET_HALF_M'], how='left')
    merge = merge[['PRED_DATE', 'MDL_NM', 'TARGET_HALF_M', 'MDL_ADJ_VAL', 'MDL_ADJ_CHGVAL', 'MDL_ADJ_CHGRAT', 'MDL_ADJ_VAL_BOT', 'MDL_ADJ_VAL_TOP', 'UPDATE_DATE']]
    df_merge = pd.concat([df_merge, merge], axis=0, ignore_index=True)

    crack_trend_detail = Crack_Trend_Detail(ens,pred_date).reset_index()
    crack_trend_detail['DATE'] = pred_date
    crack_trend_detail = crack_trend_detail[['DATE', 'PRED_DATE', 'TARGET_HALF_M', 'ENS_ADJ_VAL', 'RANGE', 'UPDATE_DATE']]
    df_crack_trend_detail = pd.concat([df_crack_trend_detail, crack_trend_detail], axis=0, ignore_index=True)



# 3,4번 데이터 적재
print('######################################DASHBOARD - 3,4 update')
if len(df_merge) != 0:
    df_merge.drop('MDL_ADJ_VAL', axis=1, inplace=True, errors='ignore')
    dbo.update_crack_pred_val(df_merge, DATE_START=df_merge.PRED_DATE.min(), DATE_END=df_merge.PRED_DATE.max())

# 5번 데이터 적재
print('######################################DASHBOARD - 5 update')
if len(df_crack_trend_detail) != 0:
    dbo.update_crack_trend_ens_detail(df_crack_trend_detail, DATE_START=df_crack_trend_detail.DATE.min(), DATE_END=df_crack_trend_detail.DATE.max())


# 6번 데이터 적재
# stacking 하기 위해 groupby 실행 > mean 값으로 변경 안 됨
print('######################################DASHBOARD - 6 update')
try:
    df_model_accr_g = df_model_accr.groupby(['DATE', 'MDL_NM', 'TARGET_HALF_M_FROM', 'TARGET_HALF_M_TO', 'UPDATE_DATE']).agg(
        {'ACCR': 'mean', 'BOUND': 'mean', 'DIREC': 'mean', 'TREND': 'mean'}).stack().reset_index(name='VALUE')
    df_model_accr_g = df_model_accr_g[['DATE', 'MDL_NM', 'level_5', 'TARGET_HALF_M_FROM', 'TARGET_HALF_M_TO', 'VALUE', 'UPDATE_DATE']].rename(columns={'level_5': 'ACCR_TYPE'})
    df_model_accr_g = pd.concat([df_model_accr_g, df_model_brent_accr], axis=0, ignore_index=True)
    
    if len(df_model_accr_g) != 0:        
        dbo.update_crack_pred_accr(df_model_accr_g, DATE_START=df_model_accr_g.DATE.min(), DATE_END=df_model_accr_g.DATE.max())
except:
    pass

######################################################################################################################
# DASHBOARD - 7,8번 데이터 - 적재 (2번 - crack 과거 실제값 포함)
print('######################################DASHBOARD - 7 calculate')

# > BRENT / MOPJ / CRACK 과거 반월 실제값

real_brent = brent[['DATE', 'BRENT_VAL']].copy()
real_mopj = mopj[['DATE', 'MOPJ']].rename(columns={'MOPJ':'MOPJ_VAL'}).copy()
real_crack = crack[['DATE', 'CRACK_VAL']].copy()


'''
 shift_len = 과거 n 반월물 대비 변화율 
'''
shift_len = 1

result_brent = real_value_converter(real_brent,'BRENT',today,1)
result_mopj = real_value_converter(real_mopj,'MOPJ',today,1)
result_crack = real_value_converter(real_crack,'CRACK',today,1)

real_merge = reduce(lambda left, right: pd.merge(left, right, on=['DATE', 'HALF_M'], how='outer'), [result_brent, result_mopj, result_crack])
real_merge['UPDATE_DATE'] = today_
real_merge.drop('DATE', axis=1, inplace=True, errors='ignore')
real_merge.drop_duplicates('HALF_M', keep='last', inplace=True, ignore_index=True)

print('######################################DASHBOARD - 7 update')
if len(real_merge) != 0:
    data_insert = real_merge[-2:].drop(['CRACK_CHGRAT'],axis=1)
    dbo.update_past_trend(data_insert, HALF_M_START=data_insert.HALF_M.min(), HALF_M_END=data_insert.HALF_M.max())

    
##################################################F###
# RMSE 산출

def daily_and_half_m_rmse_rslt():
    df_crack_pred_daily = dbo.select_from_crack_pred_daily()
    df_real_crack = dbo.select_from_target_crack()
    df_crack_pred_half_m = dbo.select_from_crack_pred_ens_half_m()
    db_crack_daily_rmse = dbo.select_from_crack_daily_rmse()
    db_crack_half_m_rmse = dbo.select_from_crack_half_m_rmse()

    crack_actual_daily = df_real_crack[['DATE', 'CRACK_VAL']].copy()
    crack_actual_daily.rename(columns={'DATE':'TARGET_DATE', 'CRACK_VAL':'ACTUAL_VAL'}, inplace=True)
    crack_actual_daily['TARGET_HALF_M'] = crack_actual_daily.TARGET_DATE.apply(lambda x: x[:-3]+'_1H' if x[-2:]<'16' else x[:-3]+'_2H')
    crack_actual_hm = crack_actual_daily.groupby('TARGET_HALF_M').mean().reset_index()

    today = datetime.today().strftime('%Y-%m-%d')
    
    #######################################################################################################################################
    ########### -------------------------------------------------- 일별 RMSE -------------------------------------------------- ###########
    #######################################################################################################################################
        
    df_daily_rmse = pd.DataFrame()
    for mdl_nm in ['INF', 'DAR']:
        mdl_pred_daily = df_crack_pred_daily[df_crack_pred_daily.MDL_NM==mdl_nm]
        recent_pred_date = mdl_pred_daily[(mdl_pred_daily.PRED_TARGET_POINT=='T70') & (mdl_pred_daily.TARGET_DATE==today)].PRED_DATE.min()

        # RMSE를 구할 수 있는 예측값을 가진 모든 예측시점 (모든 값에 대한 실제값이 존재)에 대하여
        # RMSE 값이 없거나, RMSE값이 적재된 이후에 예측값이 다시 업데이트 된 예측시점 예측값 RMSE를 구하기
        rmse_update_need = []
        for pred_date in mdl_pred_daily[mdl_pred_daily.PRED_DATE<recent_pred_date].PRED_DATE.unique():
            if pred_date > db_crack_daily_rmse.PRED_DATE.min():
                tmp_rmse = db_crack_daily_rmse[db_crack_daily_rmse.PRED_DATE==pred_date].UPDATE_DATE
                tmp_pred = mdl_pred_daily[mdl_pred_daily.PRED_DATE == pred_date].UPDATE_DATE
                if len(tmp_rmse)<1:
                    rmse_update_need.append(pred_date)
                elif tmp_rmse.max()<tmp_pred.max():
                    rmse_update_need.append(pred_date)


        
        for pred_date in rmse_update_need:
            for sl in range(10, 80, 10):

                # 타겟 시퀀스 별 모델의 일별 RMSE 계산
                tmp_pred_daily = mdl_pred_daily[(mdl_pred_daily.PRED_DATE==pred_date) & (mdl_pred_daily.PRED_TARGET_POINT==f'T{sl}')][['TARGET_DATE', 'CRACK_VAL']]
                tmp_pred_daily.rename(columns={'CRACK_VAL':'PRED_VAL'}, inplace=True)
                tmp_daily_rslt = pd.merge(tmp_pred_daily, crack_actual_daily[['TARGET_DATE', 'ACTUAL_VAL']], on='TARGET_DATE', how='left')

                daily_mse = sum((tmp_daily_rslt.ACTUAL_VAL-tmp_daily_rslt.PRED_VAL)**2)/len(tmp_daily_rslt)
                daily_rmse = np.sqrt(daily_mse)

                date = mdl_pred_daily[(mdl_pred_daily.PRED_DATE==pred_date) & (mdl_pred_daily.PRED_TARGET_POINT=='T70')].TARGET_DATE.max()

                tmp_daily_rmse = pd.DataFrame({'DATE':[date], 'MDL_NM':[mdl_nm], 'PRED_TARGET_POINT':[f'T{sl}'], 'PRED_DATE':[pred_date], 
                                                            'TARGET_DATE_FROM': [tmp_daily_rslt.TARGET_DATE.iloc[0]], 
                                              'TARGET_DATE_TO': [tmp_daily_rslt.TARGET_DATE.iloc[-1]],
                                                'RMSE':[daily_rmse], 'UPDATE_DATE': [datetime.today().strftime('%Y-%m-%d %H:%M:%S')]})
                df_daily_rmse = pd.concat((df_daily_rmse, tmp_daily_rmse))
        df_daily_rmse.reset_index(drop=True)

        ########################################################################################################################################
        ########### --------------------------------------------------반월별 RMSE -------------------------------------------------- ###########
        ########################################################################################################################################
        # 
        # 
        half_m_rmse_update_need = []
        for pred_date in df_crack_pred_half_m[df_crack_pred_half_m.PRED_DATE<recent_pred_date].PRED_DATE.unique():
            if pred_date > db_crack_half_m_rmse.PRED_DATE.min():
                tmp_rmse = db_crack_half_m_rmse[db_crack_half_m_rmse.PRED_DATE==pred_date].UPDATE_DATE
                tmp_pred = df_crack_pred_half_m[df_crack_pred_half_m.PRED_DATE == pred_date].UPDATE_DATE
                if len(tmp_rmse)<1:
                    half_m_rmse_update_need.append(pred_date)
                elif tmp_rmse.max()<tmp_pred.max():
                    half_m_rmse_update_need.append(pred_date)


         # ------------------------------------------------- RMSE 계산 -------------------------------------------------- #
        df_half_m_rmse = pd.DataFrame()
        for pred_date in half_m_rmse_update_need:
        #if pred_date>='2021-01-01':
            for mdl_nm in ['INF_ORG_VAL', 'INF_ADJ_VAL', 'DAR_ORG_VAL', 'DAR_ADJ_VAL', 'ENS_ADJ_VAL']:
                tmp_pred_hm = df_crack_pred_half_m[df_crack_pred_half_m.PRED_DATE==pred_date][['TARGET_HALF_M', mdl_nm]]
                tmp_pred_hm.rename(columns={mdl_nm:'PRED_VAL'}, inplace=True)

                tmp_half_m_rslt = pd.merge(tmp_pred_hm, crack_actual_hm, on='TARGET_HALF_M', how='left')

                half_m_mse = sum((tmp_half_m_rslt.ACTUAL_VAL-tmp_half_m_rslt.PRED_VAL)**2)/len(tmp_half_m_rslt)
                half_m_rmse = np.sqrt(half_m_mse)

                date = mdl_pred_daily[(mdl_pred_daily.PRED_DATE==pred_date) & (mdl_pred_daily.PRED_TARGET_POINT=='T70')].TARGET_DATE.max()

                tmp_half_m_rmse = pd.DataFrame({'DATE':[date], 'MDL_NM':[mdl_nm],'PRED_DATE':[pred_date],
                                  'TARGET_HALF_M_FROM': [tmp_half_m_rslt.TARGET_HALF_M.iloc[0]], 
                                  'TARGET_HALF_M_TO': [tmp_half_m_rslt.TARGET_HALF_M.iloc[-1]],
                                  'RMSE':[half_m_rmse],'UPDATE_DATE': [datetime.today().strftime('%Y-%m-%d %H:%M:%S')]})
                df_half_m_rmse = pd.concat((df_half_m_rmse, tmp_half_m_rmse))
                
    return df_daily_rmse, df_half_m_rmse

# 일별 반월별 예측결과 RMSE 산출 후, DB 적재
df_daily_rmse, df_half_m_rmse = daily_and_half_m_rmse_rslt()
dbo.insert_into_crack_daily_rmse(df_daily_rmse)
dbo.insert_into_crack_half_m_rmse(df_half_m_rmse)



###################################################


print('######################################DASHBOARD - 8 calculate & update')

if not bool(len(pd.bdate_range(today, today))):
    print('Today is not Bussiness day')
    sys.exit(0)

mopj_pred_dir = calc_mopj_pred_half_m(base_pred_rslt, mopj, date = today) # start_date='2022-11-08', end_date='2022-11-08'
if len(mopj_pred_dir) != 0:
    dbo.insert_into_mopj_pred_half_m(mopj_pred_dir)
    
######################################################################################################################
# DASHBOARD - 8번 데이터 - 적재(BRENT)


######################################################################################################################
# DASHBOARD - 9번 데이터 - 적재 (파이차트 - 1, 순위테이블 - 2)

# 전처리 모듈에서 직접 적재

######################################################################################################################
# DASHBOARD - 10번 데이터 - 적재
print('######################################DASHBOARD - 10 UPDATE')

# CRACK EUROPE 테이블에서 업로드 된 날짜 가져오기
crack_eu_dates = dbo.select_from_real_crack_europe().DATE.unique().tolist()

# CRACK_OB 폴더에서 파일 날짜 가져오기
path_ob_data = dlp.dataset_paths['BULKDATA'] + '/data/CRACK_OB/'
lst_ob_dt = sorted(glob(f'{path_ob_data}*'))
lst_ob_dt = [f.split('/v')[-1] for f in lst_ob_dt]

# >>> 비어있는 날짜 가져오기 <<<
# CRACK_OB 폴더에 있는 파일이 CRACK EUROPE/ASIA 테이블에 업로드가 안되었을 경우, Business Day 만 업로드 실행
lst_missing_dates = list(set(lst_ob_dt).difference(set(crack_eu_dates)))
lst_missing_dates = [d for d in lst_missing_dates if pd.to_datetime(d).strftime('%w') in [str(r) for r in range(1, 7)]]

for _ in lst_missing_dates:

    file_name = f'{path_ob_data}v{_}/UPDATE/UPDATE_Oil_Brokerage_COB_v{_}.csv'
    try:
        ob_euro, ob_asia = read_ob_data(_, file_name)

        print(f'\nShape of EUROPE CRACK: {len(ob_euro)}, ASIA CRACK: {len(ob_asia)}')
        if len(ob_euro) != 0:
            ob_euro.sort_values(by=['DATE', 'TARGET_M'], ignore_index=True, inplace=True)
            dbo.insert_into_real_crack_europe(ob_euro)
        if len(ob_asia) != 0:
            ob_asia.sort_values(by=['DATE', 'TARGET_M'], ignore_index=True, inplace=True)
            dbo.insert_into_real_crack_asia(ob_asia)
    except Exception as err:
        print(err)

######################################################################################################################
# 운영용 - 1번

# 1_crawler script 에서 적재

######################################################################################################################
# 운영용 - 2번

# INF, DAR 모델 진행 후 중간 OUTPUT 적재
######################################################################################################################
# 운영용 - 3번, (6번 -1)

# ENS 모델 진행 후 OUTPUT 적재
######################################################################################################################
# 운영용 - 4번

# BRENT 모델 진행 후 OUTPUT 적재

######################################################################################################################
# 운영용 데이터 - 4번

# ※ 변화율 기준점 정해지면 다시 적재

######################################################################################################################
# TB_REAL_CRACK_SIGNAL 테이블 업데이트

# ENS 모듈에서 직접 적재

######################################################################################################################
# # TB_REAL_CRACK_SIGNAL_W_DIREC 테이블 업데이트

# ENS 모듈에서 직접 적재


