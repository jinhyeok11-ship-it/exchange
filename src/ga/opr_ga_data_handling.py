import numpy as np
import pandas as pd
import holidays

## 환경변수 추가
import sys
sys.path.append('./src/common')

import DBHelper_AC as dbh
from dateutil.relativedelta import relativedelta
from tqdm import tqdm
import re
import dlp
import copy

def get_rate(holidays_list, to_date):
    dtarget = dbh.select_data('DTARGET', 1)
    
    dtarget = dtarget[['DATE', 'USDKRW_RATE']].rename(columns={'DATE': '기준년월', 'USDKRW_RATE': '매매기준율'})
    df = dtarget[~dtarget['기준년월'].isin(holidays_list)].copy()
    df = df[df['기준년월'] < to_date]
    
    df['기준년월'] = pd.to_datetime(df['기준년월'])
    
    df = df.set_index('기준년월')
    df_input = df.copy(deep=True)
    
    df_input['당일발표_매매기준율'] = df[['매매기준율']]
    df_input['전일발표_매매기준율'] = df_input['당일발표_매매기준율'].shift(1)
    df_input['명일발표_매매기준율'] = df_input['당일발표_매매기준율'].shift(-1)
    df_input['이틀발표_매매기준율'] = df_input['당일발표_매매기준율'].shift(-2)
    df_input['사흘발표_매매기준율'] = df_input['당일발표_매매기준율'].shift(-3)
    df_input['나흘발표_매매기준율'] = df_input['당일발표_매매기준율'].shift(-4)
    
    df_input['yearmonth'] = df_input.index.to_period('M')

    return df_input

def deriv_pattern(arg_df, variable):
    tmp_df = arg_df.copy()

    ## 직전 변화는 상승/하락?
    tmp_df[f'{variable}_전일'] = tmp_df[f'{variable}'].shift(1)
    tmp_df[f'{variable}_변화율'] = 1 + (tmp_df[f'{variable}'] - tmp_df[f'{variable}_전일']) / tmp_df[f'{variable}_전일']
    
    ## 최근의 추세는 상승/하락?
    tmp_df[f'{variable}_5일평균변화율'] = tmp_df[f'{variable}_변화율'].rolling(window=5).agg(lambda x: (x.prod())**(1/5))
    tmp_df[f'{variable}_10일평균변화율'] = tmp_df[f'{variable}_변화율'].rolling(window=10).agg(lambda x: (x.prod())**(1/10))
    tmp_df[f'{variable}_20일평균변화율'] = tmp_df[f'{variable}_변화율'].rolling(window=20).agg(lambda x: (x.prod())**(1/20))

    return tmp_df

def calculate_derivate(arg_df, close_volume_list, yearmonth):
    tmp_df = arg_df.copy()
    tmp_df_columns_list = tmp_df.columns.tolist()
    cv_list = copy.deepcopy(close_volume_list)
    
    deriv_df = pd.DataFrame()
    for col in close_volume_list:
        if col in tmp_df_columns_list:
            tmp_ = tmp_df[[col]]
            result_tmp = deriv_pattern(tmp_, col)
            deriv_df = pd.concat([deriv_df, result_tmp], axis=1)
        else:
            dlp.logger.info(f'{col} 변수가 존재하지 않으므로 close_volume_list에서 제거합니다.')
            cv_list.remove(col)
    
    return deriv_df, cv_list



def down_turn(arg_df, x, n, m):

    tmp = arg_df.copy()
    
    tmp['당일종가'] = tmp[f'{x}_CLOSE']
    tmp['당일고가'] = tmp[f'{x}_HIGH']
    tmp['당일저가'] = tmp[f'{x}_LOW']

    tmp['전일종가'] = tmp['당일종가'].shift(1)
    tmp['전일고가'] = tmp['당일고가'].shift(1)
    tmp['전일저가'] = tmp['당일저가'].shift(1)

    tmp['tr1'] = abs(tmp['당일고가'] - tmp['당일저가'])
    tmp['tr2'] = abs(tmp['당일고가'] - tmp['전일종가'])
    tmp['tr3'] = abs(tmp['당일저가'] - tmp['전일종가'])
    tmp['TR'] = tmp[['tr1', 'tr2', 'tr3']].max(axis=1)

    tmp['pdm'] = np.where(tmp['당일고가'] > tmp['전일고가'], abs(tmp['당일고가'] - tmp['전일고가'])/tmp['TR'], 0)
    tmp['mdm'] = np.where(tmp['당일저가'] < tmp['전일저가'], abs(tmp['전일저가'] - tmp['당일저가'])/tmp['TR'], 0)

    tmp[f'PDI({n})'] = tmp['pdm'].rolling(window=np.int64(n)).mean() / tmp['TR'].rolling(window=np.int64(n)).mean()
    tmp[f'MDI({n})'] = tmp['mdm'].rolling(window=np.int64(n)).mean() / tmp['TR'].rolling(window=np.int64(n)).mean()

    tmp['dx'] = abs(tmp[f'PDI({n})'] - tmp[f'MDI({n})']) / (tmp[f'PDI({n})'] + tmp[f'MDI({n})']) * 100
    tmp[f'ADX({m})'] = tmp['dx'].rolling(window=np.int64(m)).mean()
    
    ## MDI가 PDI보다 크고(추세가 음수), ADX가 20 이상 (강도가 20) 인 경우, 하락장
    down_turn = (tmp[f'MDI({n})'] > tmp[f'PDI({n})']) & (tmp[f'ADX({m})'] > 20)
    
    return down_turn



def calculate_technical_index(arg_df, ti_index, yearmonth):
    tmp_df = arg_df.copy()
    tmp_df_columns_list = tmp_df.columns.tolist()
    return_ti_index = []

    technical_df = pd.DataFrame()
    for x in ti_index:
        # if x + '_CLOSE' in tmp_df_columns_list: ## 24.12.10. 김건호 - CLOSE만 필터링 걸면 안되고 HIGH, LOW 전부 다 걸어야 에러 안남
        tmp_list = [x + '_CLOSE', x + '_HIGH', x + '_LOW']
        if len([i for i in tmp_list if i in tmp_df_columns_list]) == 3:
            for n in [10, 20, 30]:
                for m in [10, 20, 30]:
                    # tmp_list = [x + '_CLOSE', x + '_HIGH', x + '_LOW']
                    tmp = tmp_df[tmp_list]
                    result_tmp = down_turn(tmp, x, n, m)
                    technical_df = pd.concat([technical_df, pd.DataFrame(result_tmp, columns=[f'{x}_ADX({n}, {m})'])], axis=1)
                    
            return_ti_index.append(x)
        else:
            dlp.logger.info(f'{x} 변수의 CLOSE or HIGH or LOW가 존재하지 않으므로 ti_index에서 제거합니다.')
    
    return technical_df, return_ti_index


def get_df_input(base_df, deriv_df, technical_index_df):
    
    ## 결합
    df_input = pd.merge(base_df, deriv_df, left_index=True, right_index=True, how='left')
    df_input = pd.merge(df_input, technical_index_df, left_index=True, right_index=True, how='left')
    
    return df_input



def get_done(to_date):
    ## DONE 파일 가져오기
    PREP_path = f'/datasets/DTS2022000303/data/prep/DONE{to_date}/BULK_'
    bulk_list = ['BOK_D', 'INFO_D', 'FRED_D', 'INV_COMMODITIES', 'INV_INDICES', 'INV_CURRENCIES', 'INV_BONDS', 'INV_CERTIFICATES', 'INV_FXFUTURES']

    for i, bulk in enumerate(bulk_list):
        done_path = PREP_path + bulk + '.csv'
        if i==0:
            all_bulk = pd.read_csv(done_path, encoding='cp949')
        else:
            tmp = pd.read_csv(done_path, encoding='cp949')
            all_bulk = pd.merge(all_bulk, tmp, how='left', on='Date')
            # print(tmp.columns.tolist()[0], tmp.shape[0])
    all_bulk['Date'] = pd.to_datetime(all_bulk['Date'])
    all_bulk = all_bulk.set_index('Date')  

    return all_bulk



def varmeta_filter(arg_df, meta):
    tmp_ = arg_df.copy()
    print('VARMETA에 들어있는 변수만 추출')
    print('  추출 전:', tmp_.shape)
    tmp_ = tmp_[[i for i in tmp_.columns.tolist() if i.split('_')[0] in meta['FILTER_NAME'].tolist()]]
    print('  추출 후:', tmp_.shape)
    return tmp_


def get_del_list(arg_df, months, corr_check_columns, to_date):
    """
    Done 파일 기준일자로부터 n개월 전까지의 상관관계 
    """
    
    print(f'  과거 {months} 개월 상관관계 계산')
    
    tmp_all_bulk = arg_df.copy()
    tmp_all_bulk = tmp_all_bulk[(pd.to_datetime(to_date) - relativedelta(months=months)):].copy()
    
    ## correlation 산출
    cor_df = tmp_all_bulk[corr_check_columns].corr()

    ## 최근 1년/6개월/3개월 동안 0.95 이상인 list
    del_list = []
    for col in cor_df.columns.tolist():
        if col not in del_list:
            tmp_ = cor_df[[col]]
            ## 자기자신 빼고 95% 이상인 컬럼만 추출
            del_list += [i for i in tmp_[(tmp_[col] >= 0.95)|(tmp_[col]<=-0.95)].index.tolist() if i != col]
        else:
            pass
        
    del_list = [i.split('_')[0] for i in del_list]    
    
    return del_list


def corr_filter(arg_df, close_volume_list, to_date):
    
    tmp_ = arg_df.copy()
    
    ## Done 파일 기준일자로부터 3, 6, 12개월 전까지의 상관관계 (변수 간)가 95% 이상인 변수 리스트 추출
    print(f'x변수끼리 95% 상관관계가 있는 변수는 하나만 남겨놓기 (CLOSE, VOLUME 변수에 한하여)')
    del_list_12m = get_del_list(tmp_, 12, close_volume_list, to_date)
    del_list_6m = get_del_list(tmp_, 6, close_volume_list, to_date)
    del_list_3m = get_del_list(tmp_, 3, close_volume_list, to_date)

    print('3, 6, 12 개월 모두 변수간 상관관계가 높은 컬럼만 추출')
    print(f'  12개월: {len(del_list_12m)}')
    print(f'  6개월: {len(del_list_6m)}')
    print(f'  3개월: {len(del_list_3m)}')

    ## 12, 6, 3 모두 들어있는 컬럼만 추출
    del_list_total = [i for i in del_list_12m if (i in del_list_6m)&(i in del_list_3m)]

    print(f'  공통 변수: {len(del_list_total)}')
    
    print('3, 6, 12 개월 공통 변수 제거')
    print('  제거 전:', tmp_.shape)
    tmp_ = tmp_[[i for i in tmp_.columns.tolist() if i.split('_')[0] not in del_list_total]]
    print('  제거 후:', tmp_.shape)    
    
    return tmp_


def get_del_list_y(arg_df, months, to_date):
    tmp_ = arg_df.copy()
    tmp_ = tmp_[(pd.to_datetime(to_date) - relativedelta(months=months)):].copy()
    
    del_list = []
    for col in tmp_.columns.tolist()[1:]:
        corr_value = tmp_[['매매기준율', col]].corr().iloc[0, 1]
        if abs(corr_value) >= 0.99:
            del_list += [col]
    return del_list

def corr_filter_y(arg_df, y_df, close_volume_list, to_date):
    
    tmp_ = arg_df.copy()
    tmp_ = pd.merge(y_df[['매매기준율']], tmp_[close_volume_list], left_index=True, right_index=True, how='left') 
    
    print(f'매매기준율과 99% 상관관계가 있는 변수 추출 (CLOSE, VOLUME 변수에 한하여)')
    del_list_12m = get_del_list_y(tmp_, 12, to_date)
    del_list_6m = get_del_list_y(tmp_, 6, to_date)
    del_list_3m = get_del_list_y(tmp_, 3, to_date)

    print('3, 6, 12 개월 모두 변수간 상관관계가 높은 컬럼만 추출')
    print(f'  12개월: {len(del_list_12m)}')
    print(f'  6개월: {len(del_list_6m)}')
    print(f'  3개월: {len(del_list_3m)}')

    ## 12, 6, 3 모두 들어있는 컬럼만 추출
    del_list_total = [i for i in del_list_12m if (i in del_list_6m)&(i in del_list_3m)]

    print(f'  공통 변수: {len(del_list_total)}')
    
    print('3, 6, 12 개월 공통 변수 제거')
    print('  제거 전:', arg_df.shape)
    rslt_df = arg_df[[i for i in arg_df.columns.tolist() if i.split('_')[0] not in del_list_total]].copy()
    print('  제거 후:', rslt_df.shape)
    
    return rslt_df



def rule_roc(arg_df, col, n, k):
    """
    column의 n일 평균변화율이 양수이면서(상방), 전일대비 변화율이 일정수준 초과 --> 매매기준율 상승
    """
    is_upward = arg_df[f'{col}_{int(n)}일평균변화율'] > 1
    is_upward = (arg_df[f'{col}_변화율'] > 1+k) & is_upward
    return is_upward


def get_coupling(arg_df, close_volume_list, n_list, k_list, y_true_from_date_column, y_true_to_date_column):
    """
    오늘이 9/5 06:00 라고 가정했을 때,
    9/2 ~ 8/5 (20일) 동안 규칙들의 coupling/decoupling 비율을 계산
    여기서 규칙은 close_volume_list에 들어있는 변수를 (n, k)에 따라 여러개를 산출할 수 있음
    y_true: 오늘 평균환율 대비 내일 평균환율의 변화 (ex. 8/5의 경우, 8/6에 발표되는 매매기준율 대비 8/7에 발표되는 매매기준율)
    
    """
    tmp_ = arg_df.copy()
    
    ## y_true
    y_true = (tmp_[y_true_to_date_column] - tmp_[y_true_from_date_column]) / tmp_[y_true_from_date_column] > 0  
    
    y_true.index = tmp_.index
    y_true.index.name = 'Date'
    y_true.name = '매매기준율_상승여부'    
    
    ## column별로 coupling, decoupling 비율이 가장 높은 친구 선택
    
    total_result_columns = ['col', 'n', 'k', 'is_coup', 'value']
    total_result = pd.DataFrame(columns=total_result_columns)
    for col in close_volume_list:
        col_result = pd.DataFrame(columns=['col', 'n', 'k', 'coupling', 'decoupling'])
        for n in n_list:     # n일 평균 변화율
            for k in k_list:   # k 이상
                # print(col, n, k)
                y_hat = rule_roc(tmp_, col, n, k)
                    
                coupling = (y_hat == y_true).sum() / y_true.shape[0]     ## accuracy
                decoupling = (y_hat != y_true).sum() / y_true.shape[0]   ## accuracy
                col_result = pd.concat([col_result, pd.DataFrame([{'col': col, 'n': n, 'k': k, 'coupling': coupling, 'decoupling': decoupling}])], ignore_index=True)


        coup_max = col_result['coupling'].max()
        decoup_max = col_result['decoupling'].max()

        if coup_max > decoup_max: 
            best_sample = col_result[col_result['coupling'] == coup_max].sample(1)
            best_sample['is_coup'] = 'coupling'
            best_sample['value'] = coup_max
            total_result = pd.concat([total_result, best_sample[total_result_columns]], ignore_index=True)

        else:
            best_sample = col_result[col_result['decoupling'] == decoup_max].sample(1)
            best_sample['is_coup'] = 'decoupling'
            best_sample['value'] = decoup_max
            total_result = pd.concat([total_result, best_sample[total_result_columns]], ignore_index=True)

    return total_result


def get_good_deriv(rule_search_df, simulation_df, close_volume_list, first_filter, second_filter, y_true_from_date_column, y_true_to_date_column):
    
    n_list = [5, 10, 20]  ## 평균변화율
    k_list = np.round(np.arange(0.001, 0.011, 0.001), 5).tolist()

    ## 최근 60일 동안 커플링/디커플링 비율이 first_filter 이상인 규칙 추출
    coup_df = get_coupling(rule_search_df, close_volume_list, n_list, k_list, y_true_from_date_column, y_true_to_date_column)
    coup_result_list = coup_df.loc[coup_df['value'] >= first_filter, 'col'].tolist()
    
    ## coup_result_list 중에서 최근 20일 동안 커플링/디커플링 비율이 second_filter 이상인 규칙 추출
    result_df = get_coupling(simulation_df, coup_result_list, n_list, k_list, y_true_from_date_column, y_true_to_date_column)
    result_df = result_df[result_df['value'] >= second_filter]
    
    return result_df


def rule_adx(arg_df, col, n, m):
    """
    ADX가 True면 하방, False면 상방
    """
    is_downward = arg_df[f'{col}_ADX({n}, {m})'].astype(bool)
    return is_downward


def get_coupling_adx(arg_df, my_list, n_list, m_list, y_true_from_date_column, y_true_to_date_column):

    tmp_ = arg_df.copy()

    ## y_true
    y_true = (tmp_[y_true_to_date_column] - tmp_[y_true_from_date_column]) / tmp_[y_true_from_date_column] > 0  ## accuracy

    y_true.index = tmp_.index
    y_true.index.name = 'Date'
    y_true.name = '매매기준율_상승여부'    

    ## column별로 coupling, decoupling 비율이 가장 높은 친구 선택

    total_result_columns = ['col', 'n', 'm', 'is_coup', 'value']
    total_result = pd.DataFrame(columns=total_result_columns)
    for col in my_list:
        col_result = pd.DataFrame(columns=['col', 'n', 'm', 'coupling', 'decoupling'])
        for n in n_list:     # n일 평균 변화율
            for m in m_list:   # k 이상
                # print(col, n, k)
                y_hat = rule_adx(tmp_, col, n, m)
                coupling = (y_hat != y_true).sum() / y_true.shape[0]       ## accuracy
                decoupling = (y_hat == y_true).sum() / y_true.shape[0]     ## accuracy
                col_result = pd.concat([col_result, pd.DataFrame([{'col': col, 'n': n, 'm': m, 'coupling': coupling, 'decoupling': decoupling}])], ignore_index=True)

        coup_max = col_result['coupling'].max()
        decoup_max = col_result['decoupling'].max()

        if coup_max > decoup_max: 
            best_sample = col_result[col_result['coupling'] == coup_max].sample(1)
            best_sample['is_coup'] = 'coupling'
            best_sample['value'] = coup_max
            total_result = pd.concat([total_result, best_sample[total_result_columns]], ignore_index=True)

        else:
            best_sample = col_result[col_result['decoupling'] == decoup_max].sample(1)
            best_sample['is_coup'] = 'decoupling'
            best_sample['value'] = decoup_max
            total_result = pd.concat([total_result, best_sample[total_result_columns]], ignore_index=True)
            
    return total_result



def get_good_technical_index(rule_search_df, simulation_df, technical_index_list, first_filter, second_filter, y_true_from_date_column, y_true_to_date_column):
    
    n_list = [10, 20, 30]
    m_list = [10, 20, 30]
    
    ## 최근 60일 동안 커플링/디커플링 비율이 first_filter 이상인 규칙 추출
    adx_result = get_coupling_adx(rule_search_df, technical_index_list, n_list, m_list, y_true_from_date_column, y_true_to_date_column)
    adx_result_list = adx_result.loc[adx_result['value'] >= first_filter, 'col'].tolist()
    
    ## adx_result_list 중에서 최근 20일 동안
    result_df = get_coupling_adx(simulation_df, adx_result_list, n_list, m_list, y_true_from_date_column, y_true_to_date_column)
    result_df = result_df[result_df['value'] >= second_filter]
    
    return result_df




def best_rule_df(varmeta, roc_df, adx_df):
    
    """
    roc랑 adx best를 합쳐놓고 카테고리별 상위 변수 하나씩 추출
    """
    
    ## n일대비 변화율이 k% 이상일 경우 True
    ## coupling이면 환율 상승, decoupling이면 환율 하락
    roc_cat_df = pd.merge(roc_df, varmeta[['COL_NAME', 'FILTER_NAME', 'CATEGORY']], how='left', left_on='col', right_on='COL_NAME')
    best_roc = roc_cat_df.sort_values(by=['CATEGORY', 'value'], ascending=False).drop_duplicates(subset=['CATEGORY']).reset_index(drop=True)
    best_roc['source'] = 'roc'
    
    ## ADX(n, m)을 만족하면 True
    ## coupling이면 환율 상승, decoupling이면 환율 하락
    adx_cat_df = pd.merge(adx_df, varmeta[['FILTER_NAME', 'COL_NAME', 'CATEGORY']], how='left', left_on='col', right_on=['FILTER_NAME'])
    best_adx = adx_cat_df.sort_values(by=['CATEGORY', 'value'], ascending=False).drop_duplicates(subset=['CATEGORY']).reset_index(drop=True)
    best_adx['source'] = 'adx'
    
    best_tmp = pd.concat([best_roc, best_adx], axis=0)
    best_rule = best_tmp.sort_values(by=['CATEGORY', 'value'], ascending=False).drop_duplicates(subset=['CATEGORY']).reset_index(drop=True)
    
    return best_rule




def get_rule_y_hat(arg_df, best_rule, y_true_from_date_column, y_true_to_date_column, is_opr=False):
    """
    is_opr은 운영 전환시, True 활용
    """
    
    tmp_ = arg_df.copy()
    
    roc_list = best_rule.loc[best_rule['source']=='roc'].index.tolist()
    adx_list = best_rule.loc[best_rule['source']=='adx'].index.tolist()
    
    rule_y_hat = pd.DataFrame()
    
    if is_opr==True:
        pass
    else:
        y_true = tmp_[['매매기준율', '당일발표_매매기준율', '전일발표_매매기준율', '명일발표_매매기준율', '이틀발표_매매기준율', '사흘발표_매매기준율', '나흘발표_매매기준율', 'yearmonth']]
        rule_y_hat = pd.concat([rule_y_hat, y_true], axis=1)

    for roc_ind in roc_list:
        n = best_rule.loc[roc_ind, 'n']
        k = best_rule.loc[roc_ind, 'k']
        col = best_rule.loc[roc_ind, 'COL_NAME']
        y_hat = rule_roc(tmp_, col, n, k)

        ## decoupling은 방향 바꿔주기
        if best_rule.loc[roc_ind, 'is_coup'] == 'decoupling':
            y_hat = ~y_hat

        cat = best_rule.loc[roc_ind, 'CATEGORY']
        rule_y_hat = pd.concat([rule_y_hat, pd.DataFrame(y_hat, columns=[cat])], axis=1)


    for adx_ind in adx_list:
        n = best_rule.loc[adx_ind, 'n']
        m = best_rule.loc[adx_ind, 'm']
        col = best_rule.loc[adx_ind, 'FILTER_NAME']
        y_hat = rule_adx(tmp_, col, n, m)
        y_hat.name = None

        ## decoupling은 방향 바꿔주기
        if best_rule.loc[adx_ind, 'is_coup'] == 'decoupling':
            y_hat = ~y_hat

        cat = best_rule.loc[adx_ind, 'CATEGORY']
        rule_y_hat = pd.concat([rule_y_hat, pd.DataFrame(y_hat, columns=[cat])], axis=1)
    
    if is_opr==True:
        pass
    else:
        # rule_y_hat['y_true'] = (rule_y_hat['나흘발표_매매기준율'] - rule_y_hat['사흘발표_매매기준율']) / rule_y_hat['사흘발표_매매기준율'] > 0
        rule_y_hat['y_true'] = (rule_y_hat[y_true_to_date_column] - rule_y_hat[y_true_from_date_column]) / rule_y_hat[y_true_from_date_column] > 0
        
        
    return rule_y_hat


def get_y_true_column(base_df, target, available_valid_date):

    if len(base_df[:pd.to_datetime(target)]) - len(base_df[:pd.to_datetime(available_valid_date)]) == 2:
        y_true_column = '이틀발표_매매기준율'
        train_indexing = 2
    elif len(base_df[:pd.to_datetime(target)]) - len(base_df[:pd.to_datetime(available_valid_date)]) == 3:
        y_true_column = '사흘발표_매매기준율'
        train_indexing = 3
    elif len(base_df[:pd.to_datetime(target)]) - len(base_df[:pd.to_datetime(available_valid_date)]) == 4:
        y_true_column = '나흘발표_매매기준율'
        train_indexing = 4
    else:
        y_true_column = 'ERROR'
        train_indexing = None
        
    return y_true_column, train_indexing



def random_rule_df(varmeta, roc_df, adx_df):
    
    """
    roc랑 adx best를 합쳐놓고 카테고리별 상위 변수 하나씩 추출
    """
    
    ## n일대비 변화율이 k% 이상일 경우 True
    ## coupling이면 환율 상승, decoupling이면 환율 하락
    roc_cat_df = pd.merge(roc_df, varmeta[['COL_NAME', 'FILTER_NAME', 'CATEGORY']], how='left', left_on='col', right_on='COL_NAME')
    random_roc = pd.DataFrame(columns=roc_cat_df.columns.tolist())
    for cat in roc_cat_df['CATEGORY'].unique().tolist():
        tmp_ = roc_cat_df[roc_cat_df['CATEGORY']==cat].sample(1).reset_index(drop=True)
        random_roc = pd.concat([random_roc, tmp_], ignore_index=True)
    random_roc['source'] = 'roc'
    
    ## ADX(n, m)을 만족하면 True
    ## coupling이면 환율 상승, decoupling이면 환율 하락
    adx_cat_df = pd.merge(adx_df, varmeta[['FILTER_NAME', 'COL_NAME', 'CATEGORY']], how='left', left_on='col', right_on=['FILTER_NAME'])
    random_adx = pd.DataFrame(columns=adx_cat_df.columns.tolist())
    for cat in adx_cat_df['CATEGORY'].unique().tolist():
        tmp_ = adx_cat_df[adx_cat_df['CATEGORY']==cat].sample(1).reset_index(drop=True)
        random_adx = pd.concat([random_adx, tmp_], ignore_index=True)
    random_adx['source'] = 'adx'
    
    random_tmp = pd.concat([random_roc, random_adx], axis=0)
    random_rule = random_tmp.sort_values(by=['CATEGORY', 'value'], ascending=False).drop_duplicates(subset=['CATEGORY']).reset_index(drop=True)
    
    return random_rule
