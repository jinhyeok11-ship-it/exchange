import requests
import json
import pandas as pd
import xml.etree.ElementTree as ET
from time import sleep

import urllib3

from .random_user_agent import random_user_agent

def return_headers(add_dict = {}):
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    
    header = {}
    header['User-Agent'] = random_user_agent()
    
    if add_dict:
        for k, v in add_dict.items():
            header[k] = v
        
    return header


def return_response(req_type, url, headers, data = {}, cookies = {}, params = {}, stream = False):
    sleep(1)
    if req_type == 'get':
        return requests.get(
            url, headers = headers, params = params, cookies = cookies, verify = False)
    elif req_type == 'post':
        return requests.post(
            url, headers = headers, data = data, cookies = cookies, stream = stream, verify = False)


def return_df_by_json(res, json_key_list = []):
    res_json = json.loads(res.text)
    
    for k in json_key_list:
        res_json = res_json[k]
    
    return pd.DataFrame(res_json)


def return_df_by_xml(res, xml_findall = ''):#xml_findall = [], xml_find_value = []):
    tree = ET.ElementTree(ET.fromstring(res.text))
    root = tree.getroot()
    
    ret_df = pd.DataFrame()
    for item in root.findall(xml_findall):
        if item.text:
            ret_df = pd.DataFrame([{'text' : item.text}])
        else:
            tmp_df = {}
            for sub_item in item:
                tmp_df[sub_item.tag] = sub_item.text

            ret_df = pd.concat([ret_df, pd.DataFrame([tmp_df])])
            
    return ret_df

def return_df_set_index_value_columns(df, key_column_list, value_column_list):
    ret_df = df.set_index(key_column_list)
    return ret_df[value_column_list]


def df_pivot(df):
    ret_df = pd.DataFrame()
    for col in df.columns:
        tmp_df = pd.DataFrame(df[col])
        tmp_df.columns = ['VALUE']
        tmp_df.insert(0, '컬럼명', col)
        ret_df = pd.concat([ret_df, tmp_df])

    return ret_df


if __name__ == '__main__':
    
    ### 1. 'json' response test

    # 07-01. 한국은행경제통계시스템
    from_yyyymmdd = '20220501'
    to_yyyymmdd = '20220515'
    ecos_api_key = 'sample'
    ecos_url = f'http://ecos.bok.or.kr/api/StatisticSearch/{ecos_api_key}/json/kr/1/10/060Y001/DD/{from_yyyymmdd}/{to_yyyymmdd}/010101000/'

    ret_headers = return_headers()
    # print(ret_headers)
    # print('-----------------------')
    
    ret_res = return_response('get', ecos_url, ret_headers)
    # print(ret_res.text)
    # print('-----------------------')

    ret_df = return_df_by_json(ret_res, json_key_list = ['StatisticSearch', 'row'])
    # print(ret_df)
    # print('-----------------------')

    ret_df_set_col = return_df_set_index_value_columns(ret_df, ['TIME'], ['DATA_VALUE'])
    # print(ret_df_set_col)
    # print('-----------------------')


    ### 2. 'XML' response test

    # 05. e나라지표
    eindex_username = 'summer45and'
    eindex_api_key = '7A223043EWC22404'
    eindex_stats_code_dict = {
        '건설투자 동향':'105601',
        '석유화학산업 동향':'115301',
    }
    eindex_stats_code = eindex_stats_code_dict['건설투자 동향']
    eindex_url = f'http://www.index.go.kr/openApi/xml_stts.do?userId={eindex_username}&idntfcId={eindex_api_key}&statsCode={eindex_stats_code}'

    ret_headers = return_headers()
    # print(ret_headers)
    # print('-----------------------')
    
    ret_res = return_response('get', eindex_url, ret_headers)
    # print(ret_res.text)
    # print('-----------------------')

    # ret_df = return_df_by_xml(
    #     ret_res, xml_findall = '통계표/표')
    # print(ret_df)
    # print('-----------------------')